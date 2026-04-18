import os
import argparse
from dotenv import load_dotenv
from google import genai
from google.genai import types
from prompts import system_prompt

from functions.get_files_info import get_files_info_function
from functions.get_file_content import get_file_content_function
from functions.run_python_file import run_python_file_function
from functions.write_file import write_file_function

from functions.get_files_info import get_files_info
from functions.get_file_content import get_file_content
from functions.run_python_file import run_python_file
from functions.write_file import write_file

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

function_map = {
    "get_files_info": get_files_info,
    "get_file_content": get_file_content,
    "run_python_file": run_python_file,
    "write_file": write_file
}

def call_function(function_call, verbose=False):

    args = dict(function_call.args) if function_call.args else {}
    args["working_directory"] = "./calculator"
    
    function_name = function_call.name or ""
    function_result = None

    if not verbose:
        print(f" - Calling function: {function_call.name}")
    else:
        print(f"Calling function: {function_call.name}({function_call.args})")

    error_return = types.Content(
        role="tool",
        parts=[
            types.Part.from_function_response(
                name=function_name,
                response={"error": f"Unknown function: {function_name}"},
            )
        ],
    )

    if function_name not in function_map:
        return error_return

    try:
        function_result = function_map[function_name](**args)
    except Exception as e:
        print(e)
        return error_return


    return types.Content(
        role="tool",
        parts=[
            types.Part.from_function_response(
                name=function_name,
                response={"result": function_result},
            )
        ],
    )


def main():
    client = genai.Client(api_key=api_key)

    parser = argparse.ArgumentParser(description="Chatbot")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose output")

    args = parser.parse_args()

    model = "gemini-2.5-flash"

    messages = [types.Content(
        role="user", parts=[types.Part(text=args.user_prompt)])]

    response = client.models.generate_content(
        model=model,
        contents=messages,
        config=types.GenerateContentConfig(
            tools=[
                get_files_info_function,
                get_file_content_function,
                run_python_file_function,
                write_file_function
            ],
            system_instruction=system_prompt
        )
    )

    function_calls = response.function_calls
    for function_call in function_calls:
        
        function_call_result = call_function(function_call, verbose=args.verbose)

        if not function_call_result.parts[0].function_response:
            raise Exception("Something went wrong lol")
        
        if args.verbose:
            print(f"-> {function_call_result.parts[0].function_response.response}")

    if response is None:
        print("Something went wrong")
        return

    if args.verbose:
        print("User prompt: " + args.user_prompt)
        print("Prompt tokens: " + str(response.usage_metadata.prompt_token_count))
        print("Response tokens: " +
              str(response.usage_metadata.candidates_token_count))

    print("Response:")
    print(response.text)


if __name__ == "__main__":
    main()
