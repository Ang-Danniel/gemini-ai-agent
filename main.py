import os, sys
import argparse
from typing import Union, List, Tuple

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

MAX_PROMPT = 2

load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

function_map = {
    "get_files_info": get_files_info,
    "get_file_content": get_file_content,
    "run_python_file": run_python_file,
    "write_file": write_file
}

# MARK: Call Function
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

# MARK: Call LLM
def call_llm_with_function_call (client: genai.Client, 
             messages: Union[types.ContentListUnion, types.ContentListUnionDict], 
             config: types.GenerateContentConfig, 
             model="gemini-2.5-flash", 
             verbose=False) -> Tuple[types.GenerateContentResponse, List[types.Part]]:
    
    response = client.models.generate_content(
        model=model,
        contents=messages,
        config=config
    )

    function_calls = response.function_calls
    function_responses: List[types.Part] = []

    if not function_calls:
        return response, function_responses

    for function_call in function_calls:

        function_call_result = call_function(function_call, verbose=verbose)

        if not function_call_result.parts[0].function_response:
            raise Exception("Something went wrong lol")
        
        if verbose:
            print(f"-> {function_call_result.parts[0].function_response.response}")
            
        function_responses.append(function_call_result.parts[0])

    return response, function_responses

# MARK: MAIN HERE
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
    
    total_prompt_token = 0
    total_candidate_prompt_token = 0

    config=types.GenerateContentConfig(
            tools=[
                get_files_info_function,
                get_file_content_function,
                run_python_file_function,
                write_file_function
            ],
            system_instruction=system_prompt
        )

    for iteration in range(MAX_PROMPT):
        response, current_function_responses = call_llm_with_function_call(client=client,
                                                                          messages=messages,
                                                                          config=config,
                                                                          model=model,
                                                                          verbose=args.verbose,)
        
        total_prompt_token += response.usage_metadata.prompt_token_count or 0
        total_candidate_prompt_token += response.usage_metadata.candidates_token_count or 0

        if response is None:
            print(f"Something went wrong at iteration-{iteration}")
            return
        
        if not current_function_responses:
            break

        if iteration == MAX_PROMPT - 1 and not current_function_responses:
            sys.exit(1)
        
        messages.append(types.Content(role="user", parts=current_function_responses))

        for candidate in response.candidates:
            messages.append(candidate.content)

    if args.verbose:
        print("User prompt: " + args.user_prompt)
        print("Prompt tokens: " + str(total_prompt_token))
        print("Response tokens: " +
              str(total_candidate_prompt_token))

    print("Final Response:")
    print(response.text)


if __name__ == "__main__":
    main()
