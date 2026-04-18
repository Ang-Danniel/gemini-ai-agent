import os
from google.genai import types
from config import MAX_CHARS

schema_get_file_content = types.FunctionDeclaration(
    name="get_file_content",
    description="Get file content of a file NOT A FOLDER.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "file_path": types.Schema(
                type=types.Type.STRING,
                description="File name with it's extension like run.py",
            ),
        },
        required=["file_path"]
    ),
)

get_file_content_function = types.Tool(
    function_declarations=[schema_get_file_content],
)

def get_file_content(working_directory, file_path):
    try:
        working_dir_abs = os.path.abspath(working_directory)
        target_file = os.path.normpath(os.path.join(working_dir_abs, file_path))

        valid_target_dir = (os.path.commonpath([working_dir_abs, target_file]) == working_dir_abs)

        if not valid_target_dir:
            raise Exception(
                f'Cannot read "{file_path}" as it is outside the permitted working directory'
            )

        if not os.path.isfile(target_file):
            raise Exception(f'File not found or is not a regular file: "{file_path}"')

        with open(target_file, "r") as f:
            file_content_str = f.read(MAX_CHARS)
            end_of_file = False if f.read(1) != "" else True

        if not end_of_file:
            file_content_str += f'[...File "{file_path}" truncated at {MAX_CHARS} characters]'
        
        return file_content_str

    except Exception as e:
        return f'Error: {e}'