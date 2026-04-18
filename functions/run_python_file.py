import os
import subprocess
from google.genai import types

schema_run_python_file = types.FunctionDeclaration(
    name="run_python_file",
    description="run a python file in the working directory",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "file_path": types.Schema(
                type=types.Type.STRING,
                description="File name with it's extension like run.py",
            ),
            "args": types.Schema(
                type=types.Type.ARRAY,
                description="Additional argument when running a python file",
                items=types.Schema(type="STRING")
            )
        },
        required=["file_path"]
    ),
)

run_python_file_function = types.Tool(
    function_declarations=[schema_run_python_file],
)

def run_python_file(working_directory, file_path, args=None):
    try:
        working_dir_abs = os.path.abspath(working_directory)
        target_file = os.path.normpath(os.path.join(working_dir_abs, file_path))

        valid_target_dir = (os.path.commonpath([working_dir_abs, target_file]) == working_dir_abs)

        if not valid_target_dir:
            raise Exception(
                f'Cannot execute "{file_path}" as it is outside the permitted working directory'
            )

        if not os.path.isfile(target_file):
            raise Exception(f'"{file_path}" does not exist or is not a regular file')

        # Split the path into a tuple (root, extension)
        root, extension = os.path.splitext(target_file)

        if extension != ".py":
            raise Exception(f'"{file_path}" is not a Python file')
        
        command = ['python', target_file]
        if not (args is None):
            command.extend(args)
        
        result = subprocess.run(command, timeout=30, capture_output=True, text=True)
        output = result.stdout
        error_output = result.stderr

        if result.returncode != 0:
            return f"Process exited with code {result.returncode}"
        
        if not output and not error_output:
            return "No output produced"

        return f"STDOUT: {output}\nSTDERR: {error_output}"

    except Exception as e:
        return f'Error: executing Python file: {e}'