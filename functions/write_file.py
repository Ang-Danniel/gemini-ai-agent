import os

from google.genai import types

schema_write_file = types.FunctionDeclaration(
    name="write_file",
    description="making a file and if the directory doesn't exist it will make it for you. As long as, it is within the acceptable directory",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "file_path": types.Schema(
                type=types.Type.STRING,
                description="File name with it's extension",
            ),
            "content": types.Schema(
                type=types.Type.STRING,
                description="content of the file that you want to create"
            )
        },
        required=["file_path", "content"]
    ),
)

write_file_function = types.Tool(
    function_declarations=[schema_write_file],
)


def write_file(working_directory, file_path, content):
    try:
        working_dir_abs = os.path.abspath(working_directory)
        target_file = os.path.normpath(
            os.path.join(working_dir_abs, file_path))

        valid_target_dir = (os.path.commonpath(
            [working_dir_abs, target_file]) == working_dir_abs)

        if not valid_target_dir:
            raise Exception(
                f'Cannot write "{file_path}" as it is outside the permitted working directory'
            )

        if os.path.isdir(target_file):
            raise Exception(
                f'Cannot write to "{file_path}" as it is a directory')

        # If there isn't exist
        os.makedirs(os.path.dirname(target_file), exist_ok=True)

        with open(target_file, "w") as f:
            f.write(content)

        return f'Successfully wrote to "{file_path}" ({len(content)} characters written)'

    except Exception as e:
        return f'Error: {e}'
