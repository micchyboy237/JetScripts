#!/usr/bin/env python3
"""
Script to extract Python code blocks from LLM output and save them to files.
Each code block should start with a comment containing the absolute file path.
The comment line is removed before saving.
"""

import os
import re


def extract_and_save_python_blocks(text: str, base_dir: str = None) -> list[str]:
    """
    Extract Python code blocks from text and save them to their specified paths.

    Args:
        text: The input text containing Python code blocks
        base_dir: Optional base directory to prepend to relative paths

    Returns:
        List of file paths that were created
    """
    # Pattern to match Python code blocks with file path comments
    # Matches: ```python\n# /path/to/file.py\n...code...\n```
    pattern = r"```python\s*\n(#\s*(/.+?)\s*\n)(.*?)```"

    matches = re.finditer(pattern, text, re.DOTALL)

    created_files = []

    for match in matches:
        file_path_comment = match.group(2).strip()
        code_content = match.group(3)

        # Remove leading/trailing whitespace from code
        code_content = code_content.strip()

        # Handle base directory if provided
        if base_dir:
            # Check if path is absolute or relative
            if not os.path.isabs(file_path_comment):
                file_path_comment = os.path.join(base_dir, file_path_comment)

        # Create directory if it doesn't exist
        file_dir = os.path.dirname(file_path_comment)
        if file_dir:
            os.makedirs(file_dir, exist_ok=True)

        # Write the code to file (without the comment line)
        with open(file_path_comment, "w", encoding="utf-8") as f:
            f.write(code_content)
            f.write("\n")  # Ensure file ends with newline

        created_files.append(file_path_comment)
        print(f"Created: {file_path_comment}")

    return created_files


def main():
    """Main function to process input."""
    import sys

    # Read from stdin or file
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        with open(input_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        # Read from stdin
        print(
            "Paste your LLM response (press Ctrl+D on Unix/Mac or Ctrl+Z on Windows when done):"
        )
        text = sys.stdin.read()

    if not text.strip():
        print("No input provided.")
        sys.exit(1)

    created_files = extract_and_save_python_blocks(text)

    print(f"\nSuccessfully created {len(created_files)} file(s)")
    for file_path in created_files:
        print(f"  - {file_path}")


if __name__ == "__main__":
    main()
