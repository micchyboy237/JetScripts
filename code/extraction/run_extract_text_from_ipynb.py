import shutil
from pathlib import Path

from jet.code.extraction.extract_notebook_texts import extract_text_from_ipynb
from rich.console import Console

console = Console()

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# /Users/jethroestrada/Desktop/External_Projects/AI/examples/qdrant-examples/beginners-course
# /Users/jethroestrada/Desktop/External_Projects/AI/examples/qdrant-examples/course

# Example: Converting notebook to markdown

input_path = "/Users/jethroestrada/Desktop/External_Projects/AI/examples/qdrant-examples/beginners-course/Module1.ipynb"
include_outputs = True
include_code = True
include_comments = True
merge_consecutive_code = False
save_as = "md"

content = extract_text_from_ipynb(
    input_path,
    include_outputs=include_outputs,
    include_code=include_code,
    include_comments=include_comments,
    merge_consecutive_code=merge_consecutive_code,
    save_as=save_as,
)

# --- Save output ---
output_file = OUTPUT_DIR / "notebook_content.md"
output_file.write_text(content)

# --- Display resource links ---
console.print(f"\n[bold]Saved files:[/]")
for f in sorted(OUTPUT_DIR.iterdir()):
    console.print(f"  📄 [link=file://{f}]{f.name}[/link]")
