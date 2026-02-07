"""Extract JSDoc from skills.js and world.js, write skill_docs.json.

Replicates the JS ``docHelper()`` logic from ``src/agent/library/index.js``:
- For each exported function containing ``/**`` ... ``**/``, extract the doc text.
- Format: ``"module.funcName\ndoc content"``
- Summary = first 2 lines of the doc.

Usage:
    cd python && uv run python scripts/extract_skill_docs.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# Paths relative to this script's location
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # python/../..
SKILLS_JS = PROJECT_ROOT / "src" / "agent" / "library" / "skills.js"
WORLD_JS = PROJECT_ROOT / "src" / "agent" / "library" / "world.js"
OUTPUT_PATH = SCRIPT_DIR.parent / "mindcraft_brain" / "data" / "skill_docs.json"

# Match: export (async )?function NAME(
FUNC_PATTERN = re.compile(
    r"export\s+(?:async\s+)?function\s+(\w+)\s*\(", re.MULTILINE
)


def extract_docs_from_file(filepath: Path, module_name: str) -> list[dict]:
    """Extract JSDoc entries from a JS file.

    Mimics the JS ``docHelper()`` logic:
    - Find each exported function
    - Look for ``/**`` ... ``**/`` inside the function body
    - Extract the content between those markers
    """
    source = filepath.read_text(encoding="utf-8")
    docs: list[dict] = []

    for match in FUNC_PATTERN.finditer(source):
        func_name = match.group(1)
        start = match.start()

        # Find the function's body region (from the match to the next export or EOF)
        next_export = FUNC_PATTERN.search(source, match.end())
        end = next_export.start() if next_export else len(source)
        func_region = source[start:end]

        # Look for /** ... **/ in the function body
        doc_start = func_region.find("/**")
        doc_end = func_region.find("**/")
        if doc_start == -1 or doc_end == -1:
            continue

        # Extract content between /** and **/
        doc_content = func_region[doc_start + 3 : doc_end].strip()

        # Clean up: remove leading * from each line (JSDoc style)
        lines = []
        for line in doc_content.split("\n"):
            cleaned = line.strip()
            if cleaned.startswith("* "):
                cleaned = cleaned[2:]
            elif cleaned == "*":
                cleaned = ""
            lines.append(cleaned)
        doc_text = "\n".join(lines).strip()

        full_doc = f"{module_name}.{func_name}\n{doc_text}"
        summary = "\n".join(full_doc.split("\n")[:2])

        docs.append(
            {
                "name": f"{module_name}.{func_name}",
                "doc": full_doc,
                "summary": summary,
            }
        )

    return docs


def main() -> None:
    all_docs: list[dict] = []

    if not SKILLS_JS.exists():
        print(f"ERROR: {SKILLS_JS} not found", file=sys.stderr)
        sys.exit(1)
    if not WORLD_JS.exists():
        print(f"ERROR: {WORLD_JS} not found", file=sys.stderr)
        sys.exit(1)

    skills_docs = extract_docs_from_file(SKILLS_JS, "skills")
    print(f"Extracted {len(skills_docs)} docs from skills.js")
    all_docs.extend(skills_docs)

    world_docs = extract_docs_from_file(WORLD_JS, "world")
    print(f"Extracted {len(world_docs)} docs from world.js")
    all_docs.extend(world_docs)

    print(f"Total: {len(all_docs)} skill docs")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(all_docs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
