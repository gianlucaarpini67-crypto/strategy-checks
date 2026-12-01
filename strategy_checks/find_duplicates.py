"""Find duplicated Python modules and tell which copy is actually imported.

A problem seen many times: two files with the same name in different folders; an AI agent fixes one copy, Python
imports the other, and the "fixed" bug stays. This tool lists .py file names that appear more than once and, for each
requested module, the path Python would load starting from the given folder.

Usage: python -m strategy_checks.find_duplicates <project_folder> [module.to.check ...]
"""
from __future__ import annotations

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

EXCLUDED = {".venv", "venv", "__pycache__", ".git", "site-packages", "node_modules"}


def duplicates(folder: str | Path) -> dict[str, list[str]]:
    """{file_name.py: [paths]} only for names found in more than one place (venv, caches and .git excluded)."""
    found = defaultdict(list)
    for p in Path(folder).rglob("*.py"):
        if EXCLUDED.intersection(p.parts) or p.name == "__init__.py":
            continue
        found[p.name].append(str(p))
    return {k: sorted(v) for k, v in sorted(found.items()) if len(v) > 1}


def imported_copy(folder: str | Path, module: str) -> str | None:
    """Path of the file that 'import module' would load with the folder first on the search path."""
    old = list(sys.path)
    sys.path.insert(0, str(Path(folder).resolve()))
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    finally:
        sys.path[:] = old
    return spec.origin if spec is not None else None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    root = sys.argv[1]
    d = duplicates(root)
    print(f"Duplicated names: {len(d)}")
    for name, paths in d.items():
        print(f"  {name}")
        for p in paths:
            print(f"     {p}")
    for m in sys.argv[2:]:
        print(f"import {m} -> {imported_copy(root, m)}")
