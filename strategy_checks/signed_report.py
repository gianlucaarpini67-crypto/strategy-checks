"""Signed report: the numbers stay tied to the files that produced them.

The report contains the SHA-256 fingerprint of every file used (data, scripts, configuration) and of the results.
Whoever receives it can recompute the fingerprints: if a data file, a script or a number was changed by hand, the
check fails. It protects against hand-written "certificates" that do not match the real trades.

Command line:
    python -m strategy_checks.signed_report create results.json report.json data.parquet script.py config.json
    python -m strategy_checks.signed_report verify report.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def fingerprint(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def create(results: str, output: str, sources: list[str]) -> dict:
    data = json.loads(Path(results).read_text(encoding="utf-8"))
    rep = {"created_utc": datetime.now(timezone.utc).isoformat(),
           "results_file": str(results), "results_sha256": fingerprint(results), "results": data,
           "sources": {str(p): fingerprint(p) for p in sources}}
    Path(output).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return rep


def verify(report: str) -> list[str]:
    """Returns the list of problems; an empty list means everything matches."""
    rep = json.loads(Path(report).read_text(encoding="utf-8"))
    problems = []
    entries = dict(rep["sources"])
    entries[rep["results_file"]] = rep["results_sha256"]
    for p, expected in entries.items():
        if not Path(p).exists():
            problems.append(f"missing file: {p}")
        elif fingerprint(p) != expected:
            problems.append(f"file changed: {p}")
    if Path(rep["results_file"]).exists():
        current = json.loads(Path(rep["results_file"]).read_text(encoding="utf-8"))
        if current != rep["results"]:
            problems.append("the numbers in the report do not match the results file")
    return problems


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "create":
        create(sys.argv[2], sys.argv[3], sys.argv[4:])
        print("report created:", sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] == "verify":
        p = verify(sys.argv[2])
        print("OK: everything matches" if not p else "\n".join(["NOT VALID:"] + p))
        sys.exit(0 if not p else 1)
    else:
        print(__doc__)
        sys.exit(2)
