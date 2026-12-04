#!/usr/bin/env python3
"""Assemble the revised IEEE Access manuscript from its section sources.

The section files in ``revision_ieee_access/03_manuscript/revised`` are the
source of truth.  ``access_revision.tex`` is the concatenation used for the
Overleaf build; editing it directly is an error because the next build would
overwrite the change.

Usage:
    python build_access_revision.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
SECTIONS = ROOT / "revision_ieee_access" / "03_manuscript" / "revised"
OUT = ROOT / "access_revision.tex"


def main() -> None:
    parts = sorted(SECTIONS.glob("*.tex"))
    if not parts:
        raise SystemExit(f"no section files found in {SECTIONS}")
    chunks = []
    for path in parts:
        text = path.read_text(encoding="utf-8").rstrip()
        chunks.append(f"% ---- {path.name} ----\n{text}\n")
    OUT.write_text("\n".join(chunks), encoding="utf-8", newline="\n")
    print(f"wrote {OUT} from {len(parts)} section files")


if __name__ == "__main__":
    main()
