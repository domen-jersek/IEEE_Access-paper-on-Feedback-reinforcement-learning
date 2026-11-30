#!/usr/bin/env python3
"""40_reorder_bibliography.py — order bibitems by first citation.

IEEE style numbers references in order of first citation. The manuscript uses
stable citation keys, so this script only reorders the `\bibitem` blocks; it does
not change any `\cite` key. Run after assembling access_revision.tex.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "access_revision.tex"
BIB = ROOT / "revision_ieee_access" / "03_manuscript" / "revised" / "13_bibliography.tex"


def first_citation_order(text: str) -> list[str]:
    body = text[: text.index("\\begin{thebibliography}")]
    order: list[str] = []
    for match in re.findall(r"\\cite\{([^}]+)\}", body):
        for key in match.split(","):
            key = key.strip()
            if key and key not in order:
                order.append(key)
    return order


def parse_entries(text: str) -> tuple[str, dict[str, str]]:
    start = text.index("\\begin{thebibliography}")
    end = text.index("\\end{thebibliography}")
    block = text[start:end]
    parts = re.split(r"(?=\\bibitem\{)", block)
    entries: dict[str, str] = {}
    for part in parts[1:]:
        match = re.match(r"\\bibitem\{([^}]+)\}", part)
        if not match:
            continue
        entries[match.group(1)] = part.strip()
    return block[: block.index("\\bibitem")], entries


def main() -> int:
    order = first_citation_order(MANUSCRIPT.read_text(encoding="utf-8"))
    header, entries = parse_entries(BIB.read_text(encoding="utf-8"))
    missing = [key for key in order if key not in entries]
    if missing:
        raise SystemExit(f"cited keys missing from bibliography: {missing}")
    uncited = [key for key in entries if key not in order]
    ordered = order + uncited
    lines = ["\\begin{thebibliography}{%d}" % len(ordered), ""]
    for key in ordered:
        lines.append(entries[key])
        lines.append("")
    lines.append("\\end{thebibliography}")
    BIB.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"reordered {len(ordered)} entries; uncited: {uncited}")
    print("first ten:", ordered[:10])
    return 0


if __name__ == "__main__":
    sys.exit(main())
