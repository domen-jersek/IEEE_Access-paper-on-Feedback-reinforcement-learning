#!/usr/bin/env python3
"""43_format_generated_table.py — print LaTeX rows for the generated ablation.

Reads the newest results/revision/generated_ablation/*/generated_ablation.csv and
prints a table body in the layout used in Section VII. No file is modified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ProjectPaths

LABELS = {
    "legacy": "Legacy Laplace",
    "tuned": "Tuned Laplace",
    "eb_absolute": "EB absolute (finalist)",
    "eb_pool": "EB + pool (intersection)",
    "eb_pool_team": "EB + pool (Team)",
    "lap_backoff": "Laplace + Backoff",
}
PANELS = {"legacy_random": "Familiar", "disjoint_prefix": "Strict"}


def cell(row: pd.Series) -> str:
    return (f"${row['mean']:+.4f}$ "
            f"$[{row['ci_lower']:+.4f}, {row['ci_upper']:+.4f}]$")


def main() -> int:
    paths = ProjectPaths()
    files = sorted((paths.results / "revision" / "generated_ablation").glob(
        "*/generated_ablation.csv"))
    if not files:
        raise FileNotFoundError("No generated ablation summary yet")
    frame = pd.read_csv(files[-1])
    print(f"% source: {files[-1]}")
    print(r"\Table[!btp](width=\textwidth){Generated-answer check of the six main")
    print(r"configurations on the familiar and strict panels. Entries are paired mean")
    print(r"change in cosine [95\,\% ticket-level bootstrap CI] against the no-feedback")
    print(r"baseline. The familiar panel has 398 tickets and the strict panel 427. The")
    print(r"finalist was frozen before these runs; the other cells are descriptive and are")
    print(r"not used for selection.\label{tab:generated_ablation}}{")
    print(r"\begin{tabular}{@{}llrr@{}}")
    print(r"\toprule")
    print(r"Panel & Configuration & Conditioned & Blind \\")
    print(r"\midrule")
    first = True
    for panel in ("legacy_random", "disjoint_prefix"):
        if not first:
            print(r"\midrule")
        first = False
        for config in ("legacy", "tuned", "eb_absolute", "eb_pool",
                       "eb_pool_team", "lap_backoff"):
            rows = frame[(frame.panel == panel) & (frame.config == config)]
            values = {row.source: row for _, row in rows.iterrows()}
            if not {"conditioned", "blind"} <= set(values):
                continue
            print(f"{PANELS[panel]:8s} & {LABELS[config]:22s} & "
                  f"{cell(values['conditioned'])} & {cell(values['blind'])} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
