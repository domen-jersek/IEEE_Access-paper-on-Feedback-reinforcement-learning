#!/usr/bin/env python3
"""42_rescore_secondary.py — BGE and BERTScore for the six primary generated runs.

This is a lean revision-specific rescoring pass: it reads the stored answers from
the revision details JSON and computes only the independent metrics. The MiniLM
cosine is already stored and is not recomputed.

Example:
    python experiments/42_rescore_secondary.py --bertscore
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ProjectPaths
from src.evaluation.metrics import batch_cosine, batch_bertscore

PANELS = {
    "familiar": "legacy_random",
    "duplicate": "disjoint_duplicate",
    "strict": "disjoint_prefix",
}
SOURCES = ("conditioned", "blind")


def _latest_details(directory: Path) -> Path:
    files = sorted(directory.glob("*_details.json"))
    if not files:
        raise FileNotFoundError(f"No details in {directory}")
    return files[-1]


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bertscore", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--panels", nargs="+", default=list(PANELS),
                        choices=list(PANELS))
    parser.add_argument("--sources", nargs="+", default=list(SOURCES),
                        choices=list(SOURCES))
    args = parser.parse_args()

    paths = ProjectPaths()
    for panel in args.panels:
        tag = PANELS[panel]
        for source in args.sources:
            folder = paths.results / f"M4_intersection_eval_{source}_rev_{tag}"
            details = _latest_details(folder)
            out = folder / f"{details.stem}_secondary.csv"
            if out.exists() and not args.force:
                print(f"{panel}/{source}: cached {out.name}")
                continue
            records = json.loads(details.read_text(encoding="utf-8"))
            refs = [r["reference_reply"] for r in records]
            baseline = [r["baseline"]["answer"] for r in records]
            feedback = [r["feedback"]["answer"] for r in records]
            print(f"{panel}/{source}: {len(records)} tickets, BGE ...")
            frame = pd.DataFrame({
                "ticket_id": [r["ticket_id"] for r in records],
                "delta_cosine": [r["deltas"]["delta_cosine"] for r in records],
                "baseline_cosine_bge": batch_cosine(baseline, refs, model="bge"),
                "feedback_cosine_bge": batch_cosine(feedback, refs, model="bge"),
            })
            frame["delta_cosine_bge"] = (
                frame["feedback_cosine_bge"] - frame["baseline_cosine_bge"]
            )
            if args.bertscore:
                print(f"{panel}/{source}: BERTScore ...")
                frame["baseline_bertscore_f1"] = batch_bertscore(baseline, refs)
                frame["feedback_bertscore_f1"] = batch_bertscore(feedback, refs)
                frame["delta_bertscore_f1"] = (
                    frame["feedback_bertscore_f1"] - frame["baseline_bertscore_f1"]
                )
            frame.to_csv(out, index=False)
            print(f"{panel}/{source}: wrote {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
