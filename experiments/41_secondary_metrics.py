#!/usr/bin/env python3
"""41_secondary_metrics.py — summarize BGE and BERTScore deltas per panel.

Reads the `*_rescored.csv` files written by experiments/08_rescore.py for the six
primary generated runs and writes mean paired deltas with bootstrap intervals.
No model call.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.utils import git_info, make_run_id, write_run_manifest
from src.config import ProjectPaths


PANELS = {
    "familiar": "legacy_random",
    "duplicate": "disjoint_duplicate",
    "strict": "disjoint_prefix",
}
SOURCES = ("conditioned", "blind")
METRICS = ("delta_cosine", "delta_cosine_bge", "delta_bertscore_f1")


def _bootstrap(values: np.ndarray, n_resamples: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[draws].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_lower": float(np.percentile(means, 2.5)),
        "ci_upper": float(np.percentile(means, 97.5)),
    }


def _p_value(values: np.ndarray) -> float:
    if not np.any(values != 0):
        return float("nan")
    return float(stats.wilcoxon(values).pvalue)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs="+", default=["familiar", "strict"],
                        choices=list(PANELS))
    args = parser.parse_args()

    paths = ProjectPaths()
    run_id = make_run_id("secondary_metrics")
    out_dir = paths.results / "revision" / "secondary_metrics" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, inputs = [], []
    for panel in args.panels:
        tag = PANELS[panel]
        for source in SOURCES:
            folder = paths.results / f"M4_intersection_eval_{source}_rev_{tag}"
            files = sorted(folder.glob("*_secondary.csv"))
            if not files:
                files = sorted(folder.glob("*_details_rescored.csv"))
            if not files:
                raise FileNotFoundError(f"No rescored file in {folder}")
            path = files[-1]
            inputs.append(path)
            frame = pd.read_csv(path)
            for metric in METRICS:
                if metric not in frame:
                    continue
                values = frame[metric].dropna().to_numpy(float)
                block = _bootstrap(values)
                rows.append({
                    "panel": panel, "source": source, "metric": metric,
                    "n": len(values), **block,
                    "wilcoxon_p": _p_value(values),
                })

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "secondary_metrics.csv", index=False)
    write_run_manifest(out_dir, script="experiments/41_secondary_metrics.py",
                       args={"panels": PANELS, "sources": SOURCES,
                             "metrics": METRICS},
                       inputs=inputs, extra={"git": git_info()}, run_id=run_id)
    print(summary.round(4).to_string(index=False))
    print(f"outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
