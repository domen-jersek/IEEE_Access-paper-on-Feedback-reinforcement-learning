#!/usr/bin/env python3
"""38_generated_ablation.py — aggregate the generated configuration ablation.

Reads the generated run folders produced by 23_revision_evaluate.py and writes
paired cosine effects, bootstrap intervals and conditioned-minus-blind contrasts.
No model or API call: answers and metrics are already stored.

The frozen finalist (empirical Bayes, kappa=2, Team-intersection, absolute
scaling) is the untagged run. The ablation cells carry the tags ``legacy_eval``,
``tuned_eval`` and ``ebpool_eval``.

Example:
    python experiments/38_generated_ablation.py --panels legacy_random disjoint_prefix
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.utils import file_sha256, git_info, make_run_id, setup_logging
from src.config import ProjectPaths
from src.data.artifacts import write_once_json

# label -> tag suffix (None means the untagged frozen finalist)
CONFIGS = {
    "legacy": "legacy_eval",
    "tuned": "tuned_eval",
    "eb_absolute": None,
    "eb_pool": "ebpool_eval",
    "eb_pool_team": "ebpool_team_eval",
    "lap_backoff": "lap_backoff_eval",
}
SOURCES = ("conditioned", "blind")


def _latest_details(directory: Path) -> Path:
    files = sorted(directory.glob("*_details.json"))
    if not files:
        raise FileNotFoundError(f"No details in {directory}")
    return files[-1]


def _delta(records: list[dict], metric: str = "delta_cosine") -> pd.Series:
    values = {}
    for record in records:
        value = record["deltas"].get(metric)
        if value is not None:
            values[record["ticket_id"]] = value
    return pd.Series(values, dtype=float)


def _bootstrap(values: np.ndarray, n_resamples: int = 5000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[draws].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_lower": float(np.percentile(means, 2.5)),
        "ci_upper": float(np.percentile(means, 97.5)),
        "median": float(np.median(values)),
    }


def _p_value(values: np.ndarray) -> float:
    if not np.any(values != 0):
        return float("nan")
    return float(stats.wilcoxon(values).pvalue)


def _folder(split: str, source: str, panel: str, tag: str | None) -> str:
    stem = f"M4_intersection_{split}_{source}_rev_{panel}"
    return f"{stem}_abl_{tag}" if tag else stem


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs="+", default=["legacy_random", "disjoint_prefix"])
    parser.add_argument("--split", default="eval", choices=["dev", "eval"])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(20 if args.verbose else 30)

    paths = ProjectPaths()
    run_id = make_run_id("generated_ablation")
    out_dir = paths.results / "revision" / "generated_ablation" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, per_ticket, runs_meta, missing = [], {}, {}, []
    for panel in args.panels:
        for label, tag in CONFIGS.items():
            for source in SOURCES:
                folder = _folder(args.split, source, panel, tag)
                run_dir = paths.results / folder
                key = (panel, label, source)
                try:
                    details_path = _latest_details(run_dir)
                except FileNotFoundError:
                    missing.append(str(run_dir))
                    continue
                records = json.loads(details_path.read_text(encoding="utf-8"))
                values = _delta(records)
                per_ticket[key] = values
                runs_meta[f"{panel}/{label}/{source}"] = {
                    "run_dir": str(run_dir),
                    "details": details_path.name,
                    "details_sha256": file_sha256(details_path),
                    "n_records": len(records),
                }
                block = _bootstrap(values.to_numpy())
                rows.append({
                    "panel": panel, "config": label, "source": source,
                    "n": len(values), **block,
                    "wilcoxon_p": _p_value(values.to_numpy()),
                    "pct_improved": float((values > 0).mean()),
                    "pct_worsened": float((values < 0).mean()),
                    "pct_unchanged": float((values == 0).mean()),
                    "mean_abs_delta": float(np.abs(values).mean()),
                })

    contrasts = []
    for panel in args.panels:
        for label in CONFIGS:
            joined = pd.concat([
                per_ticket.get((panel, label, "conditioned"), pd.Series(dtype=float)).rename("conditioned"),
                per_ticket.get((panel, label, "blind"), pd.Series(dtype=float)).rename("blind"),
            ], axis=1).dropna()
            if joined.empty:
                continue
            difference = (joined["conditioned"] - joined["blind"]).to_numpy()
            block = _bootstrap(difference)
            contrasts.append({
                "panel": panel, "config": label,
                "contrast": "conditioned_minus_blind", "n": len(difference),
                **block, "wilcoxon_p": _p_value(difference),
            })

    # Paired change from the finalist within the same panel and source.
    for panel in args.panels:
        for label in CONFIGS:
            if label == "eb_absolute":
                continue
            for source in SOURCES:
                joined = pd.concat([
                    per_ticket.get((panel, label, source), pd.Series(dtype=float)).rename("cell"),
                    per_ticket.get((panel, "eb_absolute", source), pd.Series(dtype=float)).rename("finalist"),
                ], axis=1).dropna()
                if joined.empty:
                    continue
                difference = (joined["cell"] - joined["finalist"]).to_numpy()
                block = _bootstrap(difference)
                contrasts.append({
                    "panel": panel, "config": label,
                    "contrast": f"{source}_minus_finalist", "n": len(difference),
                    **block, "wilcoxon_p": _p_value(difference),
                })

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "generated_ablation.csv", index=False)
    pd.DataFrame(contrasts).to_csv(out_dir / "generated_ablation_contrast.csv", index=False)
    write_once_json(out_dir / "summary.json", {
        "run_id": run_id,
        "panels": args.panels,
        "split": args.split,
        "metric": "delta_cosine (generated answer vs recorded reference reply)",
        "configs": CONFIGS,
        "runs": runs_meta,
        "missing": missing,
        "git": git_info(),
    })
    print(summary.round(4).to_string(index=False))
    print("\n=== CONTRASTS ===")
    print(pd.DataFrame(contrasts).round(4).to_string(index=False))
    if missing:
        print("\nMISSING RUNS:")
        for item in missing:
            print(" ", item)
    return 0 if not missing else 2


if __name__ == "__main__":
    sys.exit(main())
