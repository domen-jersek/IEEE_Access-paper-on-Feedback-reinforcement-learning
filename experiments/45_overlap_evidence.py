#!/usr/bin/env python3
"""45_overlap_evidence.py — decompose blind feedback harm by overlap and evidence.

Existing-data analysis for the revision:
  1. 2x2 table (structural overlap x feedback evidence) on the familiar panel;
  2. sensitivity to the evidence threshold (5/10/15/20);
  3. evidence density, unchanged share and changed-only effects by panel;
  4. paired common-ticket contrasts between panels.

No generation, no API calls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.utils import git_info, make_run_id, write_run_manifest
from src.config import ProjectPaths

PANELS = {
    "familiar": "legacy_random",
    "duplicate": "disjoint_duplicate",
    "strict": "disjoint_prefix",
}
SOURCES = ("conditioned", "blind", "reply_embed_bge")


def latest_details(paths: ProjectPaths, panel: str, source: str) -> Path:
    folder = paths.results / f"M4_intersection_eval_{source}_rev_{panel}"
    files = sorted(folder.glob("*_details.json"))
    if not files:
        raise FileNotFoundError(f"No details in {folder}")
    return files[-1]


def load_records(paths: ProjectPaths, panel: str, source: str) -> dict[str, dict]:
    path = latest_details(paths, panel, source)
    records = json.loads(path.read_text(encoding="utf-8"))
    return {str(r["ticket_id"]): r for r in records}


def evidence_mean(record: dict) -> float:
    values = []
    for candidate in record["baseline"]["retrieval"][:5]:
        value = candidate.get("evidence", {}).get("intersection", {}).get("n", 0.0)
        values.append(float(value or 0.0))
    return float(np.mean(values)) if values else 0.0


def bootstrap(values: np.ndarray, n_resamples: int = 10000, seed: int = 42) -> dict:
    if len(values) == 0:
        return {"mean": float("nan"), "ci_lower": float("nan"),
                "ci_upper": float("nan"), "median": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[draws].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_lower": float(np.percentile(means, 2.5)),
        "ci_upper": float(np.percentile(means, 97.5)),
        "median": float(np.median(values)),
        "n": int(len(values)),
    }


def overlap_flags(paths: ProjectPaths) -> dict[str, bool]:
    groups_path = paths.root / "data" / "processed" / "revision" / "groups" / "prefix_template_v1.json"
    split_path = paths.root / "data" / "processed" / "splits" / "split_seed42.json"
    groups = json.loads(groups_path.read_text(encoding="utf-8"))["groups"]
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_groups = {groups[t] for t in split["train"] if t in groups}
    return {ticket: (group in train_groups) for ticket, group in groups.items()}


def main() -> int:
    paths = ProjectPaths()
    run_id = make_run_id("overlap_evidence")
    out_dir = paths.results / "revision" / "overlap_evidence" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    flags = overlap_flags(paths)
    records = {(tag, s): load_records(paths, tag, s) for tag in PANELS.values() for s in SOURCES}

    # 1/2. 2x2 decomposition on the familiar panel.
    rows = []
    for source in ("blind", "conditioned"):
        for threshold in (5, 10, 15, 20):
            for overlap in (True, False):
                for high in (False, True):
                    values = []
                    for ticket, record in records[("legacy_random", source)].items():
                        if flags.get(ticket, False) != overlap:
                            continue
                        density = evidence_mean(record)
                        if (density >= threshold) != high:
                            continue
                        values.append(record["deltas"]["delta_cosine"])
                    block = bootstrap(np.asarray(values, dtype=float))
                    rows.append({
                        "source": source, "threshold": threshold,
                        "overlap": overlap, "high_evidence": high,
                        **block,
                    })
    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir / "overlap_evidence.csv", index=False)

    # 3. Evidence density and changed-only effects by panel.
    density_rows = []
    for panel, tag in PANELS.items():
        for source in ("conditioned", "blind"):
            deltas, densities, changed = [], [], []
            candidate_counts = []
            for record in records[(tag, source)].values():
                delta = record["deltas"]["delta_cosine"]
                deltas.append(delta)
                densities.append(evidence_mean(record))
                for candidate in record["baseline"]["retrieval"][:5]:
                    candidate_counts.append(
                        float(candidate.get("evidence", {}).get("intersection", {}).get("n", 0.0) or 0.0)
                    )
                if delta != 0:
                    changed.append(delta)
            deltas_array = np.asarray(deltas, dtype=float)
            changed_array = np.asarray(changed, dtype=float)
            density_rows.append({
                "panel": panel, "source": source,
                "n": len(deltas_array),
                "mean_delta": float(deltas_array.mean()),
                "unchanged_share": float(np.mean(deltas_array == 0)),
                "changed_n": len(changed_array),
                "changed_mean": float(changed_array.mean()) if len(changed_array) else float("nan"),
                "mean_evidence": float(np.mean(densities)),
                "median_evidence": float(np.median(densities)),
                "zero_evidence_ticket_share": float(np.mean(np.asarray(densities) == 0)),
                "zero_evidence_candidate_share": float(np.mean(np.asarray(candidate_counts) == 0)),
            })
    pd.DataFrame(density_rows).to_csv(out_dir / "evidence_density.csv", index=False)

    # 4. Paired common-ticket across-panel contrasts.
    contrast_rows = []
    for source in SOURCES:
        for left, right in (("familiar", "strict"), ("duplicate", "strict")):
            left_records = records[(PANELS[left], source)]
            right_records = records[(PANELS[right], source)]
            common = sorted(set(left_records) & set(right_records))
            differences = np.asarray([
                left_records[t]["deltas"]["delta_cosine"] - right_records[t]["deltas"]["delta_cosine"]
                for t in common
            ], dtype=float)
            block = bootstrap(differences)
            contrast_rows.append({"left": left, "right": right, "source": source, **block})
    pd.DataFrame(contrast_rows).to_csv(out_dir / "paired_panel_contrasts.csv", index=False)

    write_run_manifest(
        out_dir, script="experiments/45_overlap_evidence.py",
        args={"panels": PANELS, "sources": SOURCES},
        inputs=[latest_details(paths, tag, s) for tag in PANELS.values() for s in SOURCES],
        extra={"git": git_info()}, run_id=run_id,
    )
    print("2x2 (threshold 10)")
    print(grid[grid.threshold.eq(10)].round(4).to_string(index=False))
    print("\nevidence density")
    print(pd.DataFrame(density_rows).round(4).to_string(index=False))
    print("\npaired common-ticket contrasts")
    print(pd.DataFrame(contrast_rows).round(4).to_string(index=False))
    print(f"\noutputs: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
