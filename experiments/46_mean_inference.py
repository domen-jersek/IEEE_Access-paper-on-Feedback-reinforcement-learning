#!/usr/bin/env python3
"""46_mean_inference.py - mean-based randomization inference.

The manuscript treats the paired mean difference as the primary statistic.  This
script supplies a test that matches that statistic: a two-sided sign-flip
randomization test on the per-ticket cosine differences (10,000 flips, fixed
seed).  It also Holm-corrects the mean-based p-values within the same three
families used by 29_power_multiplicity.py, and tests the paired common-ticket
across-panel contrasts on the same tickets.

Inputs are the frozen generated-panel details files.  No API calls.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.utils import make_run_id, setup_logging
from src.config import ProjectPaths

PANELS = {
    "legacy_random": "familiar",
    "disjoint_duplicate": "duplicate",
    "disjoint_prefix": "strict",
}
SOURCES = ("conditioned", "blind", "reply_embed_bge")
N_FLIPS = 10_000
SEED = 42


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def sign_flip_p(differences: np.ndarray, n_flips: int = N_FLIPS,
                seed: int = SEED) -> float:
    """Two-sided sign-flip randomization p-value for the mean."""
    differences = np.asarray(differences, dtype=float)
    observed = abs(differences.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_flips, differences.size))
    null = np.abs((signs * differences).mean(axis=1))
    # add-one correction keeps the test valid at the resolution of n_flips
    return float((1 + (null >= observed).sum()) / (1 + n_flips))


def latest_details(root: Path, panel: str, source: str) -> Path:
    folder = root / f"M4_intersection_eval_{source}_rev_{panel}"
    files = sorted(folder.glob("*_details.json"))
    if not files:
        raise FileNotFoundError(folder)
    return files[-1]


def load_deltas(path: Path) -> dict[str, float]:
    records = json.loads(path.read_text(encoding="utf-8"))
    values: dict[str, float] = {}
    for record in records:
        value = record.get("deltas", {}).get("delta_cosine")
        if value is not None:
            values[str(record["ticket_id"])] = float(value)
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(20 if args.verbose else 30)

    paths = ProjectPaths()
    deltas = {
        (panel, source): load_deltas(latest_details(paths.results, panel, source))
        for panel in PANELS
        for source in SOURCES
    }

    rows = []
    families = {
        "A_primary": [(p, s) for p in PANELS for s in ("conditioned", "blind")],
        "B_reply": [(p, "reply_embed_bge") for p in PANELS],
    }
    for family, cells in families.items():
        raw = [sign_flip_p(np.asarray(list(deltas[(p, s)].values()))) for p, s in cells]
        adjusted = holm(raw)
        for (panel, source), p_raw, p_holm in zip(cells, raw, adjusted):
            values = np.asarray(list(deltas[(panel, source)].values()))
            rows.append({
                "family": family,
                "panel": PANELS[panel],
                "source": source,
                "n": int(values.size),
                "mean": float(values.mean()),
                "p_mean_perm": p_raw,
                "p_mean_holm": p_holm,
            })

    # Protocol contrast: same tickets, conditioned minus blind.
    contrast_raw = []
    for panel in PANELS:
        common = sorted(set(deltas[(panel, "conditioned")]) &
                        set(deltas[(panel, "blind")]))
        values = np.asarray([
            deltas[(panel, "conditioned")][t] - deltas[(panel, "blind")][t]
            for t in common
        ])
        contrast_raw.append(values)
    contrast_holm = holm([sign_flip_p(v) for v in contrast_raw])
    for panel, values, p_holm in zip(PANELS, contrast_raw, contrast_holm):
        rows.append({
            "family": "C_contrast",
            "panel": PANELS[panel],
            "source": "conditioned_minus_blind",
            "n": int(values.size),
            "mean": float(values.mean()),
            "p_mean_perm": sign_flip_p(values),
            "p_mean_holm": p_holm,
        })

    table = pd.DataFrame(rows).sort_values(["family", "panel", "source"])
    run_id = make_run_id("mean_inference")
    out_dir = paths.results / "revision" / "mean_inference" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "mean_inference.csv", index=False)

    # Paired across-panel contrasts on common tickets (familiar minus strict
    # and duplicate minus strict), matching experiments/45_overlap_evidence.py.
    paired_rows = []
    rng = np.random.default_rng(SEED)
    for source in ("conditioned", "blind", "reply_embed_bge"):
        for left in ("legacy_random", "disjoint_duplicate"):
            common = sorted(set(deltas[(left, source)]) &
                            set(deltas[("disjoint_prefix", source)]))
            values = np.asarray([
                deltas[(left, source)][t] - deltas[("disjoint_prefix", source)][t]
                for t in common
            ])
            draws = rng.integers(0, values.size, size=(N_FLIPS, values.size))
            means = values[draws].mean(axis=1)
            paired_rows.append({
                "left": PANELS[left],
                "right": PANELS["disjoint_prefix"],
                "source": source,
                "n": int(values.size),
                "mean": float(values.mean()),
                "ci_lower": float(np.percentile(means, 2.5)),
                "ci_upper": float(np.percentile(means, 97.5)),
                "p_mean_perm": sign_flip_p(values),
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(out_dir / "paired_common_ticket_tests.csv", index=False)

    print(table.round(4).to_string(index=False))
    print()
    print(paired.round(4).to_string(index=False))
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
