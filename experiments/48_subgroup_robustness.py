#!/usr/bin/env python3
"""48_subgroup_robustness.py - robustness of the central 2x2 subgroup.

Checks requested by the final review:
* team and intent-class composition of the 53 no-match/high-evidence tickets;
* leave-one-team-out sensitivity of that cell;
* the 2x2 decomposition under BGE cosine;
* baseline cosine and reference-reply length in all four cells;
* the conditioned-feedback interaction estimate and interval.

No generation or API calls.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.utils import make_run_id, setup_logging
from src.config import ProjectPaths

THRESHOLD = 10.0
N_BOOT = 10_000
SEED = 42


def latest_details(root: Path, source: str) -> Path:
    folder = root / f"M4_intersection_eval_{source}_rev_legacy_random"
    files = sorted(folder.glob("*_details.json"))
    if not files:
        raise FileNotFoundError(folder)
    return files[-1]


def latest_secondary(root: Path, source: str) -> Path:
    folder = root / f"M4_intersection_eval_{source}_rev_legacy_random"
    files = sorted(folder.glob("*_details_secondary.csv"))
    if not files:
        raise FileNotFoundError(folder)
    return files[-1]


def load_records(path: Path) -> dict[str, dict]:
    return {str(r["ticket_id"]): r for r in json.loads(path.read_text(encoding="utf-8"))}


def evidence_mean(record: dict) -> float:
    values = [
        float(c.get("evidence", {}).get("intersection", {}).get("n", 0) or 0)
        for c in record["baseline"]["retrieval"][:5]
    ]
    return float(np.mean(values))


def bootstrap_mean(values: np.ndarray, n_boot: int = N_BOOT,
                   seed: int = SEED) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, values.size, size=(n_boot, values.size))]
    means = draws.mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def interaction(values: np.ndarray, match: np.ndarray, high: np.ndarray,
                n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    design = np.column_stack([np.ones(values.size), match.astype(float),
                              high.astype(float), (match & high).astype(float)])
    coef = np.linalg.lstsq(design, values, rcond=None)[0]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    estimates = []
    for idx in draws:
        x = design[idx]
        y = values[idx]
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        estimates.append(beta[3])
    return float(coef[3]), float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(20 if args.verbose else 30)

    paths = ProjectPaths()
    groups = json.loads(
        (paths.root / "data/processed/revision/groups/prefix_template_v1.json")
        .read_text(encoding="utf-8")
    )["groups"]
    split = json.loads(
        (paths.root / "data/processed/splits/split_seed42.json").read_text(encoding="utf-8")
    )
    train_groups = {groups[t] for t in split["train"] if t in groups}

    rows = []
    for source in ("blind", "conditioned"):
        records = load_records(latest_details(paths.results, source))
        secondary = pd.read_csv(latest_secondary(paths.results, source))
        bge = dict(zip(secondary.ticket_id.astype(str), secondary.delta_cosine_bge))
        for ticket_id, record in records.items():
            match = groups.get(ticket_id) in train_groups
            evidence = evidence_mean(record)
            high = evidence >= THRESHOLD
            rows.append({
                "source": source, "ticket_id": ticket_id, "match": bool(match),
                "high": bool(high), "evidence": evidence,
                "delta_minilm": float(record["deltas"]["delta_cosine"]),
                "delta_bge": float(bge.get(ticket_id, np.nan)),
                "baseline_cosine": float(record["baseline"]["metrics"]["cosine"]),
                "reference_length": len(record.get("reference_reply", "")),
                "team": str(record.get("expected_team", "")),
                "class": str(record.get("expected_class", "")),
            })
    df = pd.DataFrame(rows)

    summary = []
    for source in ("blind", "conditioned"):
        subset = df[df.source == source]
        for match in (False, True):
            for high in (False, True):
                cell = subset[(subset.match == match) & (subset.high == high)]
                mean, lo, hi = bootstrap_mean(cell.delta_minilm.to_numpy())
                mean_bge, lo_bge, hi_bge = bootstrap_mean(
                    cell.delta_bge.dropna().to_numpy()
                )
                summary.append({
                    "source": source, "match": match, "high": high, "n": len(cell),
                    "delta_minilm": mean, "ci_lower": lo, "ci_upper": hi,
                    "delta_bge": mean_bge, "bge_ci_lower": lo_bge,
                    "bge_ci_upper": hi_bge,
                    "baseline_cosine": float(cell.baseline_cosine.mean()),
                    "reference_length": float(cell.reference_length.mean()),
                })
    summary_df = pd.DataFrame(summary)
    print("2x2")
    print(summary_df.round(4).to_string(index=False))

    harmful = df[(df.source == "blind") & (~df.match) & (df.high)]
    print("\nharmful cell n", len(harmful))
    print("teams")
    print(harmful.team.value_counts().to_string())
    print("classes")
    print(harmful["class"].value_counts().to_string())

    # Leave-one-team-out sensitivity of the harmful cell.
    base_mean, base_lo, base_hi = bootstrap_mean(harmful.delta_minilm.to_numpy())
    leave_out = []
    for team in sorted(harmful.team.unique()):
        kept = harmful[harmful.team != team]
        if len(kept) >= 5:
            mean, lo, hi = bootstrap_mean(kept.delta_minilm.to_numpy())
            leave_out.append({
                "team": team, "dropped_n": int(len(harmful) - len(kept)),
                "n": len(kept), "mean": mean, "ci_lower": lo, "ci_upper": hi,
            })
    leave_out_df = pd.DataFrame(leave_out).sort_values("mean")
    print("\nleave-one-team-out (harmful cell)")
    print(leave_out_df.round(4).to_string(index=False))

    # Conditioned interaction.
    cond = df[df.source == "conditioned"]
    coef, lo, hi = interaction(
        cond.delta_minilm.to_numpy(), cond.match.to_numpy(), cond.high.to_numpy()
    )
    cond_bge = cond.dropna(subset=["delta_bge"])
    coef_bge, lo_bge, hi_bge = interaction(
        cond_bge.delta_bge.to_numpy(), cond_bge.match.to_numpy(), cond_bge.high.to_numpy()
    )
    print(f"\nconditioned interaction MiniLM {coef:.4f} [{lo:.4f},{hi:.4f}]")
    print(f"conditioned interaction BGE    {coef_bge:.4f} [{lo_bge:.4f},{hi_bge:.4f}]")

    run_id = make_run_id("subgroup_robustness")
    out_dir = paths.root / "results" / "revision" / "subgroup_robustness" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "subgroup_2x2.csv", index=False)
    leave_out_df.to_csv(out_dir / "leave_one_team_out.csv", index=False)
    harmful[["ticket_id", "team", "class", "evidence", "delta_minilm", "delta_bge"]].to_csv(
        out_dir / "harmful_cell_tickets.csv", index=False
    )
    pd.DataFrame([{
        "source": "conditioned", "interaction_minilm": coef,
        "ci_lower_minilm": lo, "ci_upper_minilm": hi,
        "interaction_bge": coef_bge, "ci_lower_bge": lo_bge, "ci_upper_bge": hi_bge,
    }]).to_csv(out_dir / "conditioned_interaction.csv", index=False)
    target = paths.root / "revision_ieee_access" / "01_data_protocol" / "tables"
    summary_df.to_csv(target / "subgroup_2x2.csv", index=False)
    leave_out_df.to_csv(target / "subgroup_leave_one_team_out.csv", index=False)
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
