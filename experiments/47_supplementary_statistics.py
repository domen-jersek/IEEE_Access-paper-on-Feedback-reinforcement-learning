#!/usr/bin/env python3
"""47_supplementary_statistics.py - complete inference table.

Combines the pre-specified family tests with a paired t-test and a team-cluster
bootstrap sensitivity check.  Writes one table with n, mean, median, SD, MDE,
raw and Holm-adjusted Wilcoxon/mean/t p-values, and the cluster-bootstrap mean
interval for every primary, reply-similarity and protocol-contrast cell.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.utils import make_run_id, setup_logging
from src.config import ProjectPaths

PANELS = {
    "legacy_random": "familiar",
    "disjoint_duplicate": "duplicate",
    "disjoint_prefix": "strict",
}
SOURCES = ("conditioned", "blind", "reply_embed_bge")
N_BOOT = 10_000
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


def sign_flip_p(values: np.ndarray, n_flips: int = N_BOOT,
                seed: int = SEED) -> float:
    observed = abs(values.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_flips, values.size))
    null = np.abs((signs * values).mean(axis=1))
    return float((1 + (null >= observed).sum()) / (1 + n_flips))


def latest_details(root: Path, panel: str, source: str) -> Path:
    folder = root / f"M4_intersection_eval_{source}_rev_{panel}"
    files = sorted(folder.glob("*_details.json"))
    if not files:
        raise FileNotFoundError(folder)
    return files[-1]


def load_records(path: Path) -> dict[str, dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for record in records:
        value = record.get("deltas", {}).get("delta_cosine")
        if value is not None:
            out[str(record["ticket_id"])] = {
                "delta": float(value),
                "team": str(record.get("expected_team", "unknown")),
            }
    return out


def cluster_bootstrap(values: np.ndarray, teams: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    unique = np.unique(teams)
    indices = {team: np.where(teams == team)[0] for team in unique}
    means = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        drawn = rng.choice(unique, size=unique.size, replace=True)
        sample = np.concatenate([values[indices[team]] for team in drawn])
        means[i] = sample.mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    setup_logging(20 if args.verbose else 30)

    paths = ProjectPaths()
    records = {
        (panel, source): load_records(latest_details(paths.results, panel, source))
        for panel in PANELS
        for source in SOURCES
    }
    power = pd.read_csv(
        paths.root / "revision_ieee_access" / "01_data_protocol" / "tables"
        / "power_multiplicity.csv"
    )

    rows = []
    families = {
        "A_primary": [(p, s) for p in PANELS for s in ("conditioned", "blind")],
        "B_reply": [(p, "reply_embed_bge") for p in PANELS],
    }
    for family, cells in families.items():
        for panel, source in cells:
            data = records[(panel, source)]
            values = np.asarray([v["delta"] for v in data.values()])
            teams = np.asarray([v["team"] for v in data.values()])
            t_p = float(stats.ttest_1samp(values, 0.0).pvalue)
            lo, hi = cluster_bootstrap(values, teams)
            match = power[(power.family == family) & (power.panel == panel)
                          & (power.source == source)]
            rows.append({
                "family": family, "panel": PANELS[panel], "source": source,
                "n": values.size, "n_clusters": np.unique(teams).size,
                "mean": values.mean(), "median": float(np.median(values)),
                "sd": values.std(ddof=1), "mde_80": float(match.mde_80.iloc[0]),
                "p_wilcoxon": float(match.p_raw.iloc[0]),
                "p_wilcoxon_holm": float(match.p_holm.iloc[0]),
                "p_mean": sign_flip_p(values),
                "p_t": t_p,
                "cluster_ci_lower": lo, "cluster_ci_upper": hi,
            })

    # Protocol contrasts, paired on common tickets.
    for panel in PANELS:
        common = sorted(set(records[(panel, "conditioned")]) &
                        set(records[(panel, "blind")]))
        values = np.asarray([
            records[(panel, "conditioned")][t]["delta"]
            - records[(panel, "blind")][t]["delta"] for t in common
        ])
        teams = np.asarray([records[(panel, "conditioned")][t]["team"] for t in common])
        t_p = float(stats.ttest_1samp(values, 0.0).pvalue)
        lo, hi = cluster_bootstrap(values, teams)
        match = power[(power.family == "C_contrast") & (power.panel == panel)]
        rows.append({
            "family": "C_contrast", "panel": PANELS[panel],
            "source": "conditioned_minus_blind", "n": values.size,
            "n_clusters": np.unique(teams).size,
            "mean": values.mean(), "median": float(np.median(values)),
            "sd": values.std(ddof=1), "mde_80": float(match.mde_80.iloc[0]),
            "p_wilcoxon": float(match.p_raw.iloc[0]),
            "p_wilcoxon_holm": float(match.p_holm.iloc[0]),
            "p_mean": sign_flip_p(values), "p_t": t_p,
            "cluster_ci_lower": lo, "cluster_ci_upper": hi,
        })

    table = pd.DataFrame(rows).sort_values(["family", "panel", "source"])
    for family in table.family.unique():
        mask = table.family == family
        table.loc[mask, "p_mean_holm"] = holm(table.loc[mask, "p_mean"].tolist())
        table.loc[mask, "p_t_holm"] = holm(table.loc[mask, "p_t"].tolist())

    run_id = make_run_id("supplementary_statistics")
    out_dir = paths.results / "revision" / "supplementary_statistics" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "supplementary_statistics.csv", index=False)
    target = (paths.root / "revision_ieee_access" / "01_data_protocol" / "tables"
              / "supplementary_statistics.csv")
    table.to_csv(target, index=False)
    print(table.round(4).to_string(index=False))
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
