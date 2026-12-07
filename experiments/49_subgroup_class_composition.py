#!/usr/bin/env python3
"""49_subgroup_class_composition.py - class composition and baseline-adjusted contrast.

Compares the familiar and strict no-match/high-evidence cells using existing
generated-answer artifacts.  Writes:

* subgroup_class_composition.csv - ticket counts by panel and intent class;
* subgroup_class_effects.csv    - mean blind change and bootstrap interval by class,
  plus the familiar contrast excluding onboarding and offboarding;
* subgroup_regression.csv       - familiar-panel coefficient from an OLS of the
  blind change on baseline cosine, before and after class indicators.

No generation or API calls.  Bootstrap resamples tickets.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ProjectPaths

THRESHOLD = 10.0
N_BOOT = 10_000
SEED = 42
PANEL_TAGS = {"familiar": "legacy_random", "strict": "disjoint_prefix"}


def latest_details(paths: ProjectPaths, panel: str) -> Path:
    folder = paths.results / f"M4_intersection_eval_blind_rev_{PANEL_TAGS[panel]}"
    files = sorted(folder.glob("*_details.json"))
    if not files:
        raise FileNotFoundError(folder)
    return files[-1]


def evidence_mean(record: dict) -> float:
    values = [
        float(c.get("evidence", {}).get("intersection", {}).get("n", 0) or 0)
        for c in record["baseline"]["retrieval"][:5]
    ]
    return float(np.mean(values))


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    draws = values[rng.integers(0, len(values), size=(N_BOOT, len(values)))].mean(axis=1)
    return float(values.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def ols_familiar(df: pd.DataFrame, controls: list[str]) -> np.ndarray:
    x = np.column_stack([np.ones(len(df)), df["familiar"].to_numpy(), df[controls].to_numpy()])
    y = df["delta"].to_numpy()
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta


def bootstrap_coef(df: pd.DataFrame, controls: list[str], rng: np.random.Generator) -> tuple[float, float, float]:
    estimate = float(ols_familiar(df, controls)[1])
    ids = df["ticket_id"].unique()
    rows_by_id = {ticket: np.where(df["ticket_id"].to_numpy() == ticket)[0] for ticket in ids}
    draws = []
    for _ in range(N_BOOT):
        sample_ids = rng.choice(ids, len(ids), replace=True)
        sample = df.iloc[np.concatenate([rows_by_id[ticket] for ticket in sample_ids])]
        try:
            draws.append(float(ols_familiar(sample, controls)[1]))
        except np.linalg.LinAlgError:
            continue
    return estimate, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main() -> int:
    paths = ProjectPaths()
    root = paths.root
    table_dir = root / "revision_ieee_access" / "01_data_protocol" / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    groups = json.loads(
        (root / "data" / "processed" / "revision" / "groups" / "prefix_template_v1.json")
        .read_text(encoding="utf-8")
    )["groups"]
    familiar_split = json.loads(
        (root / "data" / "processed" / "splits" / "split_seed42.json").read_text(encoding="utf-8")
    )
    strict_split = json.loads(
        (root / "data" / "processed" / "revision" / "splits" / "split_prefix_template_v1_seed42.json")
        .read_text(encoding="utf-8")
    )
    train_groups = {
        "familiar": {groups[t] for t in familiar_split["train"] if t in groups},
        "strict": {groups[t] for t in strict_split["train"] if t in groups},
    }

    rows: list[dict] = []
    for panel in ("familiar", "strict"):
        records = json.loads(latest_details(paths, panel).read_text(encoding="utf-8"))
        for record in records:
            ticket = str(record["ticket_id"])
            delta = record["deltas"].get("delta_cosine")
            baseline = record["baseline"].get("metrics", {}).get("cosine")
            if delta is None or baseline is None:
                continue
            if groups.get(ticket) in train_groups[panel]:
                continue
            evidence = evidence_mean(record)
            if evidence < THRESHOLD:
                continue
            rows.append(
                {
                    "panel": panel,
                    "ticket_id": ticket,
                    "class": record.get("expected_class") or "unknown",
                    "team": record.get("expected_team") or "unknown",
                    "evidence": evidence,
                    "delta": float(delta),
                    "baseline": float(baseline),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no no-match/high-evidence tickets found")

    composition = (
        df.groupby(["panel", "class"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
        .sort_values(["panel", "n"], ascending=[True, False])
    )
    composition.to_csv(table_dir / "subgroup_class_composition.csv", index=False)

    rng = np.random.default_rng(SEED)
    effect_rows: list[dict] = []
    for (panel, cls), group in df.groupby(["panel", "class"]):
        mean, lower, upper = bootstrap_mean(group["delta"].to_numpy(), rng)
        effect_rows.append(
            {"panel": panel, "class": cls, "n": len(group), "mean": mean,
             "ci_lower": lower, "ci_upper": upper}
        )
    for panel, group in df.groupby("panel"):
        mean, lower, upper = bootstrap_mean(group["delta"].to_numpy(), rng)
        effect_rows.append(
            {"panel": panel, "class": "all", "n": len(group), "mean": mean,
             "ci_lower": lower, "ci_upper": upper}
        )
    familiar = df[df["panel"].eq("familiar")]
    kept = familiar[~familiar["class"].isin(["onboarding", "offboarding"])]
    mean, lower, upper = bootstrap_mean(kept["delta"].to_numpy(), rng)
    effect_rows.append(
        {"panel": "familiar", "class": "excluding onboarding/offboarding",
         "n": len(kept), "mean": mean, "ci_lower": lower, "ci_upper": upper}
    )
    other = familiar[~familiar["class"].isin(["onboarding", "offboarding", "vpn_access"])]
    if len(other):
        mean, lower, upper = bootstrap_mean(other["delta"].to_numpy(), rng)
        effect_rows.append(
            {"panel": "familiar", "class": "other", "n": len(other), "mean": mean,
             "ci_lower": lower, "ci_upper": upper}
        )
    effects = pd.DataFrame(effect_rows)
    effects.to_csv(table_dir / "subgroup_class_effects.csv", index=False)

    df["familiar"] = (df["panel"] == "familiar").astype(int)
    df["onboard"] = (df["class"] == "onboarding").astype(int)
    df["offboard"] = (df["class"] == "offboarding").astype(int)
    regression_rows = []
    for model, controls in (
        ("baseline", ["baseline"]),
        ("baseline+class", ["baseline", "onboard", "offboard"]),
    ):
        estimate, lower, upper = bootstrap_coef(df, controls, rng)
        regression_rows.append(
            {"model": model, "term": "familiar", "estimate": estimate,
             "ci_lower": lower, "ci_upper": upper, "n": len(df),
             "n_unique": int(df["ticket_id"].nunique())}
        )
    pd.DataFrame(regression_rows).to_csv(table_dir / "subgroup_regression.csv", index=False)

    print(composition.to_string(index=False))
    print(effects.round(4).to_string(index=False))
    print(pd.DataFrame(regression_rows).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
