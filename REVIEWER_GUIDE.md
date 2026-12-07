# Reviewer guide

This repository contains the code, frozen aggregate tables and de-identified
human-study records behind the IEEE Access resubmission:

> **When Blind Feedback Harms: Evidence Density, Procedure Overlap, and the Data
> Boundary in RAG for IT Support**

The manuscript is `access_revision.tex` (compiled: `paper.pdf`), assembled from
`revision_ieee_access/03_manuscript/revised/` by `build_access_revision.py`. The
supplementary material is in `revision_ieee_access/03_manuscript/supplementary/`.

## Claim-to-artifact map

| Manuscript item | Artifact |
|---|---|
| Table 2, split overlap | `revision_ieee_access/01_data_protocol/tables/r1m7_split_overlap.csv` |
| Table 3, generated effects | `.../tables/generated_deltas.csv`, `generated_protocol_contrast.csv` |
| Table 4, decomposition | `.../tables/evidence_density.csv`, `subgroup_2x2.csv` |
| Table 5, component ablation | `.../tables/dev_ablation.csv`, `dev_selection.csv` |
| Table 6, generated grid | `.../tables/generated_ablation.csv`, `generated_ablation_contrast.csv` |
| Table 7, matched retrievers | `.../tables/matched_retrievers.csv` |
| Table 8, expert assessment | `.../tables/human_eval_combined.csv`, `human_eval_e1_summary.csv`, `human_eval_e2_summary.csv`, `human_eval_agreement_*.csv` |
| Table 9, generation cost | `.../tables/generation_cost.csv` |
| Subgroup sensitivity | `.../tables/subgroup_class_effects.csv`, `subgroup_leave_one_team_out.csv`, `subgroup_regression.csv` |
| Statistical protocol | `.../tables/supplementary_statistics.csv`, `power_multiplicity.csv`, `paired_panel_contrasts.csv` |
| Seed robustness | `.../tables/r1m7_seed_robustness.csv` |
| Frozen run provenance | `revision_ieee_access/01_data_protocol/frozen_runs_v1.json` |

Human-study item-level ratings and agreement tables are in
`revision_ieee_access/02_human_study/results/`; the raters are identified only as
E1 and E2. The study design and rubric are in
`revision_ieee_access/02_human_study/PROTOCOL.md`.

## Reproducing the analyses

`REPRODUCE.md` lists the commands. Three levels are distinguished, matching
Section III-H of the manuscript:

1. **Without confidential data or API calls** — aggregate tables, item-level
   human ratings, frozen manifests, unit tests and synthetic-data checks.
2. **With the confidential corpus on premises** — canonicalization, splits,
   history-only indices, retrieval and generated panels.
3. **With new hosted API calls** — regeneration and re-judging, subject to model
   drift; the regime and prompt hashes are pinned.

## What is intentionally not in this repository

- The raw enterprise ticket corpus (`notebooks/tickets_large_first_reply_label.csv`
  is local-only). It is confidential and is not redistributed.
- Raw human-study exports and the rating database.
- Per-ticket run files that embed ticket or generated-answer text; only
  metric-only score tables and aggregate summaries are published.
- Judge and validation caches, which are regenerable.
- Private correspondence and internal deployment notes.

Public redistribution of the anonymized per-ticket revision artifacts is subject
to the authors' organizational approval, as stated in Section III-H of the
manuscript. The aggregate tables and de-identified ratings included here are the
material needed to check every reported number.

## Licenses

Code: MIT (`LICENSE`). Documentation and aggregate tables: CC BY 4.0
(`LICENSE-DOCS.md`).
