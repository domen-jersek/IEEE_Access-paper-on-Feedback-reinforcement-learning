# Reviewer guide

This repository contains the code and numerical artifacts behind the IEEE Access
resubmission **When Blind Feedback Harms: Evidence Density, Procedure Overlap, and
the Data Boundary in RAG for IT Support**.

- Publication files (manuscript PDF, manuscript LaTeX, supplementary PDF/source,
  response letter and cover letter) are maintained locally and are not hosted in
  this repository.
- Reproduction: `REPRODUCE.md`; claim-to-artifact map below.

## Claim-to-artifact map

| Manuscript item | Artifact |
|---|---|
| Table 2, split overlap | `revision_ieee_access/01_data_protocol/tables/r1m7_split_overlap.csv` |
| Table 3, generated effects | `.../tables/generated_deltas.csv`, `generated_protocol_contrast.csv` |
| Table 4, decomposition | `.../tables/evidence_density.csv`, `subgroup_2x2.csv`, `overlap_evidence.csv` |
| Table 5, component ablation | `.../tables/dev_ablation.csv`, `dev_selection.csv` |
| Table 6, generated configuration grid | `.../tables/generated_ablation.csv`, `generated_ablation_contrast.csv` |
| Table 7, matched retrievers | `.../tables/matched_retrievers.csv` |
| Table 8, expert assessment | `.../tables/human_eval_combined.csv`, `human_eval_e1_summary.csv`, `human_eval_e2_summary.csv`, `human_eval_agreement_*.csv`; item-level data in `revision_ieee_access/02_human_study/results/` |
| Table 9, generation cost | `.../tables/generation_cost.csv` |
| Subgroup sensitivity | `.../tables/subgroup_class_effects.csv`, `subgroup_leave_one_team_out.csv`, `subgroup_regression.csv` |
| Statistical protocol | `.../tables/supplementary_statistics.csv`, `power_multiplicity.csv`, `paired_panel_contrasts.csv` |
| Seed robustness | `.../tables/r1m7_seed_robustness.csv` |
| Frozen run provenance | `revision_ieee_access/01_data_protocol/frozen_runs_v1.json` |
| Paired calibration contrasts | `.../tables/calibration_contrasts.csv` |
| Familiar per-ticket deltas | `.../tables/calibration_tickets_familiar.csv` |
| Strict per-ticket deltas and cross-development flag | `.../tables/calibration_tickets_strict.csv` |

All calibration contrasts are **exploratory**; they were computed after
configuration selection and are not used for confirmation.

## Latest calibration contrasts

Conditioned feedback, finalist minus alternative.

| Panel | Contrast | Estimate | 95% CI |
|---|---|---:|---:|
| Familiar (398) | finalist − legacy | +0.0036 | [−0.0049, +0.0122] |
| Familiar (398) | finalist − EB+pool | +0.0036 | [−0.0041, +0.0116] |
| Familiar (398) | legacy − EB+pool | −0.00004 | [−0.0104, +0.0104] |
| Strict, full (427) | finalist − EB+pool intersection | +0.0079 | [+0.0018, +0.0146] |
| Strict, full (427) | finalist − tuned Laplace | +0.0107 | [+0.0038, +0.0182] |
| Strict, full (427) | finalist − EB+pool Team | +0.0104 | [+0.0024, +0.0190] |
| Strict, full (427) | finalist − Backoff | +0.0194 | [+0.0091, +0.0299] |
| Strict, full (427) | finalist − legacy | +0.0040 | [−0.0016, +0.0100] |
| Strict, excluding cross-dev (266) | finalist − EB+pool intersection | +0.0091 | [+0.0012, +0.0179] |
| Strict, excluding cross-dev (266) | finalist − tuned Laplace | +0.0085 | [−0.0010, +0.0188] |
| Strict, excluding cross-dev (266) | finalist − EB+pool Team | +0.0087 | [−0.0021, +0.0200] |
| Strict, excluding cross-dev (266) | finalist − Backoff | +0.0203 | [+0.0084, +0.0327] |
| Strict, excluding cross-dev (266) | finalist − legacy | +0.0034 | [−0.0049, +0.0119] |

The exclusion set is 161 strict tickets that also appear in either development
set (77 familiar dev + 99 duplicate dev − 15 in both). Only the EB+pool
intersection comparison isolates pool scaling; the tuned, Team and Backoff
comparisons also change the prior, scope or fallback. Both the scaling-only
EB+pool contrast and the Backoff contrast retain intervals excluding zero after
exclusion. The change in statistical significance alone does not establish
selection bias.

## Human evaluation

Raters are identified only as E1 and E2. The sample contains 105 changed pairs,
35 per arm. Protocol and rubric: `revision_ieee_access/02_human_study/PROTOCOL.md`
and `STUDY_DESIGN.md`. Preference agreement is 31.4 % (Cohen's κ = 0.105).

## Reproduction levels

- **Public, offline**: aggregate tables, metric-only calibration tickets,
  de-identified ratings, feedback-score databases, FAISS index binaries (without
  title metadata), splits and the frozen manifest. Commands are in `REPRODUCE.md`.
- **On premises**: the full pipeline requires the raw source corpus, which is not
  included in this repository. Retrieval panels also require the text-bearing FAISS
  metadata; the public index binaries are for provenance and inspection.
- **New API calls**: regeneration and re-judging require hosted API access and are
  subject to model drift; the regime and prompt hashes are pinned.

## Not included

The raw source ticket table, per-ticket generated-answer files, raw human-study
exports, publication PDFs and LaTeX sources, submission staging files, private
correspondence, response letter and cover letter are not included in this
repository. The released evaluation artifacts and feedback-score databases
contain identifiers, scores and labels but no ticket text.
