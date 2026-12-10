# REPRODUCE.md — revision and submitted-study commands

The current paper is the IEEE Access revision. Its commands are in **Revision**
below. The P0–P6 sections document the submitted study and are kept for
provenance; they are not the revision pipeline.

The revised manuscript is `access_revision.tex`, assembled from
`revision_ieee_access/03_manuscript/revised/` by `build_access_revision.py`.
Do not edit `access_revision.tex` directly:
run the build script, then compile with pdfLaTeX using the official IEEE Access class. The class, Formata fonts and journal logos are not redistributed here; obtain them from the IEEE Author Center template. The article-level tables and figures are rendered and checked from the committed aggregate tables.

All commands run from `paper_ieee_access/`. Every script writes an immutable
`manifest_<run_id>.json`, updates `manifest_latest.json`, and appends a row to
`results/registry.csv`. Set `USE_TF=0` once per shell to keep `transformers` from
importing TensorFlow (PowerShell: `$env:USE_TF='0'`). Install the dependencies
once with `python -m pip install -e ".[dev]"`.

## Revision — IEEE Access resubmission

### 0. Assemble and compile the manuscript

```powershell
python build_access_revision.py
pdflatex -interaction=nonstopmode access_revision.tex
pdflatex -interaction=nonstopmode access_revision.tex
cd revision_ieee_access/03_manuscript/supplementary
pdflatex -interaction=nonstopmode supplementary.tex
pdflatex -interaction=nonstopmode supplementary.tex
```

The official IEEE Access class, maps and fonts are not redistributed here. Obtain
them from the IEEE Author Center template and place them on the TeX search path.
The section files are the source of truth; the assembled `access_revision.tex` is
generated.

### 1. Data layer (no API calls)

```powershell
python experiments/19_data_protocol.py --data-protocol configs/revision/random_train_only_dev.yaml
python experiments/20_build_revision_data.py
python experiments/21_revision_retrieval_panels.py --protocol conditioned
python experiments/21_revision_retrieval_panels.py --protocol blind
python -m pytest tests/test_data_protocol.py tests/test_revision_boundaries.py -q
```

`20_` regenerates the versioned structural groups (duplicate and prefix rules),
five group-aware splits per rule, and the train/eval overlap audit. It is
deterministic: rerunning without `--overwrite` must not change a byte. `21_`
evaluates history-only retrieval panels and writes a private run directory.
Neither script calls a model or the API.

**Public-repository boundary.** Steps 1–4 use the raw ticket table,
`data/processed/dataset.parquet`, the text-bearing FAISS metadata and local run
directories. Those files are not in the public repository. They run on premises;
the committed aggregate tables are the public record.

### 2. Dev selection and ablation (no API calls)

```powershell
python experiments/22_revision_dev_lab.py
python experiments/22_revision_dev_lab.py --validate-eval
```

This writes the tuned-Laplace sweep, the one-factor ablation (legacy, tuned,
pool scaling, empirical Bayes, scope, backoff), and the finalist selection. The
published legacy cell (`m=0.80`, cap `0.20`) is one cell in the sweep, not a
special default.

### 3. Generated panels (API cost on cache misses)

The frozen finalist is `M4_intersection` with `laplace_eb`, `kappa=2`, absolute
scaling, `top_k=5`, `search_k=100`. Nine runs: three panels × three sources.

```powershell
foreach ($panel in 'legacy_random','disjoint_duplicate','disjoint_prefix') {
  foreach ($source in 'conditioned','blind','reply_embed_bge') {
    python experiments/23_revision_evaluate.py --panel $panel --source $source
  }
}
python experiments/26_generated_panels.py
```

The generation cache is keyed by the prompt and the pinned regime
(`51fd9f4b37e900bb`, `openai/gpt-5.6-luna`, temperature 0, system prompt hash
`524098066b407de3`). A warm cache reproduces the stored answers; a cold cache
requires `OPENROUTER_API_KEY`. The submitted study used a different judge
(`gpt-4o-mini`); do not pool the two regimes.

The generated configuration ablation for R1-M2/R2-13 uses the eval panels and the
tags `legacy_eval`, `tuned_eval`, `ebpool_eval`, `ebpool_team_eval` and
`lap_backoff_eval`; the EB-absolute finalist is the untagged run. It covers six
configurations, both protocols, and the familiar and strict panels. The exact
commands and the dev-selected tuned parameters are in
`revision_ieee_access/03_manuscript/GENERATED_ABLATION_PLAN.md`.

### 4. Freeze before the human study

```powershell
python experiments/27_freeze_runs.py --label v1
```

The freeze writes `results/revision/frozen/frozen_runs_v1.json` with the run
directories, details hashes, config hashes and generation regime. The sanitized
public record is `revision_ieee_access/01_data_protocol/frozen_runs_v1.json`.
Any later change to retrieval, answers, sample or A/B assignment requires a new
study version.

### 5. Aggregates, diagnostics and figures (no API calls)

Most commands in this section read the local per-ticket `*_details.json` files or
the local revision parquet tables produced in steps 1–4; they are not runnable
from the public repository alone. `36_revision_figures.py` is the public aggregate
step: it reads the committed tables under
`revision_ieee_access/01_data_protocol/tables/` and rebuilds the article figures.
`40_reorder_bibliography.py` is also standalone. The removed per-ticket JSONs and
FAISS metadata are not needed for the public aggregate figures; judge caches are
regenerable and are not needed by any aggregate step.

```powershell
python experiments/28_matched_retrievers.py
python experiments/29_power_multiplicity.py
python experiments/46_mean_inference.py
python experiments/48_subgroup_robustness.py
python experiments/49_subgroup_class_composition.py
python experiments/30_decision_and_cost.py
python experiments/34_lift_diagnostics.py --panel disjoint_prefix
python experiments/36_revision_figures.py
python experiments/37_flatten_submission.py
python experiments/40_reorder_bibliography.py
python experiments/38_generated_ablation.py --panels legacy_random disjoint_prefix
python experiments/43_format_generated_table.py
python experiments/45_overlap_evidence.py
# independent answer metric (BGE cosine; CPU, no API calls):
python experiments/42_rescore_secondary.py --panels familiar strict
python experiments/41_secondary_metrics.py --panels familiar strict
# BERTScore was not computed for the revision panels; add --bertscore if needed.
```

`28_` runs one feedback configuration across dense, BM25 and hybrid retrieval.
`29_` writes the three analysis families fixed before Holm correction (not
preregistered), the Wilcoxon Holm correction and the MDE. `46_`
writes the mean-based sign-flip randomization tests and their Holm correction, plus
the paired common-ticket across-panel tests; these are the primary inferential
statistics for the reported means. `30_` writes the generation cost. `34_` writes the score distribution,
vote saturation and scope priors. `49_` writes the class composition, class-stratified
effects and baseline-adjusted familiar coefficient (ticket-cluster bootstrap) for the
no-match/high-evidence cells. `36_` writes the main figures from the
committed aggregate tables.

### 6. Human evaluation

```powershell
python experiments/33_human_eval.py --package data/processed/revision/study/v1 `
  --ratings revision_ieee_access/02_human_study/evaluation_e1/ratings.csv --label e1
```

Both experts completed all 105 items. Pass both files; the script matches the
common items and reports agreement and the combined estimate:

```powershell
python experiments/33_human_eval.py --package data/processed/revision/study/v1 `
  --ratings revision_ieee_access/02_human_study/evaluation_e1/ratings.csv `
  --ratings revision_ieee_access/02_human_study/evaluation_e2/ratings.csv `
  --label both_full
```

The raw rating exports and the study package are git-ignored. De-identified item-level
ratings and aggregate tables are committed under
`revision_ieee_access/02_human_study/results/`; the evaluation artifacts and
`feedback-score` databases are included in the repository, while the raw source
ticket table, per-ticket generated-answer files and raw rating exports are not.

### 7. Tests

```powershell
python -m pytest -q
```

The suite covers the data protocol, revision boundaries, the lift formulas, the
human-eval analysis (including two-rater agreement) and the frozen configuration.
The human-eval tests are `tests/test_human_eval.py`; the data-boundary tests are
`tests/test_data_protocol.py` and `tests/test_revision_boundaries.py`.

### 8. What is reproducible without the raw source corpus

- All aggregate tables and figures from the committed CSVs.
- The human-evaluation analysis from aggregate or raw ratings on premises.
- The unit tests and the synthetic data-protocol validation.
- The FAISS index binaries are public, but their title metadata is not; retrieval
  panels require the source corpus on premises.
- The full pipeline and generated panels only on premises with the corpus; new
  API calls may hit hosted-model drift, so the regime and hashes are pinned
  rather than claiming bit-level reproducibility.

## Submitted study (historical, P0–P6)

Already completed before this programme (SIKDD replication, luna generator, dev split, seed 42):
`baseline`, `M1_global` (conditioned/blind/binary), `M2_team`, `M3_class`, `M4_intersection`
→ `results/*_dev_conditioned_*/`. These are the reference runs; nothing below modifies them.

## P0 — sanity

```powershell
python -m pytest -q                                                   # 43 tests
python experiments/04_evaluate.py --method M2_team --limit 3 --tag smoke   # ~$0.05; run twice -> 2nd run = 100% cache hits
```
Check: `results/M2_team_dev_conditioned_continuous_smoke/manifest_latest.json` exists, a row was appended to
`results/registry.csv`, the second run's `*_summary.json` shows `generation_cache.misses = 0`.
Delete the smoke folder afterwards (or keep it; it is tagged).

## P1 — methodological validity (all free except 09)

```powershell
python experiments/07_validate_proxy.py                     # proxy vs generated deltas (minilm + bge reply-sim; bge encodes 1,595 replies once, ~10 min CPU)
python experiments/10_feedback_calibration.py               # judge reliability, scope priors, lift saturation on 319 dev pools
python experiments/14_audit_identical_prompts.py             # correct diagnostic for legacy duplicate-generation deltas
python experiments/08_rescore.py                            # bge cosine + BERTScore on stored answers of all dev runs (CPU, ~20-40 min); add --no-bertscore for a fast first pass
python experiments/09_llm_judge_pairwise.py --judge-model <NON-OPENAI MODEL ID> --runs M2_team_dev_conditioned_continuous M4_intersection_dev_conditioned_continuous M1_global_dev_conditioned_continuous   # ~600 calls, cached
```
Decision gate 1 (`results/proxy_validation/report.json -> decision`):
`adopt_for_config_selection` must be true to use the ladder/blend sweeps for choosing configs.
If `adopt_for_per_ticket_labels` is false, the learned gate is still trained on proxy labels but
must be *reported* on generated labels (05_gate_cv.py --eval-details does this).

## P2 — retriever ladder (free)

```powershell
python experiments/02_build_index.py --embedder bge          # data/processed/faiss_index_bge/ (~5 min CPU)
python experiments/11_retriever_ladder.py --split dev         # ~15-30 min CPU (cross-encoder on 319x100 pairs, cached)
```
Read `results/retriever_ladder/ladder_curve.csv` (retriever strength vs best feedback gain,
coverage confound) and `grid.csv`. Decision gate 2: does team/intersection feedback still
gain on `hybrid_rrf`, `dense_bge`, `ce_rerank`?

## P3 — granularity (free)

```powershell
python experiments/12_learn_blend.py                                     # laplace, absolute; weights learned on train (per-query LOO), evaluated on dev
python experiments/12_learn_blend.py --lift laplace_eb --tag eb          # calibrated lift variant
python experiments/12_learn_blend.py --retriever hybrid_rrf --scale-mode pool_std --tag hybrid   # if P2 says hybrid is the right base
python experiments/13_feedback_volume_curve.py
$d=(Get-ChildItem results/M4_intersection_dev_conditioned_continuous/*_details.json | Sort-Object LastWriteTime | Select-Object -Last 1).FullName
python experiments/05_gate_cv.py --features-parquet results/blend_eb/gate_features_train_M4_intersection.parquet --eval-features-parquet results/blend_eb/gate_features_dev_M4_intersection.parquet --eval-details $d --tag eb_m4
python experiments/11_retriever_ladder.py --split eval --retrievers dense_minilm bm25 hybrid_rrf --tag eval
python experiments/11_retriever_ladder.py --split eval --regime disjoint --retrievers dense_minilm bm25 hybrid_rrf --tag disjoint
```

## P4 — generation confirmation (API cost, finalists only; ~$4 per dev run with luna)

```powershell
# finalists on dev (luna)
python experiments/04_evaluate.py --method M4_intersection --lift laplace_eb
python experiments/04_evaluate.py --method M5_backoff --lift laplace_eb --min-evidence 2
python experiments/04_evaluate.py --method M2_team --lift laplace_eb
python experiments/04_evaluate.py --method M4_intersection --retriever hybrid_rrf --lift laplace_eb --scale-mode pool_std --pool-lambda 2
python experiments/04_evaluate.py --method baseline --retriever hybrid_rrf
# economic parity (generator != feedback judge)
python experiments/04_evaluate.py --method baseline --generator-model openai/gpt-4o-mini
python experiments/04_evaluate.py --method M2_team --lift laplace_eb --generator-model openai/gpt-4o-mini
python experiments/04_evaluate.py --method M4_intersection --lift laplace_eb --generator-model openai/gpt-4o-mini
# robustness
python experiments/04_evaluate.py --method M2_team --seed 123 ; python experiments/04_evaluate.py --method M4_intersection --seed 123
python experiments/04_evaluate.py --method M2_team --seed 456 ; python experiments/04_evaluate.py --method M4_intersection --seed 456
python experiments/04_evaluate.py --method M2_team --split eval ; python experiments/04_evaluate.py --method M4_intersection --split eval
python experiments/04_evaluate.py --method M4_intersection --split eval --regime disjoint
# independent metrics on the new runs
python experiments/08_rescore.py --force
python experiments/09_llm_judge_pairwise.py --judge-model <NON-LUNA MODEL ID> --runs M2_team_dev_conditioned_continuous M4_intersection_dev_conditioned_continuous M1_global_dev_conditioned_continuous
python experiments/06_report.py
```

## Paper notebooks

```powershell
python notebooks/build_ieee_notebooks.py
python notebooks/validate_ieee_notebooks.py --execute
```

Open from the `notebooks/` directory. The suite is analysis + modeling, with an
explanation on every output:

| Notebook | Type | Content |
|----------|------|---------|
| `02_protocol_and_validity.ipynb` | analysis | corpus, splits, feedback protocols, judge calibration, proxy validity |
| `03_when_feedback_helps.ipynb` | analysis | conditional benefit, evidence, scope, volume, ceilings, retriever ladder, negative controls |
| `04_modeling_the_prior.ipynb` | modeling | lift formulas, centering, pool-relative scaling, backoff, blend null, aggression tradeoff |
| `05_modeling_the_control_policy.ipynb` | modeling | pre-generation gating, dev→eval methodology, policy value, ceiling recovery |
| `06_final_results_and_claims.ipynb` | results | locked configuration, dev + eval results, robustness, independent metrics, judge, claim ledger |
| `07_general_gate.ipynb` | modeling | general gate (grouped CV, dev-frozen thresholds), decomposition, magnitude policy, live gated runs |

## P5 — general gate study (fixed methodology)

```powershell
# one gate across all routing signals and both protocols, dev -> eval
# (GroupKFold by ticket, thresholds frozen on dev, clustered CIs, decomposition)
python experiments/17_gate_study.py --tag general

# semantic relevance-filter routings (offline negative result)
python experiments/11_retriever_ladder.py --routings M4_intersection M5_backoff semantic_intersection_tau0.6 semantic_intersection_tau0.7 semantic_backoff_tau0.6 semantic_backoff_tau0.7 --tag semantic
python experiments/11_retriever_ladder.py --feedback-protocol blind --routings M4_intersection M5_backoff semantic_intersection_tau0.6 semantic_intersection_tau0.7 semantic_backoff_tau0.6 semantic_backoff_tau0.7 --tag semantic_blind
```

## P6 — magnitude-aware control policy

```powershell
# expected-delta regression + cost-sensitive policy + action selection (free)
python experiments/18_magnitude_policy.py

# live gated evaluation (dev verification + eval; cache-only after the prompts are warm)
python experiments/04_evaluate.py --method M4_intersection --gating-model results/gate_study_general/gate_model.joblib --gating-threshold 0.3
python experiments/04_evaluate.py --method M4_intersection --split eval --gating-model results/gate_study_general/gate_model.joblib --gating-threshold 0.3
python experiments/04_evaluate.py --method M5_backoff --lift laplace_eb --prior-strength 2 --scale-mode pool_std --pool-lambda 0.5 --min-evidence 2 --feedback-protocol blind --gating-model results/gate_study_general/gate_model.joblib --gating-threshold 0.3
python experiments/04_evaluate.py --method M5_backoff --lift laplace_eb --prior-strength 2 --scale-mode pool_std --pool-lambda 0.5 --min-evidence 2 --feedback-protocol blind --split eval --gating-model results/gate_study_general/gate_model.joblib --gating-threshold 0.3
```

Regeneration note
- Dev runs generated before 2026-09-17 had no response cache and are not reproducible; the affected
  dev configurations were regenerated on 2026-09-22 and now carry a `generation_regime` block
  (regime id, cache hits/misses, `warm` flag). Only warm runs of the same regime are compared.

Notes
- Baseline runs generate once per ticket (feedback == baseline), so a baseline run costs half a method run.
- Any method ticket whose baseline and feedback prompts are identical also generates once, preventing nondeterministic false deltas.
- `--generator-model` changes the folder suffix (`_gen<model>`); the feedback DB / judge are unchanged.
- Runs on seeds != 42 use the seed-42 feedback DB minus the evaluated split (see README "Feedback DB across seeds").
