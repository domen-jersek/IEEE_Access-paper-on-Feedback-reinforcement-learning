# Feedback Reranking and Evaluation Validity for IT Support RAG

> **Current manuscript (IEEE Access resubmission).** The revised paper is
> *When Blind Feedback Harms: Evidence Density, Procedure Overlap, and the Data
> Boundary in RAG for IT Support*. Its central claims are that blind-feedback harm
> is concentrated in structurally unmatched, evidence-dense tickets, particularly
> onboarding and offboarding, that the strict panel also changes evidence density
> and intervention rate, so it is not a clean overlap control, and that pool
> scaling substantially attenuates the familiar blind loss without a demonstrated
> conditioned cost while no tested configuration eliminates it. The current
> manuscript does **not** evaluate a gate or claim that calibration substitutes for
> control. Sections below that describe learned gating, oracle framing or deployable
> blind feedback are retained as historical provenance for the earlier submission
> and are not claims of the revised paper.

> **Artifact status.** This repository contains the code, configurations, prompts,
> aggregate tables, figures, run manifests, feedback-score databases, FAISS index
> binaries (without their text-bearing title metadata), evaluation outputs and
> de-identified human-study ratings. The raw source ticket table, per-ticket
> generated-answer files and raw human-study exports are not included. See
> `REVIEWER_GUIDE.md` for the artifact map and reproduction levels.

> **Reviewers:** start with [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md) for the
> claim-to-artifact map, reproduction levels and what is intentionally local-only.

> **Protocol note.** Both judges see the training query and the candidate's
> recorded reply. The *conditioned* judge additionally sees the historical
> query's reference reply and the candidate title; the *blind* judge sees neither.
> The protocol contrast therefore compares two information configurations; it is
> not an isolation of reference access. All generated runs use one pinned
> generation regime (model, system prompt, response cache); every summary records
> a `generation_regime` block.

Jožef Stefan Institute, Ljubljana, Slovenia

---

## Table of Contents

1. [What this repository is](#what-this-repository-is)
2. [Research context and motivation](#research-context-and-motivation)
3. [Repository structure](#repository-structure)
4. [The data](#the-data)
5. [Data preparation (`data/`)](#data-preparation)
6. [The pipeline, module by module](#the-pipeline)
7. [Experimental design and anti-overfitting controls](#experimental-design)
8. [How to run the pipeline](#how-to-run-the-pipeline)
9. [Configuration and provenance](#configuration-and-provenance)
10. [Reproducibility](#reproducibility)

---

## What this repository is

This repository is a **from-scratch, standalone reimplementation** of a feedback-driven
retrieval system for IT support tickets. It is intentionally separated from prior
exploratory work (an earlier prototype lived in the `notebooks/` directory at the
repository root, which accumulated 227 ad-hoc evaluation runs and several versioned
feedback databases). This environment exists to satisfy journal-review-grade standards:

- every experiment is a single command-line invocation;
- every configuration is a frozen, versioned object;
- every output artifact carries a provenance hash;
- the train/dev/eval separation is explicit and enforced in code.

The code is organized as a Python package under `src/` driven by thin CLI entry
points under `experiments/`.

## Research context and motivation

IT service desks receive a steady stream of tickets that are *repetitive but not
perfectly repetitive*. A RAG system retrieves similar historical tickets (using
dense embeddings indexed by FAISS) and conditions a large language model on them to
generate a first reply. The central problem this work addresses:

> Text similarity is not the same as procedural correctness. Two tickets can share
> almost identical vocabulary (a "Citrix .ica file won't open" ticket vs. a Citrix
> troubleshooting ticket) yet require entirely different resolutions (a software-install
> form redirect vs. VPN troubleshooting steps).

The idea under study is to **augment retrieval with simulated feedback from an LLM judge**:
historical candidates that a judge (or, in deployment, past users) rated as useful get promoted
in the ranking, even if they are less textually similar to the query. The key open questions are:

1. **When** does feedback help, and when does it hurt? In particular, how do
   structural overlap and feedback-evidence density interact?
2. **Does the conditioned gain survive** a strict structurally disjoint boundary,
   and does the strict panel isolate overlap or also change evidence density?
3. **How do the two judge-information configurations differ**, and what can an
   independent encoder and a blinded expert assessment verify?

This repository provides the data engineering, retrieval, feedback-generation and
evaluation code needed to answer these questions. The historical gate and learned
policy code is kept for provenance; the current manuscript does not evaluate a
feasible gate.

## Repository structure

```
paper_ieee_access/
├── data/
│   ├── raw/                          # Immutable source data (see "The data")
│   └── processed/                    # Generated artifacts (recreatable; key splits committed)
│       ├── dataset.parquet           #   Canonicalized ticket table (1,595 rows)
│       ├── dataset_manifest.json     #   Provenance: source hash, row counts, schema
│       ├── taxonomy.csv              #   118 raw labels -> 17 intent classes
│       ├── procedure_groups.json     #   Near-duplicate group statistics
│       ├── splits/                   #   train/dev/eval splits (JSON + stratification reports)
│       ├── faiss_index/              #   FAISS index + metadata parquet
│       ├── baseline_difficulty.csv   #   Per-ticket top-1 FAISS similarity
│       └── feedback_*.db             #   Fresh LLM-judge feedback databases
│       ├── recommended_judging_depth.json  #  Data-driven top-K computation
│
├── src/                              # The Python package (imports are `from src...`)
│   ├── config.py                     #   ProjectPaths + frozen dataclasses (single source of truth)
│   ├── data/                         #   canonical.py, taxonomy.py, groups.py, split.py
│   ├── retrieval/                    #   encoder.py, index.py, search.py
│   ├── generation/                   #   prompts.py, client.py
│   ├── feedback/                     #   judge.py, builder.py, lift.py, loader.py
│   ├── gate/                         #   features.py, model.py
│   └── evaluation/                   #   protocol.py, runner.py, metrics.py, reporting.py
│
├── configs/                          # YAML experiment definitions (base + M1..M4 + gate)
├── experiments/                      # CLI entry points 00..06 + shared utils.py
├── tests/                            # Unit tests (pytest)
├── results/                          # Evaluation outputs (finalist and provenance runs committed)
├── pyproject.toml                    # Package + dependencies
├── requirements.txt
└── README.md
```

### Why `experiments/` and `src/` are separate

`src/` holds **reusable, testable logic** with no I/O side effects on source data.
`experiments/` are **thin orchestration scripts** that wire together components,
resolve paths via `ProjectPaths`, and write results. This separation means the core
retrieval/lift/gate logic is unit-testable, while the "run" scripts remain short and
auditable.

---

## The data

### Source

The raw source ticket table is **not included in this repository**. To rerun the
full pipeline on premises, place it at
`notebooks/tickets_large_first_reply_label.csv` (or point
`ProjectPaths.source_csv` at it) before running the data preparation steps. It
contains **1,597 rows** of anonymized IT support tickets with:

| Column | Meaning |
|--------|---------|
| `Ref` | Original enterprise ticket ID (e.g. `R-544314`) |
| `Title_anon` | Anonymized ticket title |
| `Description_anon` | Anonymized ticket description |
| `first_reply` | The actual first reply — the **reference answer** used for evaluation |
| `Team->Name` | Resolving team (37 distinct values) |
| `Service subcategory->Name` | Granular service category (149 distinct values) |
| `label_auto` | Auto-derived intent label (118 distinct values) |

### Canonicalization summary

`experiments/00_canonicalize.py` produces `dataset.parquet`:

- **1,595 finalized tickets**, each keyed by a clean `seq_id` (`R-1`..`R-1595`).
- 1 junk row dropped (missing `Ref`), 6 exact-duplicate rows deduplicated, 1 genuine
  `Ref` collision preserved (two physically distinct tickets sharing an ID).
- A **17-class intent taxonomy** built from the 118 `label_auto` values, documented
  field-by-field in `taxonomy.csv` (see `src/data/taxonomy.py`).
- **Near-duplicate procedure groups** computed via hashing of normalized title +
  subcategory + reply text (`procedure_groups.json`): 50 multi-ticket groups covering
  147 tickets. These are essential for the *disjoint* split (see below).

Key properties of the dataset that shaped the design:

- **Heavy class/team imbalance** — the top 3 teams hold ~39% of tickets; 14 teams have
  fewer than 10 tickets.
- **Repeated procedures** — 82 tickets share one identical software-form reply; many
  resolutions are boilerplate form-redirects.
- **Near-duplicates are common** — 265 rows share a (title, subcategory) group.

---

## Data preparation

### `src/data/canonical.py` — cleaning

- Drops rows with missing `Ref`, trims whitespace, normalizes newlines.
- Handles 7 `Ref` collisions (6 exact duplicates dropped, 1 genuine collision kept with
  a `_b` suffix).
- Assigns clean sequential IDs, adds length/no-op convenience columns.
- Writes the frozen parquet + a `dataset_manifest.json` recording the SHA-256 of the
  source CSV (so reviewers can verify the pipeline was run on the exact source data).

### `src/data/taxonomy.py` — intent classes

Maps 118 `label_auto` values to 17 `intent_class` values (`admin_rights`,
`software_license`, `offboarding`, `onboarding`, `vpn_access`, ... `other`). The full
mapping is committed to `taxonomy.csv`. Unmapped labels and low-frequency classes are
pooled into `other` for stratification and routing.

### `src/data/groups.py` — near-duplicate detection

Computes `reply_hash`, `title_subcat_hash`, and `combined_group_hash` per ticket.
`combined_group_hash` (reply + title + subcategory) defines groups of near-identical
tickets used by the disjoint split.

### `src/data/split.py` — train/dev/eval

Produces 3-way splits. The stratum (team × intent class) of every ticket is computed
and written to the companion `*_report.csv` for audit, **but the assignment itself is a
seeded random permutation** (`_assign_to_splits`), i.e. the splits are *randomized-but-
audited*, not stratified. This was discovered after the feedback DB had been built on the
seed-42 train split, so the splits were deliberately left unchanged (re-splitting would
invalidate `feedback_*.db` and the completed evaluation runs). The per-stratum composition
in the report CSVs is close to proportional because the dataset is large relative to the
number of strata; use those reports when describing the splits in the paper.

Two regimes are produced:

- **`random`** — 5 seeds (42, 123, 456, 789, 1024). Near-duplicates *may* cross splits,
  reflecting a realistic repetitive-ticket stream.
- **`disjoint`** — historical combined-hash split keyed on `combined_group_hash`
  (reply prefix + title + subcategory). It requires simultaneous matching and is
  **not procedure-disjoint**; the current manuscript's split audit explains why it
  is retained only for provenance.

Each split file (`split_seed{seed}.json`) records train/dev/eval `seq_id` lists plus
ticket counts; a companion `*_report.csv` records the per-stratum composition for audit.

---

## The pipeline

### `src/retrieval/`

| File | Purpose |
|------|---------|
| `encoder.py` | `TicketEncoder` — wraps `SentenceTransformer` (`all-MiniLM-L6-v2`), encodes `title + \n + description` with normalized embeddings. |
| `index.py` | `FAISSIndex` — `IndexFlatIP` inner-product index with `IndexIDMap`; build/search/save/load, plus `compute_ticket_similarity` for baseline difficulty, and `compute_recommended_judging_depth` for data-driven top-K selection. |
| `search.py` | Two retrieval paths: `retrieve_baseline` (FAISS-only top-k) and `retrieve_feedback` (FAISS + lift, top-k by `enhanced_score`), plus overlap/pool-feature helpers. |

Lift computation lives in `src/feedback/lift.py` (single source of truth) and is invoked
by `search.py` with routing-aware positive/negative counts.

#### How the feedback judging depth (top-K) is chosen

Feedback can only promote a candidate if the judge has scored it. So the number of
candidates judged per query determines the "promotion horizon" — candidates beyond
this depth get lift=0 and stay at their raw FAISS score.

`02_build_index.py` computes the data-driven answer: for every train query, it
retrieves the top-500 FAISS candidates and finds the last rank where
`FAISS_score >= FAISS_score_at_rank_5 - 0.20` (the lift cap). This is the
theoretical maximum rank a candidate could be promoted from (an upper bound —
in practice competition among lifted candidates shrinks this).

**Finding on this dataset:** FAISS scores are flat. The mean promotable rank is ~189
(p50=138, p75=321), and the 95th percentile exceeds even rank 500. This means
candidates hundreds of positions deep are still within 0.20 similarity of the top-5
— a consequence of the many near-duplicate tickets in the KB.

**Practical choice:** `03_build_feedback.py` reads `recommended_judging_depth.json`
and uses a fixed practical depth of **200 candidates per query** (covering ~12.5%
of the KB). Candidates beyond 200 still appear in retrieval at their raw FAISS
score — they just don't receive a feedback boost. The judging-depth computation
records exactly how many queries are capped by this budget so the paper can
report the coverage gap transparently.

### `src/generation/`

| File | Purpose |
|------|---------|
| `prompts.py` | Prompt templates: `build_generation_prompt` (first-reply generation) and `build_judge_prompt` (conditioned vs blind scoring). |
| `client.py` | `LLMClient` — async `AsyncOpenAI` with temperature 0, retries with backoff, optional SQLite response cache for exact reproducibility. Reads `OPENROUTER_API_KEY` / `OPENAI_API_KEY` / `OPENROUTER_BASE_URL` from the environment. |

### `src/feedback/`

| File | Purpose |
|------|---------|
| `lift.py` | Lift formulas: `laplace`, `tanh`, `bayesian_lcb`, with clamping and `positive_only` support. Works on float `pos`/`neg` — continuous scores flow through naturally. |
| `judge.py` | `FeedbackJudge` — batches candidate pairs through the LLM client and parses 0–1 scores. |
| `loader.py` | `FeedbackDB` (SQLite schema + insert/count) and `aggregate_feedback_scores` (raw scores → nested `{candidate: {scope: {pos, neg}}}` dict). Supports two aggregation modes (see below). |
| `builder.py` | `FeedbackBuilder` — orchestrates per-query FAISS retrieval at the data-determined depth (top-200) -> batched judge calls -> DB writes. Also includes `validate_feedback_pipeline()` for pre-flight diagnostics. |

#### How feedback aggregation works

Raw judges scores (0.0–1.0 per `(query, candidate)` pair) are stored in SQLite. At
**evaluation time**, they are aggregated into per-candidate, per-scope `pos`/`neg`
counts that feed into the lift formula. Two modes, selectable per run:

| Mode | How it works | Behavior |
|------|-------------|----------|
| `continuous` (default) | `pos = sum(scores)`, `neg = n − sum(scores)` | A candidate rated 0.75 by 100 queries gets `pos=75, neg=25` → strong lift. No information discarded. |
| `binary` | `score ≥ 0.80 → pos`, `score ≤ 0.40 → neg`, else ignored | A candidate rated 0.79 by 100 queries gets `pos=0, neg=0` → zero lift. Preserves the neutral band from the earlier SIKDD methodology. |

Because the raw scores are stored, you can switch modes **without rebuilding the
feedback DB** — pass `--agg-mode continuous` or `--agg-mode binary` to
`04_evaluate.py` and compare results side by side in the final report table.

**Lift formula (Laplace), the primary choice:**

```
p     = (pos + α) / (pos + neg + α + β)        # α = β = 1.0 (uniform Beta prior)
lift  = (p − 0.5) · min(1, n/2) · m            # m = 0.80 multiplier
lift  = clamp(lift, −cap, +cap)                # cap = 0.20
enhanced_score = faiss_score + lift
```

### `src/gate/`

| File | Purpose |
|------|---------|
| `features.py` | `extract_gate_features` — builds pre-generation feature vectors (retrieval confidence, margin/spread, lift statistics, evidence density, team/class one-hot, query length). |
| `model.py` | `train_evaluate_gate` — nested cross-validation (outer 5-fold, inner 3-fold GridSearchCV) over XGBoost and logistic regression; feature importance; final model fitting + thresholded prediction. |

Features are restricted to signals available **before generation** — no reference-reply
(oracle) leakage.

### `src/evaluation/`

| File | Purpose |
|------|---------|
| `protocol.py` | `evaluate_one_ticket` — retrieves baseline + feedback candidates, generates both replies in parallel, computes metrics and deltas. |
| `runner.py` | `EvaluationRunner` — async bulk evaluation with semaphore concurrency, interim saves every N tickets, final detail/summary JSON. |
| `metrics.py` | `cosine_similarity` (`multi-qa-MiniLM-L6-cos-v1`, independent of retrieval embedding), `rouge_l_f1`, and delta helpers. |
| `reporting.py` | Statistical tools: bootstrap CI, Wilcoxon signed-rank, Cohen's d, oracle-decile analysis, gate-cutoff sweep, oracle-ceiling analysis. |

---

## Experimental design

### Train / Dev / Eval separation (enforced)

| Split | Size (seed 42) | Role |
|-------|----------------|------|
| **train** | 878 | Builds the feedback memory; trains the learned gate. |
| **dev** | 319 | Method development, feature selection, gate threshold tuning. |
| **eval** | 398 | Touched exactly once for the final paper numbers. |

Hard guarantees:

1. **Feedback is built from train queries only.** Dev/eval query IDs never appear in
   the feedback database (asserted where feedback is loaded).
2. **Self-exclusion** — a query's own ticket is excluded from its FAISS candidate pool
   (and, for train-side gate training, its own feedback rows are leave-one-out removed).
3. **Dev for everything tunable** — thresholds, features, model selection happen on dev.
   Eval results are computed by a version-frozen config and never used to tune.

### Two evaluation regimes

- **Random (in-distribution):** mirrors production on a repetitive ticket stream.
- **Disjoint (procedure-separated):** near-duplicate procedures never cross the
  train/eval boundary, isolating genuine generalization.

Reporting the gap between these two regimes is itself a finding about overfitting.

### Multi-seed stability

Five random seeds produce independent splits. Headline results are reported as
**mean ± std** across seeds, never a single cherry-picked seed.

### Retrieval methods

| Method | Routing | Lift | Gating |
|--------|---------|------|--------|
| Baseline | none (FAISS-only) | none | none |
| M1 global | all feedback pooled | Laplace | none |
| M2 team-only | within team | Laplace | none |
| M3 class-only | within intent class | Laplace | none |
| M4 intersection | team ∩ class | Laplace | none |
| M gate learned | global + learned gate | Laplace | learned (XGBoost / logistic) |

---

### Statistical and provenance rules (P0–P6)

- **Grouped CV.** Gate models use `GroupKFold` by ticket; a ticket contributes one row per
  configuration, so row-level folds would leak.
- **Dev-frozen thresholds.** Policy cutoffs are selected on dev only; eval threshold sweeps are
  diagnostics, never the reported policy.
- **Clustered intervals.** Bootstrap CIs resample tickets, not rows.
- **Counterfactual decomposition.** Every gate is reported with the open/closed mean delta and
  harm rates of the tickets it removes (`learned_gate_decomposition.csv`).
- **Generation regimes.** Runs are comparable only within a regime; summaries record the regime id
  and a warm-cache flag, and the gate study prefers warm, anchored label sources.
- **Protocol framing.** Conditioned feedback is a retrospective information
  configuration; blind feedback is the deployable feedback construction, but its
  effect is not assumed. The revised manuscript does not claim an upper bound.

## How to run the pipeline

### 0. Setup

```bash
cd paper_ieee_access
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Unix:
source .venv/bin/activate

pip install -r requirements.txt
```

> The source CSV is read from the *parent* repository's `notebooks/` directory
> (`ProjectPaths.source_csv`). Point it at your own data by editing `src/config.py`.

### 1. Data preparation (offline)

```bash
python experiments/00_canonicalize.py   # -> dataset.parquet, taxonomy.csv, groups.json
python experiments/01_split.py          # -> splits/ (5 random + 1 disjoint)
python experiments/02_build_index.py    # -> faiss_index/ + baseline_difficulty.csv
```

The first download of `all-MiniLM-L6-v2` is ~90 MB.

### 2. Feedback generation (requires API)

Set your key:

```bash
$env:OPENROUTER_API_KEY="..."                # PowerShell
# export OPENROUTER_API_KEY="..."            # bash
```

**Recommended: validate first (20 queries, ~$0.50, ~2 minutes).**

```bash
python experiments/03_build_feedback.py --validate
```

This judges the top-200 FAISS candidates on 20 random train queries with both
protocols, then prints a diagnostic report:

```
VALIDATION SUMMARY
  [conditioned]  mean=0.63  positive=35%  negative=12%  neutral=53%
  [blind]        mean=0.58  positive=28%  negative=18%  neutral=54%
  Conditioned-vs-blind Pearson r: 0.72
Proceed with full build on 878 queries? [y/N]
```

Check that:
- Scores are spread across 0–1 (not all clustered near 0.5).
- The conditioned-vs-blind correlation is reasonable (r > 0.60).
- The positive/negative percentages make sense for your data.

If it looks good, answer `y` to continue with the full build. If something is wrong,
investigate without having spent $18 on 131K wasted calls.

**Full build:**

```bash
python experiments/03_build_feedback.py          # -> feedback_conditioned.db + feedback_blind.db
```

| What | Detail |
|------|--------|
| Judge model | `openai/gpt-luna-latest` |
| Candidates per query | top-200 FAISS (data-driven: covering the mean promotable depth of ~189; see Retrieval section for details) |
| Queries judged | 878 train queries only |
| Pairs per protocol | 878 × 200 = 175,600 |
| Total pairs | 351,200 (both protocols) |
| Approx. cost | ~$45 |
| Output | `feedback_conditioned.db` + `feedback_blind.db` (raw continuous scores in SQLite, ~15 MB each) |
| Caching | Judge responses are SHA-256 hashed → re-running resumes without re-incurring cost |
| Protocols | `conditioned` (judge sees query + ground-truth reply + candidate) and `blind` (judge sees only query + candidate — simulated real user) |

### 3. Evaluation (requires API)

```bash
# Dev split — iterate here for method development
python experiments/04_evaluate.py --method M1_global --split dev --seed 42
python experiments/04_evaluate.py --method M2_team   --split dev --seed 42
python experiments/04_evaluate.py --method M3_class  --split dev --seed 42
python experiments/04_evaluate.py --method M4_intersection --split dev --seed 42

# Compare continuous vs binary aggregation (same feedback DB, different lifts):
python experiments/04_evaluate.py --method M1_global --split dev --agg-mode binary

# Train split — produces the data for gate training
python experiments/04_evaluate.py --method M1_global --split train --seed 42

# Eval split — run ONCE at the very end
python experiments/04_evaluate.py --method M1_global --split eval --seed 42
```

Each run writes `results/<experiment_id>/<experiment_id>_<ts>_details.json` and a
`_summary.json`. The experiment ID includes the aggregation mode, so continuous and
binary runs get separate, non-overlapping result folders.

Useful flags:
- `--feedback-protocol blind` — use the blind feedback DB instead of conditioned.
- `--agg-mode binary` — use 0.80/0.40 threshold binarization instead of continuous aggregation.
- `--regime disjoint` — use the historical combined-hash split; it is not procedure-disjoint (see the split audit in the current manuscript) and is retained for provenance.
- `--seed 123` — switch to a different random split seed.

### 4. Learned gate (optional direction)

```bash
# First, evaluate the train split (needed for gate training targets)
python experiments/04_evaluate.py --method M1_global --split train --seed 42

# Then train the gate
python experiments/05_gate_cv.py \
    --details-json "results/M1_global_train_conditioned_continuous/*_details.json" \
    --feedback-protocol conditioned
```

Performs nested CV (outer 5-fold, inner 3-fold) over XGBoost + logistic regression and
writes `results/gate/gate_cv_results.json` + `feature_importance.json`.

### 5. Reporting

```bash
python experiments/06_report.py --input-dir results/ --output-dir results/report/
```

Produces `method_comparison.csv`, per-experiment `oracle_deciles_*.csv`, and
`gate_sweep_*.csv`.

### 6. Tests

```bash
pytest tests/ -v
```

---

## Configuration and provenance

- **API keys**: `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`), optional `OPENROUTER_BASE_URL`.
- **Judge model**: pinned in `experiments/03_build_feedback.py` as
  `JUDGE_MODEL = "openai/gpt-luna-latest"`. To change it, edit that variable and re-run.
- **Generator model**: set per-experiment in `configs/*.yaml` or `src/config.py`
  dataclasses — never hardcoded in the runner.
- **Lift, routing, gating parameters**: all live in `src/config.py` (frozen dataclasses)
  or `configs/*.yaml`. Nothing is hardcoded elsewhere.
- **Provenance**: `EvalConfig.config_hash` (SHA-256 of the serialized config) is stamped
  into every result record; data artifacts record the source CSV hash. This lets
  reviewers confirm a run used exactly the claimed configuration.

## Command reference

| Script | Key flags | Output |
|--------|-----------|--------|
| `00_canonicalize.py` | none | `dataset.parquet`, `taxonomy.csv`, `groups.json` |
| `01_split.py` | none | `splits/split_seed{42..1024}.json`, `*_disjoint.json` |
| `02_build_index.py` | none | `faiss_index/`, `baseline_difficulty.csv`, `recommended_judging_depth.json` |
| `03_build_feedback.py` | `--validate`, `--validate-only`, `--n-validate N`, `--seed`, `--regime` | `feedback_conditioned.db`, `feedback_blind.db` |
| `04_evaluate.py` | `--method`, `--split`, `--seed`, `--regime`, `--feedback-protocol`, `--agg-mode`, `--generator-model`, `--retriever`, `--lift`, `--scale-mode`, `--limit`, `--tag` | `results/<run>/*_details.json`, `*_summary.json`, `manifest.json` |
| `05_gate_cv.py` | `--details-json` (legacy) or `--features-parquet`, `--eval-features-parquet`, `--eval-details` | `results/gate/gate_cv_results.json`, `dev_eval.json`, `dev_policy_value.csv` |
| `06_report.py` | `--input-dir`, `--output-dir` | `results/report/method_comparison.csv`, `oracle_deciles_*.csv`, `gate_sweep_*.csv` |
| `07_validate_proxy.py` | `--runs`, `--models` | `results/proxy_validation/{report.json, per_ticket.csv}` |
| `08_rescore.py` | `--runs`, `--no-bertscore` | `results/rescored/method_comparison_v2.csv`, `<run>/*_rescored.csv` |
| `09_llm_judge_pairwise.py` | `--judge-model`, `--runs`, `--n` | `results/answer_judge/{scores.csv, summary.json}` |
| `10_feedback_calibration.py` | `--protocols`, `--saturation-queries` | `results/feedback_calibration/{report.json, reliability_*.csv, saturation.csv}` |
| `11_retriever_ladder.py` | `--split`, `--retrievers`, `--routings`, `--scale-modes`, `--kappas` | `results/retriever_ladder/{grid.csv, ladder_curve.csv, per_ticket.parquet, pools/}` |
| `12_learn_blend.py` | `--retriever`, `--lift`, `--scale-mode`, `--step` | `results/blend/{learned_weights.json, grid_train.csv, dev_eval.csv, gate_features_*.parquet}` |
| `17_gate_study.py` | `--tag`, `--retriever` | `results/gate_study_<tag>/{features_*.parquet, learned_gate.csv, learned_gate_decomposition.csv, learned_gate_proxy.csv, learned_gate_eval_sweep.csv, static_gate*.csv, multi_action.csv, gate_model.joblib, gate_meta.json, summary.json}` |
| `18_magnitude_policy.py` | `--features-dir`, `--tag` | `results/magnitude_policy/{policy_table.csv, decomposition.csv, action_selection.csv, dev/eval_predictions.parquet, summary.json}` |

See `REPRODUCE.md` for the ordered command list of the P0–P6 research programme.

## Reproducibility

- All LLM calls use `temperature=0`. Generation responses are cached in
  `data/cache/generation_cache.db` (key = model + temperature + prompt + system prompt);
  judge responses in `data/processed/judge_cache_*.db` and `data/cache/judge_pairwise_cache.db`.
- **Every experiment script writes `manifest.json`** into its output folder (git SHA + dirty
  flag, argv, resolved config + `config_hash`, sha256 of every input artifact, package
  versions) **and appends one row to `results/registry.csv`**. The registry is the
  authoritative index of what was run, when, from which commit, with which headline number.
- `requirements.lock.txt` is a `pip freeze` of the environment used for the runs.
- Splits are randomized-but-seeded (see the caveat under `src/data/split.py`); every seed's
  split file and composition report are committed.
- **Feedback DB across seeds**: `feedback_*.db` was judged for the seed-42 *train* queries
  only. Runs on other seeds exclude the evaluated split's query ids from the DB (leakage
  guard), so the feedback *source population* shrinks and shifts with the seed. Multi-seed
  results therefore test robustness to the *query* set, not to the feedback set. State
  this in the paper.
- **Backward compatibility of the P0–P3 code changes**: default CLI values reproduce the
  SIKDD replication runs bit-for-bit (folder names, `config_hash`, retrieval numerics;
  verified against the stored `*_details.json`). New behaviour is opt-in via flags; new
  record keys are additive.
- The FAISS index, feedback databases, and all downstream artifacts can be regenerated
  from the source CSV by running the numbered scripts in order.

### Known limitations to state in the paper
- The feedback judge and the primary generator are the same model (`gpt-5.6-luna`). The
  judge never sees generated answers (no evaluation leak), but a same-model preference
  alignment cannot be excluded; the `--generator-model openai/gpt-4o-mini` runs break this tie.
- The SIKDD answer metric (`multi-qa-MiniLM-L6-cos-v1`) is in the same model family as
  the retriever (`all-MiniLM-L6-v2`); `08_rescore.py` (bge cosine, BERTScore) and
  `09_llm_judge_pairwise.py` provide independent metrics.

---

## Contact

Jožef Stefan Institute, Dept. of Artificial Intelligence — HumAIne Horizon Europe project.
