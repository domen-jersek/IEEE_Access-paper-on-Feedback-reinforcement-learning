# Paper spine — revision of Access-2026-52910

**Status:** final working document, updated 2026-12-03. The revised manuscript is
assembled in `access_revision.tex` from `revised/`; the submitted `access.tex` is
untouched. The generated ablation and the two-expert study are complete; the
remaining production steps are author photos, final Overleaf compile and
submission.

## Title

Recommended:

> **When Blind Feedback Harms: Evidence Density, Procedure Overlap, and the Data
> Boundary in RAG for IT Support**

Shorter alternative:

> **Dense but Unanchored: When Blind Feedback Harms Retrieval-Augmented Ticket
> Resolution**

Why not “The Same Reranking, the Opposite Sign”: the submitted title promises a
causal effect of the judge. The revision shows blind harm is concentrated in
no-match, evidence-dense tickets; the strict panel also removes most feedback
evidence, so the panel contrast does not isolate overlap.

## Abstract (target, ~200 words)

> Feedback from historical ticket–candidate pairs is widely used to rerank retrieval
> candidates in retrieval-augmented generation for IT support. We show that the
> blind, ticket-only version of this signal does not have a single effect: its harm
> depends on structural overlap with the historical base and on feedback evidence
> density. Using 1,595 enterprise tickets, we rebuild the evaluation so that
> retrieval, feedback and priors use only the training partition, and compare
> familiar, duplicate-removed and strict procedure-disjoint regimes. On the familiar
> panel, blind harm (−0.044) is concentrated in tickets with no structural match and
> dense evidence (−0.292); matched tickets are near neutral (−0.004). The strict
> panel removes the harm (+0.001), but it also reduces mean intersection evidence
> from 20.1 to 3.9 votes and leaves 52 % of answers unchanged, so it is not a clean
> overlap control. Conditioned feedback is positive in all panels but imprecise; a
> common-ticket contrast includes zero. A pool-scaled variant reduces blind harm but
> also reduces the conditioned gain, so calibration is a trade-off. A blinded
> assessment by two experts shows low agreement (preference kappa 0.105); neither
> confirms a difference on new procedures, and the familiar preference is
> rater-dependent and consistent with answer length.

## Research questions

- **RQ1 (data regime).** Does the feedback gain survive when evaluation tickets do
  not share a procedure or reply template with the historical base?
- **RQ2 (components).** Which part of the repair matters: prior, scale, scope, or
  backoff?
- **RQ3 (measurement).** Does expert procedural correctness agree with the automatic
  similarity metric, and what does each measure miss?
- **RQ4 (practice).** What should a team deploying feedback reranking do, and what
  should it not claim?

## Contributions

1. **Data regime as the experimental variable.** Structural groups (full reply or
   title+subcategory; a conservative prefix variant), group-aware splits, history-only
   retrieval for every retriever, feedback and priors restricted to the same allowed
   rows. The submitted “procedure-disjoint” split is shown not to be procedure-disjoint.
2. **A controlled decomposition of the candidate repairs.** Tuned Laplace under a
   matched search budget, empirical Bayes, pool-relative scaling, scope and backoff
   varied one at a time; matched retrievers under one feedback configuration. The
   retriever-strength conclusion is not supported once lift scale is held fixed.
3. **A decomposed blind harm and a calibration trade-off.** On the familiar panel,
   blind harm is concentrated in tickets without a structural match and with dense
   evidence; the strict panel also removes most feedback evidence, so it is not a
   clean overlap control. Conditioned effect is positive but imprecise. Calibration
   trades blind harm against conditioned gain; no configuration removes both.
4. **A two-expert validity check.** 105 blinded ratings from each of two GFT
   experts; agreement is low (preference κ=0.105). Neither confirms a difference on
   new procedures; familiar preference is rater-dependent and length-consistent;
   expert and cosine metric diverge. This is suggestive evidence that similarity is
   not procedural correctness.

## Structure

| Section | Purpose | Main evidence |
|---|---|---|
| 1 Introduction | problem, findings, contributions | — |
| 2 Related work | positioning, prior-work table | SIKDD 2025/2026 comparison |
| 3 Data regimes | groups, splits, history-only, priors | Table 1 |
| 4 Method | lift, scopes, calibration, evaluation | equations, π_s |
| 5 The random-split baseline | random-split sign flip, documented | Table 2 |
| 6 Where the gain comes from | main data-regime result | Table 2, Figure 2 |
| 7 Controlled repair | ablation, tuned Laplace, matched retrievers | Table 3 |
| 8 Expert evaluation | correctness, length, metric divergence | Table 4, Figure 3 |
| 9 Validation | independent metrics, seeds, power/MDE | tables |
| 10 Discussion | implications, limitations | — |
| 11 Conclusion | narrowed claim | — |
| Appendix | examples, recipes, reproduction | — |

## Tables and figures

- **Table 1 — prior work.** Corpus, evaluation size, judge, protocols, methods,
  results (SIKDD 2025, SIKDD 2026, this article).
- **Table 2 — data and overlap.** Submitted random, submitted disjoint, duplicate
  panel, prefix panel; full-reply / prefix / title-subcategory / union overlap.
- **Table 3 — generated effects.** Three regimes × three evidence sources, strict
  cosine effect with intervals; protocol contrast.
- **Table 4 — overlap–evidence decomposition.** Blind harm on the familiar panel by
  structural match and feedback evidence (2×2).
- **Table 5 — controlled repair.** Dev ablation: legacy Laplace, tuned Laplace,
  Laplace + pool scaling, EB absolute, EB + pool scaling, scope and backoff.
- **Table 6 — generated check.** Six configurations × two protocols × familiar and
  strict panels.
- **Table 7 — matched retrievers.** One feedback configuration across dense, BM25
  and hybrid retrieval.
- **Table 8 — expert evaluation.** Per arm: baseline/feedback strict correctness,
  interval, McNemar, discordant pairs; per-rater and combined effects; agreement
  (percent, kappa, AC1 and binary PABAK); lenient correctness; length-matched effect.
- **Table 9 — cost.** Requests, wall-clock and amortized time per regime.
- **Table 10 — seed robustness.** Strict-panel retrieval proxy across five splits.
- **Table 11 — provenance.** Finalist and ablation configuration parameters.
- **Figure 1 — data regime.** Schematic of allowed history, candidates, feedback rows
  and priors.
- **Figure 2 — generated effects.** Forest plot by regime and source.
- **Figure 3 — expert diagnostics.** Correctness intervals, length-matched effect,
  expert-vs-cosine scatter.
- **Figure 4 — lift saturation.** Score distribution and cap frequencies.

## Claims and evidence

| Claim | Status | Evidence | Reviewer |
|---|---|---|---|
| Same reranking flips sign because of the judge | **Reinterpreted**: blind harm is concentrated in no-match, evidence-dense tickets; strict panel also changes evidence density; conditioned gain imprecise | Table 3, Table 4 | R1-M1, R2-5 |
| Legacy Laplace harms blind feedback | **Supported on the familiar average**, concentrated in no-match/high-evidence tickets; disappears on strict but evidence density also falls | generated effects, Table 4 | R1-M7 |
| Finalist removes blind harm | **Not supported**: still harmful on familiar and duplicate; neutral on strict | generated effects, generated ablation | R1-M2, R2-13 |
| EB+pool repairs blind harm | **Partially**: reduces familiar harm to −0.0137 at intersection and −0.0118 at Team, but strict conditioned is +0.0014 or −0.0011 | generated ablation | R1-M2, R2-13 |
| Backoff repairs blind harm | **Not supported**: familiar blind −0.0535 and strict conditioned −0.0101 | generated ablation | R1-M2, R2-13 |
| Retriever strength reduces the gain | **Not supported** once lift configuration is fixed | matched retrievers | R1-m4, R2-10 |
| 922 tickets in identical-reply groups | **Corrected**: 922 share an opening; 238 share a full reply | group audit | R1-M7, M5 |
| Conditioned is an unrealizable oracle | **Reinterpreted**: retrospective and deployable for historical pairs; precomputed votes can serve a new ticket | data-flow section | R1-M5, R2-2 |
| Gate recovers ceiling; EV beats sign | **Removed**: no feasible-gate or pooled EV claim in the revision | — | R1-M9, R2-11/12 |
| Expert confirms harm | **Not supported**; two experts agree poorly (κ=0.105) | human study | R1-M8, R2-1 |
| Expert confirms benefit | **Not supported**; familiar preference rater-dependent and length-consistent | human study | R1-M8, R2-16 |
| Similarity to one reply measures correctness | **Rejected** | expert-vs-cosine divergence | R1-M8, R2-16 |

## Limitations to state

- One corpus, one organisation, one language.
- The strict panel confounds overlap with evidence density and intervention rate;
  the 2×2 decomposition is descriptive, not a causal identification.
- No external saturation replication; we did not identify a public ticket corpus
  with comparable procedure labels and resolutions.
- Two experts completed, but agreement is low (preference kappa 0.105); combined
  estimate is descriptive.
- 105 items, 35 per arm, changed pairs only; underpowered for small effects.
- Procedural correctness, not ticket resolution.
- Automatic metric compares to one recorded reply.
- Simulated LLM feedback, not real user feedback.
- Post-hoc routing labels; label-conditional results.
- Hosted-model drift; frozen regime and hashes.

## Relationship to SIKDD

The revised paper is further from SIKDD than the submitted version: SIKDD had a
conditioned-only judge, 250 leave-one-out queries and no blind protocol,
procedure-disjoint regime, reply baseline, matched retrievers, power analysis or
human evaluation. The revised contributions are the data regime and the measurement
critique. No text, tables or figures are reused; the overlap table and disclosure
sentence are updated. See `SIKDD_OVERLAP_AUDIT.md` and
`PRIOR_WORK_TABLE.md`.

## Artifacts prepared

- `access_revision.tex` - assembled revised manuscript (submitted `access.tex`
  untouched), built from `revised/00_front.tex` through `revised/14_bios.tex`.
- `DRAFT_SECTIONS.md` - LaTeX-ready abstract, introduction, related-work additions,
  data regimes, method, results, repair, expert evaluation, validation, discussion
  and conclusion.
- `TABLES.tex` — Tables 1–6 with numbers from the aggregate CSVs.
- `figures/` and `fig1_regime.tex` — Figures 1–5, generated by
  `experiments/36_revision_figures.py` (no API calls).
- `REWRITE_MAP.md` — every submitted section, table and figure mapped to the
  revised structure, plus the text corrections that must not be lost.
- `RESPONSE_TO_REVIEWERS_DRAFT.md` — all 43 comments in concern/response/action
  form.
- `COVER_LETTER_DRAFT.md`, `PRIOR_WORK_TABLE.md`, `REFERENCES_TO_ADD.md`,
  `PROVENANCE_TABLE.md`, `REVIEW_RESPONSE_MAP.md`, `FIGURE_PLAN.md`.
- `GENERATED_ABLATION_PLAN.md` — the one remaining evidence gap (R1-M2/R2-13) and
  its cost; not run.
- `REPRODUCE.md` — revision commands and the three reproducibility levels.
- `../02_human_study/HUMAN_EVAL_COMBINED_PLAN.md` and
  `SECOND_RATER_CHECKLIST.md` — the fixed plan for E2 and the server steps.

## What remains before submission

1. Two-expert agreement and combined estimate: complete; Table 8 and abstract
   updated.
2. Author decisions: final title, license, generated-ablation budget, and the
   anonymized calibrated-neutral appendix example.
3. Rewrite `access.tex` on this spine using `REWRITE_MAP.md`.
4. Compile the manuscript; verify every table/figure reference and number.
5. Similarity check against SIKDD and final disclosure.
6. Finalize the response letter and cover letter with the two-expert results,
   section numbers and license.
