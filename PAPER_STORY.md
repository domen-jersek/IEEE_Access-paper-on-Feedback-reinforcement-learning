# Paper story ? narrative outline (historical)

> SUPERSEDED for the journal submission: see `access.tex` (skeleton v3) for the structure
> and frozen numbers, and `PAPER_OUTLINE_JOURNAL.md` for the plan and decisions.

# Paper story — narrative outline for the IEEE Access manuscript

This file is the *layout of the argument*: what each section does, the turn it delivers, and the
actual data behind every claim. Numbers are frozen from warm-cache artifacts of a single generation
regime (plus the explicitly separate Gemini regime). Target length: 18–20 pages, 12–14 figures,
~6 tables.

---

## Title

**The Same Reranking, the Opposite Sign: When Feedback Helps Retrieval-Augmented IT Support — and
When It Harms**

Professional subtitle options if the hook is too long for the journal's taste:
- *Conditioning, Calibration, and Control of Feedback for Retrieval-Augmented IT Support*
- *A Study of Historical Feedback as a Conditional Retrieval Prior*

## Abstract (draft, ~200 words)

> Historical feedback can promote procedurally correct tickets that text similarity misses. We ask
> when it helps and when it harms, using 1,595 enterprise IT tickets, two LLM-judge protocols —
> **conditioned** (the judge sees the historical resolution; an expert-with-answer upper bound) and
> **blind** (ticket-only; deployable) — and 175,600 judged pairs per protocol. The same fine-scope
> reranking improves generated first replies under conditioned feedback (eval +0.014/+0.015; BGE
> p ≤ .001) and harms them blind (−0.038). The failure is mechanical: 59 %/48 % of judge scores are
> exact zeros, and two negative votes already pin a candidate to the Laplace cap. Empirical-Bayes
> centering plus pool-relative scaling removes the harm (offline −0.054 → +0.008…+0.015; generated
> eval +0.002, n.s.). With calibration in place, a gate is risk control rather than gain: it recovers
> 0.54–0.56 of the oracle ceiling where harm is concentrated and is neutral otherwise; calibration
> and control are substitutes. For per-ticket decisions, expected-value modelling beats sign
> classification and turns action selection positive (+0.0116, 95 % CI [0.0034, 0.0205]). Independent
> metrics, an independent LLM judge, multi-seed, procedure-disjoint, and cross-generator runs
> (Gemini 3.8 Flash; M4 +0.040) confirm the direction; negative results bound the method.

## The spine (three sentences the reader must remember)

1. **Historical feedback is a conditional prior, not an oracle.** Whether it helps is controlled by
   *what the judge knows* (conditioned vs blind), *where it listens* (scope/routing), and *how the
   evidence becomes a score* (calibration).
2. **The same reranking flips sign**: +0.014/+0.015 with resolution-informed judging, −0.038
   ticket-only; the harm is mechanical and fixable for free.
3. **After calibration the deployable gain is null, so the remaining value is control** — a gate is
   insurance against concentrated harm, and expected-value selection beats sign classifiers
   (+0.0116 vs −0.0079).

## Narrative devices (recurring through the paper)

- **The running ticket** (R-377, “Connect to Client SW”): baseline retrieves a network-access reply
  because the words match; the reference is a local software form; conditioned feedback promotes the
  right candidate (Δ = +0.540). Opened in §1, revisited in §6 and Appendix A.
- **The two-vote algebra** (§6): with Laplace, a candidate with zero positive and two negative votes
  reaches exactly the negative cap; 40–50 % of the pool ends up there. One table, no hand-waving.
- **The decomposition law** (§8): a gate's gain is exactly `−(n_closed/N)·mean_delta_closed`. It
  explains both why the gate helps on a raw prior and why it cannot help after calibration.
- **The cross-generator twist** (§9): Gemini answers *change less* than luna's yet gain *more*
  (M4 +0.040 vs +0.015) — magnitude is generator-dependent, direction is not.
- **Negative results as a map** (§7): each rejection comes with its mechanism, not an apology.

---

# Section plan (18–20 pp)

## 1. Introduction (1.5–2 pp) — the promise and the trap

**Job.** Motivate feedback reranking; announce the diagnostic question; preview the turn.

- Repetitive-but-not-identical tickets; similarity ≠ procedural correctness.
- Running example R-377: baseline answer routes to a network form; reference is a software form;
  conditioned feedback fixes it (Δ = +0.540).
- Three questions: **when** does it help, **why** does it fail, **can it be controlled**.
- Answer preview: conditioned +0.014/+0.015 vs blind −0.038 on eval; the harm is calibration; the
  fix is free; control is insurance.
- Contributions (5): protocol-conditioning effect; mechanism + fix; scope/retriever/formula map;
  gate-as-risk-control with the decomposition law and substitution; expected-value decision layer —
  each validated with independent metrics, an independent judge, seeds, disjoint, second generator.
- **Data:** 1,595 tickets; 878/319/398; 175,600 judged pairs per protocol; judge AUC 0.90/0.84.

## 2. Related work (1.5–2 pp) — three conversations

- RAG and dense retrieval/reranking (Lewis; Reimers/MiniLM; FAISS; cross-encoders).
- Learning-to-rank from implicit/feedback signals — the idea is old; the *reliability* of the signal
  and its *calibration* are the open questions.
- LLM-as-judge validity; judge biases and oracle-conditioned judging.
- Selective prediction/abstention and decision-theoretic thresholds.
- **Gap:** prior work rarely separates what the judge knows from how evidence becomes a score, and
  almost never reports where a gate removes harm versus where it removes no-ops. That is this paper.

## 3. Data and protocols (2–2.5 pp) — setting the stage, honestly

- Corpus: 1,595 anonymized enterprise tickets; 37 teams; 17 intent classes; near-duplicates: 264
  tickets in (title, subcategory) groups, 88 identical-reply groups covering 922 tickets.
- Splits: train 878 / dev 319 / eval 398; five seeds; procedure-disjoint 886/319/390.
- **Baseline difficulty:** the baseline top-1 is the *exact* historical reply for only **30.7 %** of
  dev tickets — the missing procedural signal feedback must supply.
- **Two protocols (the paper's core design choice):** conditioned = judge sees query + ground-truth
  historical reply + candidate (expert-with-answer, upper bound); blind = query + candidate only
  (deployable user). **175,600 pairs each**, judge at temperature 0.
- **Judge reliability:** score AUC vs same-reply **0.90 conditioned / 0.84 blind**; exact zeros
  **58.7 % / 48.3 %**; 24/22 distinct score values.
- **Generation regime and provenance:** one model + system prompt + response cache; baseline-answer
  identity matrix verifies that all primary runs share one regime (uncached Sep-14 runs detected and
  regenerated); Gemini is a separate regime by design. Warm = 0 cache misses.
- **Statistical protocol:** grouped CV by ticket, dev-frozen thresholds, ticket-clustered bootstrap,
  paired Wilcoxon, counterfactual decomposition; **MDE ≈ 0.013–0.025** at n = 398.
- **Figures:** F1 pipeline + protocols; F2 judge distributions/reliability. **Tables:** T1 data/splits;
  T2 judge reliability.

## 4. Method (2.5–3 pp) — the machinery, minimally

- Retrieval: MiniLM + FAISS, top-100 → top-5; six-retriever ladder.
- Lift: Laplace, empirical-Bayes Laplace, tanh, Bayesian LCB; cap ±0.20; pool-relative scaling λσ.
- Routing: M1 global, M2 team, M3 class, M4 team∩class, M5 backoff (finest scope with ≥2
  observations); blend and semantic filter as tested variants.
- Control: pre-generation gate over four feature families (baseline quality, intervention shape,
  cosine, scope evidence); expected-value policy; per-ticket action selection.
- Evaluation: generated first replies vs the historical reply (MiniLM cosine primary; BGE, ROUGE-L,
  BERTScore independent); pairwise LLM judge; oracle ceilings.
- **Figure:** lift shapes; gate schematic. No results here.

## 5. When does feedback help — and when does it hurt? (2.5–3 pp) — the trap

**Turn:** the same reranking, the opposite sign.

| Claim | Data |
|---|---|
| Protocol reversal | Dev: M2 **+0.022** (BGE +0.013, p=.005), M4 **+0.031** (BGE +0.018, p<1e-4) conditioned; the same methods blind **−0.034 / −0.051**. Eval: **+0.0138** (p=.012) / **+0.0151** (p=.057; BGE p=.001) vs **−0.038** (p=.017/.010) |
| Broad scopes never help | Dev, conditioned/blind: M1 −0.028/−0.036, M3 −0.027/−0.060 |
| Scope ordering is stable — but the proxy lies about signs | Proxy ranks fine > broad under both protocols (M1 +0.012/+0.008, M2 +0.075/+0.010, M3 +0.029/+0.011, M4 +0.087/+0.015, M5 +0.097/+0.013) yet calls every scope positive; generated answers show broad scopes harm. This divergence is a finding: the proxy sees reply text, not procedural poisoning |
| Retriever dependence | Proxy gains: BM25 +0.097, BGE +0.072, hybrid-BGE +0.060, CE +0.054, dense MiniLM +0.053, hybrid RRF +0.050. Generated blind: dense **+0.007**, hybrid **−0.006** (BGE p=.017), CE **+0.004**; baseline answer quality equal (0.654–0.658) |
| Formula ordering | EB **0.053/0.011** > tanh 0.046/0.007 > Laplace 0.044/0.006 > LCB 0.036/0.005 (conditioned/blind) |

- **Figures:** F3 protocol reversal (dev); F4 reversal on eval; F5 scope proxy-vs-generated;
  F6 retriever ladder + generated. **Table:** T3 dev results.

## 6. Why does it hurt? (2–2.5 pp) — the mechanism

**Turn:** a two-vote algebra and a saturated cap.

- Judge zero-inflation: 58.7 % / 48.3 % exact zeros.
- Laplace: `p=(pos+1)/(pos+neg+2)`, `lift=(p−0.5)·min(1,n/2)·0.8`, cap ±0.20. With 0 positives and
  **2 negatives**, lift = (0.25−0.5)·1·0.8 = **−0.20 = the cap**; further negatives change nothing.
- Saturation: **40–50 %** of pool candidates at the negative cap under Laplace (M1 49.9 %, M5 49.4 %,
  M4 40.2 %) vs at most 7 % under empirical Bayes; lift/score standard-deviation ratio **1.9–2.2×** vs **1.2–2.0× (1.1–1.7× at κ=10)**.
- Simulation: two high-similarity candidates with 0/2 vs 2/8 evidence get the *same* −0.20 penalty
  under Laplace; EB keeps them ordered and below a well-supported candidate.
- Consequence: the bonus stops being a ranking signal and becomes a near-constant penalty larger than
  the retrieval-score spread — reordering the pool almost at random.
- **Figures:** F7 saturation; F8 lift shapes/simulation. Running ticket revisited.

## 7. The repair — and the map of boundaries (2.5–3 pp)

**Turn:** calibration fixes the harm for free; the negatives define the method's edge.

- **Fix:** empirical-Bayes centering (scope base rate) + pool-relative scaling (bonus in score units).
  Offline blind **−0.054 → +0.008…+0.015**. Generated: dev **+0.0096** (p=.42), eval **+0.0021**
  (p=.86), disjoint +0.0051 (p=.16), seeds +0.0049/−0.0009. **MDE = 0.0128** → harm removed, gain
  below the detection threshold. This is a risk fix, not an alpha generator.
- **Negative results with mechanisms (dedicated subsection; cross-referenced in Discussion):**
  - *Semantic filter* worse than base on **all six retrievers and both protocols**; fine-scope
    metadata already encodes procedural relevance; filtering discards textually distant but
    procedurally right candidates.
  - *Blend* weights collapse onto one scope across train bootstraps; lifts are correlated, extra
    scopes add variance without signal.
  - *Hybrid transfer* **−0.006** generated (BGE p=.017): lift calibration does not cross score
    geometries (RRF ranks vs cosine); the alternate-retriever runs also differ in lift configs
    (confound stated next to the figure).
  - *Sign multi-action* **−0.0079**: predicted probabilities are not comparable across
    configurations; argmax picks the most confident, not the best.
- **Figures:** F9 rescue; F10 negative-results panel. **Table:** T4 rescue/finalists.

## 8. Controlling harmful feedback (3 pp) — modelling

**Turn:** a gate is insurance; expected values decide.

- **Gate construction:** one logistic model across all signals/protocols, grouped CV by ticket,
  threshold frozen on dev; dev OOF AUC **0.699 [0.676, 0.721]**; eval AUC 0.56–0.74. Feature-family
  ablation: intervention shape **0.681**, baseline quality 0.553, cosine 0.548, scope evidence 0.548
  → the gate sees *pool reshaping*, not similarity.
- **Where it helps:** uncalibrated blind policy **+0.0010/+0.0023** vs always-on −0.0383, recovery
  **0.54/0.56**; calibrated blind **−0.0032**; conditioned **±0.0005**.
- **The law:** `gain = −(n_closed/N)·mean_delta_closed`. Decomposition: uncalibrated closes 152/235
  tickets with mean **−0.103/−0.069** (53–60 % harmful); calibrated closes 220 tickets that are
  **62 % no-ops** (mean +0.006); conditioned closed sets 55–90 % no-ops.
- **Substitution:** calibration and control fix the same defect; recovery drops from 0.54–0.56 to ≈0.
  Practical rule: calibrate first; gate only when the prior cannot be trusted.
- **Magnitude layer:** expected-delta GBR R² 0.47, rank ρ 0.15; closes
  46–66 tickets with mean **−0.28…−0.35**; blind policies sign→magnitude: intersection +0.0023→
  **+0.0074** (recovery 0.56→0.63), team +0.0010→+0.0024, backoff −0.0011→+0.0035. **Action
  selection +0.0116 [0.0034, 0.0205]** (19 % abstain) vs sign −0.0079, best-fixed +0.0002, oracle
  +0.0571.
- **Live verification:** gated M4 conditioned eval **+0.0164** (cosine p=.028, BGE +0.0130 p=.0002,
  BERTScore +0.0160); gated calibrated blind +0.0014 (p=.74); live values match post-hoc to rounding.
- **Figures:** F11 gate architecture + decomposition; F12 substitution; F13 magnitude + action
  selection. **Table:** T5 gate + decomposition.

## 9. Does it hold? (2 pp) — validation

- **Independent metrics:** all four agree in sign (gated M4: cosine +0.0164, BGE +0.0130, ROUGE
  +0.0179, BERTScore +0.0160); blind negative on all four (cosine −0.038, BGE −0.017).
- **Independent judge** (Claude Sonnet 5, 100 eval tickets, both orders, strict agreement): net win
  M2 **+0.18**, M4 **+0.31**, gated **+0.31**, calibrated blind ≈ 0 (gated −0.05, 58 % identical).
  Position consistency 0.69–0.78; per-ticket sign agreement with cosine 0.35–0.40 conditioned,
  0.14–0.18 blind (reported).
- **Robustness:** M4 seeds **+0.0154/+0.0126** (BGE p=.009/.12), disjoint **+0.0152** (BGE p=.0065);
  M2 seeds +0.0063/−0.0006, disjoint +0.0103 (BGE p=.058); calibrated blind small and mixed.
- **Cross-generator:** Gemini M2 **+0.0290** (BGE +0.0151, p<1e-4), M4 **+0.0403** (BGE +0.0241,
  p<1e-4), calibrated blind +0.0073. Gemini's baseline is *better* (0.694 vs 0.634) and changes
  *less* (context sensitivity 0.13 vs 0.16), yet gains more → direction is generator-independent,
  magnitude is not.
- **What is stable vs variable:** sign flip, scope ordering, saturation mechanism, substitution law,
  sign-vs-magnitude — stable; effect magnitudes — split- and generator-dependent; calibrated blind
  gain — below MDE.
- **Figures:** F14 independent metrics + judge + cross-generator (2 panels). **Tables:** T6 eval +
  independent metrics + judge; T7 robustness.

## 10. Discussion and limitations (1.5 pp)

- **Practical recipe:** (1) know your feedback's information level; (2) calibrate before reranking;
  (3) fine scopes, never global pooling; (4) control only as insurance; (5) validate against a
  stronger retriever.
- **What we do NOT claim:** no deployable improvement (calibrated blind n.s., below MDE); feedback is
  LLM-judge simulated, conditioned is oracle-informed; one organizational corpus; reference-similarity
  quality, not resolution success; per-ticket metric/judge disagreement; same-family judge/generator
  (mitigated, not eliminated, by Gemini); alternate-retriever comparison confounded by lift configs.
- **Negative results as boundaries:** semantic filter, blend, hybrid transfer, sign multi-action.

## 11. Conclusion (0.5 pp)

Restate the three-sentence spine. One forward step: human annotation study and a second corpus.

---

# Figure plan (final selection, 14)

| # | Message (caption first line) | Source | Section |
|---|---|---|---|
| F1 | How feedback is produced: conditioned vs blind judging | `ieee_companion_03_protocols` | 3 |
| F2 | Judge scores are zero-inflated; conditioned judging is far more reliable | `ieee_companion_03_judge_reliability` | 3 |
| F3 | The same reranking helps conditioned judging and harms blind judging (dev) | `ieee_companion_06_protocol_reversal_dev` | 5 |
| F4 | The reversal repeats on the untouched eval split | `ieee_companion_06_protocol_reversal_eval` | 5 |
| F5 | The proxy ranks fine scopes higher; generated answers show broad pooling harms | `ieee_companion_07_scope` | 5 |
| F6 | Feedback gains shrink as retrieval strengthens and do not transfer to hybrid RRF | `ieee_companion_08_retriever` | 5 |
| F7 | Laplace pins 40–50 % of candidates at the negative cap; EB removes it | `ieee_companion_11_saturation` | 6 |
| F8 | Lift shapes and the two-vote cap (derivation + simulation) | `ieee_companion_09_lift_shapes` | 6 |
| F9 | Calibration repairs the blind grid | `ieee_companion_12_rescue` | 7 |
| F10 | Negative results, each with a mechanism | `ieee_companion_13_negative_results` | 7 |
| F11 | What the gate removes: the open/closed decomposition | `ieee_companion_16_gate_decomposition` | 8 |
| F12 | Calibration and control are substitutes | `ieee_companion_17_substitution` | 8 |
| F13 | Expected-value action selection beats sign-only selection | `ieee_companion_18_action_selection` | 8 |
| F14 | Independent metrics, independent judge, cross-generator | `ieee_companion_20/21/23` (2 panels) | 9 |

Tables: T1 data/splits; T2 judge reliability; T3 dev results (all scopes × protocols); T4 rescue and
finalists; T5 gate policy + decomposition; T6 eval + independent metrics + judge; T7 robustness
(seeds, disjoint, cross-generator).

---

# Work order

1. **Story/outline** — this file (approved).
2. **Figures** — select the 14 above, render vector PDFs at column width with message-first captions,
   fix layouts where needed (the notebook already produces all panel ingredients).
3. **Draft** — section by section into a LaTeX scaffold consistent with `access.tex`, using the
   companion notebook (S1–S28) for every number; negative results in §7.
4. **Consistency pass** — trace every manuscript number to its companion cell; update the claim
   ledger; final read for honest framing.

# Mapping to the companion notebook (drafting sources)

| Paper section | Companion sections |
|---|---|
| 3 Data & protocols | S2, S3, S4, S5 |
| 4 Method | S5, S14, S15 |
| 5 When it helps/hurts | S6, S7, S8, S9 |
| 6 Why it hurts | S11 |
| 7 Repair + negatives | S12, S13 |
| 8 Control | S15–S19 |
| 9 Validation | S20–S24 |
| 10 Discussion | S25, S26, S27 |
| Appendix A | Appendix A (five checked tickets) |
