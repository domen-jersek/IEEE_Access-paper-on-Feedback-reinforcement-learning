# Response to reviewers — draft

**Manuscript:** Access-2026-52910
**Submitted title:** The Same Reranking, the Opposite Sign: When Feedback Helps
Retrieval-Augmented Generation for IT Support and When It Harms
**Proposed revised title:** When Blind Feedback Harms: Evidence Density, Procedure
Overlap, and the Data Boundary in RAG for IT Support
**Date:** [date of resubmission]

**Status:** working draft. It follows the IEEE Access three-part template:
(a) reviewer concern, (b) response, (c) action. Section references follow the
planned structure in `PAPER_SPINE.md` and must be updated after the rewrite.
Section, table and figure numbers refer to the revised manuscript. The items
still waiting for a production step are listed at the end.

We thank both reviewers for a detailed and technically engaged reading. The
revision is a restructure rather than a patch. The main change is that the data
regime becomes the experimental variable: the submitted "procedure-disjoint"
split is shown not to be procedure-disjoint, and the headline reversal is
re-evaluated on history-only panels with group-aware splits. The blind harm is decomposed by structural overlap and evidence density; the strict
panel is shown to change both factors, and calibration is reported as a trade-off. We also add the
controlled ablation, the reply-similarity baseline, the matched-retriever
comparison, the statistical sensitivity analysis, and a blinded expert
assessment of procedural correctness.

All values below come from frozen artifacts. The public provenance record is in
`results/revision/frozen/frozen_runs_v1.json`; aggregate tables are in
`revision_ieee_access/01_data_protocol/tables/`; the human analysis is in
`revision_ieee_access/02_human_study/`.

## Summary of the main changes

1. **Data regime.** Structural groups (identical full reply or identical
   title+subcategory; a conservative prefix variant), group-aware splits, and
   history-only retrieval, BM25 statistics, feedback rows and priors. The strict
   prefix panel is the primary control.
2. **Split audit.** The submitted "procedure-disjoint" split shares an identical
   full reply for 12.8 % and a reply opening for 53.3 % of its eval tickets with
   training. The random split shares 14.8 % and 58.3 %.
3. **Controlled repair.** Component-wise configuration ablation on dev: tuned Laplace,
   empirical Bayes, pool-relative scaling, scope, backoff. The published legacy
   cell ranks 23/25 on the strict panel.
4. **Measurement.** A free reply-similarity baseline; a matched feedback
   configuration across dense, BM25 and hybrid retrieval; a blinded assessment by
   two experts, with agreement, lenient correctness, length control and an
   answer-only limitation.
5. **Claims.** Blind harm is concentrated in tickets without a structural match and
   with dense feedback evidence; the strict panel also reduces evidence density and
   the intervention rate, so it is not a clean overlap control. Several calibrated
   configurations attenuate but none eliminates the familiar blind loss; Backoff
   increases it, and stronger attenuation generally reduces the conditioned gain. The
   retriever-strength conclusion is withdrawn, and the gate
   and expected-value analyses are removed from the revision.

---

## Reviewer 1 — major comments

### R1-M1 — Title and abstract overclaim; no calibrated gain

**Concern.** The title promises an opposite sign caused by judge information,
but the sign flip exists only for the legacy Laplace lift at fine scope. After
calibration, blind is +0.002 (p=.86) and conditioned is also null. The accurate
summary is that an uncalibrated popularity lift helps under one judge and hurts
under another, while a calibrated lift does nothing under either.

**Response.** We agree, and the new analysis goes further than the submitted
framing. On the familiar panel, blind harm is not uniform: it is concentrated in
tickets without a structural match and with dense feedback evidence
($-0.2918$ $[-0.3556,-0.2270]$, 53 tickets), while matched tickets are near neutral
($-0.0037$ $[-0.0220,+0.0139]$). The strict panel shows no average loss ($+0.0008$,
p=.86), but it also reduces mean intersection evidence from 20.1 to 3.9 votes and
raises the zero-evidence share from 7.1 % to 54.0 %. The panel contrast therefore
cannot attribute the change to overlap alone. Conditioned feedback is positive in
all panels (+0.0093 to +0.0149), but the common-ticket contrast is $-0.0188$
$[-0.0440,+0.0054]$ and does not establish stability. Duplicate conditioned is
significant and above its MDE; strict conditioned survives mean-based Holm
correction (p=.0285) but not the rank correction, is not confirmed by ROUGE-L, and
lies below its MDE. We therefore claim no large or robust gain across metrics and
regimes, not that no positive result exists. The title,
abstract and conclusion are rewritten around the decomposition and the evidence
confound.

**Action.** New title (“When Blind Feedback Harms”), abstract and RQ1; Section 5
reports the overlap--evidence decomposition; Section 6 reports evidence density,
changed-only effects and paired common-ticket contrasts; Section 10 states the
narrowed claims. The words "opposite sign", "for free" and "stable gain" are
removed where they imply a causal or confirmed benefit.

### R1-M2 — The repair is not a controlled comparison

**Concern.** Table 3 and Section VI-C change scope, prior, scaling and the
Backoff fallback at once. Report EB with pool scaling at Team and
Team∩Class, and Laplace at Backoff, so each factor is isolated.

**Response.** We agree, and we replaced the bundled comparison with a
component-wise configuration ablation on dev under documented development-set tuning budgets. On the
duplicate panel the retrieval-level top-1 proxy is: legacy Laplace +0.0370
[0.0180, 0.0567]; tuned Laplace +0.0423 [0.0248, 0.0614]; Laplace + pool scaling
+0.0273 [0.0146, 0.0420]; EB κ=2 absolute +0.0497 [0.0319, 0.0688]; EB + pool
scaling +0.0238 [0.0126, 0.0368]; EB + pool scaling at Team +0.0132 [0.0009,
0.0271]; EB + pool scaling at Backoff +0.0217 [0.0076, 0.0370]. On the strict
panel the same sequence is −0.0083, −0.0023, −0.0042, −0.0008, −0.0002, −0.0002,
−0.0052. The scope change costs about half of the apparent duplicate-panel gain;
backoff does not recover it; nothing is positive on the strict panel.

To close the gap between proxy and generated evidence, we generated answers for
six configurations (legacy Laplace, tuned Laplace, EB absolute, EB+pool at
Team∩Class, EB+pool at Team, and Laplace at Backoff), both protocols, on the
familiar and strict panels. On the familiar panel the blind effects are −0.0491,
−0.0229, −0.0444, −0.0137, −0.0118 and −0.0535. EB+pool at both scopes and tuned
Laplace reduce the blind harm relative to the finalist; Backoff does not. The
reduction is a trade-off: on the strict panel the conditioned effects are +0.0093
for the finalist, +0.0053 for legacy, +0.0014 for EB+pool at intersection, −0.0011
for EB+pool at Team and −0.0014 for tuned Laplace; Backoff is −0.0101. Every strict
blind effect lies between −0.0083 and +0.0057. The finalist therefore
gives the largest conditioned effect, while the pool-scaled variants give the
smallest familiar blind harm; no configuration achieves both. This is the
configuration-dependent result, and we no longer claim that calibration removes
harm in general.

**Action.** Section 7.1 and Table 5 report the full component-wise ablation; Table 6
reports the generated check of the main configurations. The text no longer
credits "calibration" for the joint change and states the trade-off explicitly.

### R1-M3 — The legacy baseline is a strawman

**Concern.** The legacy lift is added with m=0.80 and cap=0.20; its SD is
1.9–2.2 times the retrieval SD. m and cap were not tuned on dev while the
proposed variant had κ, λ and scaling tuned. Tune m and cap on dev with the same
budget, and support or drop the "common practice" claim.

**Response.** We agree. We ran a 25-cell Laplace sweep on dev with the same
candidate pools, feedback rows and selection metric used for the proposed
variant. The published cell (m=0.80, cap=0.20) ranks 9/25 on the duplicate panel
and 23/25 on the strict panel. Tuning moves the duplicate proxy from +0.0370 to
+0.0423 and the strict proxy from −0.0083 to −0.0023. Pool-relative scaling
alone reduces the lift/SD ratio from 2.30 to 0.50 on duplicate and from 0.95 to
0.21 on strict, which confirms the reviewer's reading: scale is a major cause,
and the prior alone is not. The legacy cell is now described as the inherited
configuration of the submitted study, not as "standard practice"; the sentence
and the missing citation are removed.

**Action.** Section 7.1 and Table 5 report the sweep, the published cell's rank, and the
tuned baseline; Section 4.2 removes "standard"; the abstract no longer implies
that the legacy cell represents common practice.

### R1-M4 — The two-vote algebra is mis-stated

**Concern.** Eq. 1 is antisymmetric: one positive gives +0.067, one negative
−0.067; two of either reach the cap. The observed asymmetry comes from the
zero-inflated judge, not from the prior. Pair the negative-cap sentence with the
symmetric positive statement.

**Response.** We agree; the original sentence confused the formula with the data
distribution. The revised text separates three facts. (i) The lift is
antisymmetric in (pos, neg), and the text states the positive-cap counterpart
explicitly. (ii)
The judge is strongly negative-heavy: conditioned scores are 62.9 % negative,
12.1 % positive and 25.0 % neutral; blind scores are 57.3 %, 7.8 % and 34.9 %.
(iii) At two votes, 13.2 % of conditioned candidates sit at the negative cap and
0.15 % at the positive cap; blind is 9.1 % and 0 %. At five votes the negative
cap is 15.6 % (conditioned) and 7.0 % (blind), while the positive cap is 0 %.
The asymmetry is therefore a property of the evidence distribution interacting
with the ramp, not of the prior alone.

**Action.** Section 4.2 rewrites both equations with the clamp explicit and adds
the antisymmetry in the text; the abstract says that two negative votes reach the cap
*and* that two positive votes do the same, while the data supply far more
negatives.

### R1-M5 — Conditioned is deployable; reply-similarity baseline is missing

**Concern.** The conditioned judge scores a candidate against the recorded reply
of a training ticket; both are historical. Only the query ticket lacks a
resolution at inference. The real contrast is a judge comparing two known
resolutions versus a judge guessing from text. Add an exact/embedding
reply-similarity baseline and clarify what is available at deployment.

**Response.** We agree with the data-flow correction. The conditioned judge uses
only historical resolutions; it is deployable for historical pairs and is not an
unrealizable upper bound. At inference on a new ticket, both protocols use
precomputed votes on historical pairs. The conditioned judge also saw the
historical query's reference and the candidate title; the blind judge saw neither.
The protocol contrast therefore compares two information configurations, not a
clean isolation of reference access alone. No resolution-aware vote about the new
ticket itself exists. We now call it a *retrospective* judge and state this in the
data-flow figure and in the limitations. We also
added exact and BGE reply-similarity baselines on exactly the same allowed pairs,
scopes and lift. On the random panel, reply similarity is at least as large as
conditioned feedback (+0.0143 [0.0047, 0.0242] versus +0.0105 [0.0005, 0.0212]).
On the duplicate panel it is smaller (+0.0081 [0.0016, 0.0152] versus +0.0149
[0.0059, 0.0246]); on strict it is +0.0026 [−0.0039, 0.0097] versus +0.0093
[0.0026, 0.0169], with the reply interval including zero. The simple baseline is
competitive only where procedure overlap remains, which is the paper's point.

**Action.** New data-flow paragraph and Figure 1; Section 3 states what is
available at feedback-construction, retrieval and evaluation time; Section 6 and
Table 3 add the reply-similarity rows. The phrase "unrealizable oracle" is
removed.

### R1-M6 — Statistical support is thin and internally inconsistent

**Concern.** Mean and SD imply t≈2.6 and t≈4.3, but the reported Wilcoxon
p-values are .017 and .010; the mean and median tell different stories. Report
paired bootstrap CIs for mean and median, state which statistic the claims rest
on, correct for multiplicity, and provide verifiable pre-specification.

**Response.** We agree that the original presentation mixed estimands. The
pre-specified statistic is the mean paired difference with a ticket-level
bootstrap interval; the median is reported beside it because the distribution is
zero-inflated (under conditioned feedback, 55.0 % of strict-panel and 22.6 % of
random-panel tickets have an unchanged answer). The median is exactly zero in most cells, so a rank test has
little power even when the mean interval excludes zero; this is a property of
the outcome, not an inconsistency. The two submitted blind eval runs, cited in
the concern, differ per ticket: mean absolute difference 0.0671 cosine units,
median 0.0337, only 11.8 % of per-ticket deltas identical, r=.799. Their means
coincide because both inherit the same saturated prior.

We now report direct protocol contrasts: random +0.0549 [0.0389, 0.0710];
duplicate +0.0363 [0.0217, 0.0517]; strict +0.0085 [0.0016, 0.0158]. Three
families were fixed before adjustment (conditioned and blind across panels;
reply similarity; protocol contrast) and Holm-corrected within family. Because the
reported statistic is the mean, we now supply a two-sided sign-flip randomization
test on the per-ticket mean, Holm-corrected within the same families; the Wilcoxon
test is secondary. Mean-based Holm p-values in the primary family are .0006
(familiar blind), .0156 (duplicate blind), .835 (strict blind), .094 (familiar
conditioned), .0085 (duplicate conditioned) and .029 (strict conditioned). The
strict conditioned effect therefore survives the mean-based correction, while the
rank test does not (p=.1965); ROUGE-L does not confirm it and it is below its
80 % MDE (0.0103). The strict protocol contrast survives both corrections
(p=.0177 mean-based, p=.0322 rank) and is below its MDE (0.0101). We describe both
as small and imprecisely estimated, not as evidence of absence. A paired t-test
agrees with the mean-based test in every cell. A team-cluster bootstrap, which
resamples resolving teams, leaves familiar blind [−0.0816,−0.0023], strict
conditioned [+0.0024,+0.0192] and the strict protocol contrast [+0.0010,+0.0197]
excluding zero, while duplicate blind [−0.0603,+0.0093] and familiar conditioned
[−0.0008,+0.0204] include zero. We therefore treat duplicate blind as suggestive
and do not use it for confirmation. The complete means, medians, standard
deviations, MDEs, raw and adjusted Wilcoxon/mean/t p-values and cluster intervals
for all three families are in Supplementary Table S1. **Selection overlap.** The
finalist was selected on familiar and duplicate dev, but 161/427 strict evaluation
tickets (37.7%) also appear in those dev sets (77 familiar dev, 99 duplicate dev, 15
both); 89 familiar and 93 duplicate evaluation tickets overlap the other dev set.
Excluding cross-dev tickets, familiar conditioned is +0.0131 [+0.0013,+0.0255] and
familiar blind −0.0367 [−0.0542,−0.0199]; duplicate conditioned is +0.0145
[+0.0037,+0.0258] and duplicate blind −0.0203 [−0.0367,−0.0048]. Strict conditioned
becomes +0.0060 [−0.0034,+0.0161], strict blind −0.0002 [−0.0096,+0.0094] and strict
reply similarity +0.0033 [−0.0060,+0.0133]. The familiar and duplicate effects are
robust, but the strict conditioned gain is not selection-independent; we describe it
as descriptive (Supplementary Table S8). Repeating the familiar decomposition
without the 89 duplicate-dev tickets leaves the no-match/high-evidence cell at
−0.2784 [−0.3462,−0.2089] (n=39), so the subgroup survives exclusion (Table S8b).
The excluded strict subset has +0.0148 versus +0.0060 on the retained subset, which
is consistent with a selection contribution but does not establish one.

We also withdraw the claim that the original primary comparisons were
prospectively pre-specified. The original study was not registered. The revision
has a dated protocol (`PROTOCOL.md`) and frozen artifacts, but the eval split had
already been used; the new analyses are revision-stage, not preregistered.

**Action.** Section 9.2 and Table 3 report mean intervals and changed-only effects;
median intervals for all nine cells are in the appendix, with the share of
unchanged tickets, direct contrasts, Wilcoxon and mean-based Holm p-values and MDEs.
Section 3
adds the provenance and pre-specification statement, including what cannot be
verified retrospectively.

### R1-M7 — Train/eval overlap; the disjoint split should be primary

**Concern.** A random split lets eval tickets share a procedure with training.
The procedure-disjoint split is the right control; its conditioned gain and
calibrated blind result should be primary, not a robustness row.

**Response.** We agree, and the revision goes further than moving a row. We
audited what the submitted splits guaranteed. The submitted "procedure-disjoint"
split combined reply prefix, title and subcategory into one hash; simultaneous
equality does not keep related tickets apart. Measured on the canonical corpus,
12.8 % of its 390 eval tickets share an identical full reply, 53.3 % share a
300-character reply opening, 9.7 % share title+subcategory, and 22.6 % are in
the same duplicate-union component as training. The random split shares 14.8 %,
58.3 %, 15.3 % and 29.1 %.

We rebuilt the control with versioned structural groups over connected
components, assigned whole groups to train/dev/eval, and produced a duplicate
panel (1,218 groups; 878/319/398) and a conservative prefix panel (676 groups;
856/312/427). Every retriever, BM25 document frequency, feedback row and prior is
restricted to training; self-pairs are removed. Five seeds were generated. The
prefix panel is the primary control, and the duplicate panel is the intermediate
one.

On the strict panel, blind harm disappears (−0.0444 → +0.0008, p=.835 mean-based),
the protocol contrast shrinks six-fold (+0.0549 → +0.0085; Holm p=.0177 mean-based,
.0322 rank), and the conditioned effect is +0.0093 [0.0026, 0.0169] with a
mean-based Holm p of .0285 but a marginal rank test (p=.066), non-significant
ROUGE-L, and a value below the MDE.

We also tested whether the panel contrast isolates overlap. It does not. Within
the familiar panel, blind harm is concentrated in tickets without a structural
match and with dense feedback evidence (−0.2918 [−0.3556, −0.2270]); matched
tickets are near neutral (−0.0037 [−0.0220, +0.0139]). The strict panel removes
that subset, but it also reduces mean intersection evidence from 20.1 to 3.9 votes,
raises the zero-evidence share from 7.1 % to 54.0 %, and leaves 51.8 % of answers
unchanged against 12.3 % on familiar. The strict panel is therefore the primary
generalization test, but it is not a clean manipulation of overlap; we report the
confound rather than attributing the change to overlap alone. At the same evidence
threshold, the 48 strict tickets with at least 10 intersection votes have a blind
effect of −0.0034 [−0.0373, +0.0283], against −0.2918 for the 53 familiar
no-match/dense tickets. The strict history does not produce the harm even where
evidence is comparatively dense. An OLS model on the familiar blind panel gives an
interaction coefficient of +0.314 (ticket bootstrap 95 % CI [+0.242, +0.386];
group-cluster bootstrap [+0.238, +0.383]), so the pattern is not an artefact of
the marginal cells. A continuous log(1+evidence) specification gives an interaction
of +0.107 (SE 0.013). On the 53 no-match/dense tickets, feedback changes the top-1
candidate on 42; the mean effect is −0.355 among changed tickets and −0.049 among
the 11 unchanged ones.

We also correct the submitted "922 identical-reply tickets" statement. The 922 was
a shared 300-character reply-opening count, not a count of identical full replies:
238 tickets share an identical full reply. The earlier "identical replies" wording
was incorrect.

**Action.** New Section 3 (structural groups, splits, allowed history), Table 2
(overlap audit), Table 3 (generated effects by regime) and Table 4
(overlap--evidence decomposition); Section 6 adds evidence density and
changed-only effects. The strict panel remains the primary generalization test,
but the text no longer treats it as a clean overlap control. The earlier 922 claim
is corrected in the text and in the response to R1-M5.

### R1-M8 — Metric and judges are close to circular; add a human check

**Concern.** The metric is MiniLM cosine to one historical reply; MiniLM is also
the retriever; both judges are reference-conditioned. A small human check, even
100 tickets by two support engineers, would do more for validity than another
automated metric.

**Response.** We agree and added a blinded expert assessment of procedural
correctness. The sample contains 105 changed pairs (35 per arm): familiar-panel
tickets with blind feedback, strict-panel tickets with blind feedback, and
strict-panel tickets with conditioned feedback. A/B order is randomised and balanced
within arm; each expert rated every reply (correct / partially correct /
incorrect / cannot judge), flagged unsafe and missing steps, and chose the better
reply, with equal, both incorrect and cannot judge as explicit options. Two GFT
experts each completed all 105 items.

We also rescored the generated panels with BGE cosine, an encoder that is not used
for retrieval. The direction is unchanged: familiar conditioned +0.0065 [+0.0014,
+0.0119], familiar blind −0.0225 [−0.0302, −0.0148], strict conditioned +0.0041
[+0.0004, +0.0080] and strict blind +0.0006 [−0.0028, +0.0042]. The magnitudes are
about half of the MiniLM values, so the MiniLM metric is not creating the sign.
BERTScore was not recomputed for the revision panels; we state that limitation.

Neither expert confirms the automatic harm. On the strict arms, E1's
differences are −0.030 [−0.121, +0.061] (blind) and 0.000 [−0.088, +0.088]
(conditioned); E2's are −0.088 [−0.235, +0.059] and +0.114 [−0.057,
+0.286]. The combined per-item estimates are −0.078 [−0.156, 0.000] and +0.044
[−0.074, +0.162]. On the familiar arm E1 rates feedback replies as strictly
correct more often by +0.147 [0.000, +0.294] and E2 by +0.029 [−0.200, +0.257].
The feedback replies are 173 characters longer; the length correlations are +0.63
and +0.30, and the length-matched effects are 0.000 and +0.077. A supplementary
table reports baseline and feedback strict-correctness rates, discordant counts,
exact McNemar p-values and lenient effects; the p-values are all non-significant,
as expected with 2–15 discordant pairs per arm and expert. The familiar arm is not
a matched-only sample: 21 of its 35 items are structurally matched, 14 are not, 19
are high-evidence, and seven fall in the no-match/high-evidence cell. Section VIII
reports this composition and treats the arm as a mixture, not as a direct test of
the subgroup finding.

Agreement is low. Overall preference agreement is 31.4 % (Cohen κ=0.105 [0.002,
0.207], AC1 0.162); strict-correct agreement is 63.8 % (κ=0.185 [0.062, 0.301],
binary PABAK 0.276). The strict-blind arm shows no evidence of agreement beyond
chance on preference (17.1 %,
κ=−0.054). E2 rated 89 of 105 A-side replies correct against 62 for E1
and used “both incorrect” zero times, so part of the disagreement is a criterion
difference. The combined estimate is therefore descriptive, not a consensus truth.
On items where both experts chose the same preference, the familiar difference is
+0.286 [0.000, +0.536] (n=14), strict blind −0.100 [−0.300, 0.000] (six
consensus preferences, five with usable correctness pairs), and strict conditioned
+0.038 [-0.192, +0.269] (n=13). With 2–15 discordant pairs per
arm, this is a validity check, not a confirmatory test; we do not claim that either
expert confirms harm or benefit. E2 also noted that team, service and
subcategory context was missing. We state this as a design limitation: giving both
sides the same routing context would not have revealed the experimental condition
and would have improved ecological validity, so the answer-only view is a weakness
of the study rather than a necessary feature of blinding.

**Action.** New Section 8, Table 8, Supplementary Table S2 and Figure 4; the abstract and conclusion
state that neither expert confirms a difference on strict-panel tickets, that the
familiar-panel strict-correctness advantage is rater-dependent and
length-consistent, and that agreement is low. The analysis reports percent agreement, Cohen's κ with bootstrap
interval, AC1, binary PABAK for strict correctness, lenient correctness,
exact McNemar tests and the combined estimate. The design limitation on routing
context is stated explicitly.

### R1-M9 — Gate and expected-value results are overclaimed

**Concern.** Eq. 3 is a bookkeeping identity, not an exact decomposition law.
The gate helps only where always-on is negative, which follows almost directly.
The EV result is on 796 ticket-by-protocol rows, which are not independent, and
pools conditioned and blind configurations. State whether the CI is clustered
and why a deployed system would choose a protocol it cannot run.

**Response.** We agree on all three points and have removed the gate and
expected-value analyses from the revision rather than restating them with weaker
claims. The bookkeeping identity, the learned-gate description and the pooled EV
table are deleted. The learned-policy analysis was exploratory, its selection and
evaluation were not sufficiently separated, and its associated claims are withdrawn
rather than reframed. The revised paper does not evaluate a feasible gate, does not
claim that calibration and control are substitutes, and does not compare a
deployable protocol with one a deployed system cannot run. The remaining control
discussion is limited to the statement that no feasible-gate claim is made.

**Action.** The gate subsection and the EV paragraph are removed; Section 10 states
that no feasible-gate claim is made; the gate and EV numbers are removed from the
abstract, tables and conclusion.

### R1-M10 — Single-corpus generalisation

**Concern.** One corpus, one language, one organisation; general lessons and a
five-step recipe are overreach. A public ticket dataset would allow an external
replication of the saturation diagnostic.

**Response.** We agree. The revision narrows the claims to one enterprise corpus
and treats the practical recipe as hypotheses to test elsewhere. We did not run
an external replication. We did not identify a suitable public ticket corpus with
comparable procedure labels and resolutions within the revision period, and we
prefer to state that than to substitute a different task. External replication would
test transferability of the findings, not the validity of the within-corpus
comparison; the revised article no longer makes universal claims. The saturation diagnostic (share of
candidates at the cap, share of exact zeros, lift/SD ratio) is cheap and is
released as a function so that others can compute it on their own corpora.

**Action.** Section 10 delimits the claim; Section 11 replaces the recipe with
conditional hypotheses; the appendix gives the diagnostic recipe and the code
path.

### R1-M11 — Reproducibility, license, model names, parameters

**Concern.** No license file; tickets are confidential, so headline numbers
cannot be regenerated; state exactly what a third party can rerun; name the
generator in the main text; give λ, κ and π_s per cell; give API identifiers and
dates.

**Response.** We agree and add the missing provenance. The generator and judge
are both `openai/gpt-5.6-luna` at temperature 0; the judge differs only in the
protocol prompt. The generation regime is `51fd9f4b37e900bb`, the generator
system-prompt hash is `524098066b407de3`, and the judge uses protocol-specific
`v1` templates (template hashes in Section III-B). The run dates are September
2026 for the submitted cache and November 2026 for the revision panels. The judge
cache dates are 12–13 September 2026. The finalist uses κ=2 and absolute scaling; λ=1 in the
pool-scaled ablation cells. π_s is the mean judge score of the scope over the
allowed training rows, with a global fallback when a scope has no rows. The per-cell values and the scope counts are in the
provenance table.

A third party can rerun three levels. (i) From the public repository, without
confidential credentials: the anonymized per-ticket score artifacts and
feedback-score databases for the finalist configurations, the de-identified
item-level expert ratings, all aggregate tables and figures, the human-evaluation
analysis, the unit tests, and the data-protocol validation on synthetic data.
(ii) With the confidential corpus on premises: the full pipeline,
retrieval panels and generated panels with an API key. (iii) With new API calls:
generation and judging can be repeated, but hosted models may drift; the regime
and hashes are pinned rather than claiming bit-level reproducibility.

**Action.** Section 3 names the models at the start of the methods; Section 4
and the provenance table give κ, λ, π_s and the per-cell settings; the
reproducibility appendix states the three levels. License: the repository now contains `LICENSE` (MIT for code) and
`LICENSE-DOCS.md` (CC BY 4.0 for documentation and aggregate tables). The
released artifacts contain only anonymized text and de-identified ratings; the
original un-anonymized enterprise corpus is not redistributed.

## Reviewer 1 — minor comments

### R1-m1 — Equations omit π_s, κ, λ and the clamp

**Concern.** Eq. 2 omits how π_s is estimated, how κ was chosen, and the value
of λ; Eq. 1 mixes cap and multiplier.

**Response.** Both equations are rewritten with the clamp explicit. The legacy
lift is p=(pos+α)/(n+α+β), L=clamp((p−0.5)·min(1,n/2)·m, −c, c). The
empirical-Bayes lift is p̄=π_s, a=κp̄, p_post=(pos+a)/(n+κ),
L=clamp((p_post−p̄)·m, −c, c). π_s is the mean judge score of the scope over the
allowed training rows, with a global fallback. κ was swept over {2,5,10,20,50}
and λ over {0.25,0.5,1,2,4} on dev; the finalist is κ=2 with absolute scaling,
and the pool-scaled cells use λ=1. Pool-relative scaling multiplies L by
λ·SD(pool)/c.

**Action.** Section 4.2, Eqs. (1)-(3); Supplementary Table S4 lists the selected values and the
sweep grid.

### R1-m2 — Abstract too long and dense

**Concern.** State the main finding in plain terms first; remove terms defined
only in the body.

**Response.** The abstract is rewritten to ~240 words: problem, data regime,
three findings, limitation. "Pool-relative scaling" and "ceiling recovery" are
removed from the abstract.

**Action.** New abstract.

### R1-m3 — Nearly equal blind means

**Concern.** The two blind eval means agree to four decimals; one sentence on
the mean absolute per-ticket difference would settle it.

**Response.** The two runs differ per ticket: mean absolute difference 0.0671
cosine units, median 0.0337, 11.8 % of per-ticket deltas identical, r=.799.
Their means coincide because both inherit the same saturated prior; the
four-decimal agreement is a coincidence of aggregation, not duplicate runs.

**Action.** Section 5, one sentence and the correlation; the repeated
explanations in Sections V-A, VI-B and IX-D are consolidated.

### R1-m4 — Retriever comparison is confounded

**Concern.** Alternative-retriever runs use different lift configurations, so
retriever strength is confounded with calibration; soften or run one matched
configuration.

**Response.** We ran one matched configuration (EB κ=2, pool-relative scaling
λ=1) across dense MiniLM, BM25 and hybrid RRF. The feedback gain is random
+0.033, +0.064, +0.060 and strict +0.008, +0.009, +0.006. The apparent dependence
on retriever strength in the earlier comparison comes from the lift scale:
absolute lift units are cosine units and are not meaningful on BM25 scores. We no
longer draw the retriever-strength conclusion and report the matched table.

**Action.** Section 7.2 and Table 7; the retriever-strength sentence is removed
from the introduction and conclusion.

### R1-m5 — Citations do not support sentences

**Concern.** [30] GPT-4 is cited for RAG on ticket reuse; [29] Transformers for
passing five candidates; MiniLM source missing; [28] BERT cited for dense
bi-encoders; arXiv-only entries; "standard" Laplace lift uncited.

**Response.** We removed or replaced the unsupported citations. RAG is cited to
Lewis et al. (NeurIPS 2020); the bi-encoder recipe to Reimers and Gurevych
(EMNLP 2019); the Transformers library only for implementation; the top-5
context choice is described as a design decision. Venue versions are used where
they exist. The legacy lift is described as the inherited configuration of the
submitted study, not as standard practice, and no citation is invented for it.

**Action.** Section 2 and the reference list; a citation audit table is in
`REFERENCES_TO_ADD.md`.

### R1-m6 — Missing related work

**Concern.** Add work on LLM relevance judgments and human agreement,
counterfactual/unbiased learning to rank, and Bayesian-average/Wilson ranking
with few ratings.

**Response.** We add a short related-work subsection with these threads: LLM
relevance judgments and their biases (Faggioli et al., ICTIR 2023; Zheng et al.,
NeurIPS 2023; Wang et al., ACL 2024; Panickssery et al., NeurIPS 2024);
unbiased learning to rank (Joachims et al., WSDM 2017); Bayesian averages and
Wilson intervals (Wilson, JASA 1927, plus a production-ranking reference); and
RAG evaluation (RAGAS, ARES, RGB, BEIR). Each citation is used in a sentence it
supports.

**Action.** Section 2; references verified before insertion.

### R1-m7 — Comparison with [31] and [32] is unclear

**Concern.** Give ticket counts and judge details side by side in a table.

**Response.** We add a systematic comparison table: corpus, evaluation queries,
judge and protocol, feedback pairs, lift, scopes, split, retrieval/evidence
boundary, baselines, statistics and main finding for SIKDD 2025, SIKDD 2026,
the submitted manuscript and the revision. The disclosure paragraph is expanded.

**Action.** Section 2.5 and Table 1; cover-letter disclosure.

### R1-m8 — Repetition across sections

**Concern.** Near-identical numbers repeat across Sections V, VII, VIII and
Tables 2, 5, 7 and 8; Section IX restates the abstract and Section X.

**Response.** We consolidated the numbers into the main tables and removed repeated
sentences. Section 9 now reports only validation, not a re-listing of the main
effects; Section 10 interprets rather than repeats.

**Action.** Editorial pass; a number-to-table map is used during the rewrite.

### R1-m9 — Template residue and layout

**Concern.** "VOLUME 11, 2023", DOI placeholder, LaTeX fragments, introduction
breaking across columns.

**Response.** We rebuilt the manuscript from the IEEE Access class, removed the
placeholder DOI and template residue, and checked the abstract and equations for
LaTeX fragments. The introduction is rewritten and the column flow checked in
the compiled PDF.

**Action.** Clean build; visual check of the highlighted PDF.

### R1-m10 — Name the generator and judge in Section III

**Concern.** The generator is only in Table 1; name it and the judge near the
start of Section III.

**Response.** Section 3 now names `openai/gpt-5.6-luna` with temperature,
prompt hash and dates for both roles, and states that the judge differs only in
what it sees.

**Action.** Section 3, first paragraph.

### R1-m11 — One success example is not enough

**Concern.** Add a concrete blind failure and a calibrated-neutral case.

**Response.** The appendix now gives both cases from the revised experiments.
The blind failure is ticket R-1026, an onboarding device-assignment request with no
prefix-group match and 13–14 intersection votes on every baseline top-5 candidate.
The baseline reply matches the short reference pointer (cosine 0.905); blind
feedback promotes a different onboarding ticket and produces a generic
form-completion reply (cosine 0.127, Δ=−0.778). The calibrated-neutral case is
R-1130: one intersection-scope observation (0.0 positive, 1.0 negative), the
calibrated prior leaves the ranking and the generated reply unchanged (Δ=0). Both
are selected by mechanism, not by a search for the largest effect, and both are
paraphrased with no personal data; raw ticket text stays private. They are
illustrative, not evidence.

**Action.** Appendix C; both cases are anonymized and paraphrased.

### R1-m12 — "For free", "exactly", "standard"

**Concern.** Calibration needs a base rate and κ; saturation percentages are
measured, not exact.

**Response.** We removed "for free", "exactly" and "standard" where they imply
no cost or mathematical identity. Calibration is described as requiring π_s and
κ; saturation is described as measured on the allowed rows.

**Action.** Wording pass; the abstract and Section 6 are checked.

---

## Reviewer 2

### R2-1 — Independent human evaluation of procedural correctness

**Concern.** Evaluation is predominantly semantic similarity; add an independent
human evaluation of procedural correctness.

**Response.** Same study as R1-M8: 105 blinded changed pairs, three arms, two
experts complete. Each expert rates every reply and the pair; strict and lenient
correctness, unsafe/missing flags, ties and both-incorrect are reported
separately. Neither expert sees a confirmed difference on strict-panel tickets;
the familiar-panel strict-correctness advantage is rater-dependent and
length-consistent. Agreement is low (preference κ=0.105), so we do not treat the
combined estimate as ground truth and do not claim confirmation of either automatic
effect. The organizational approval covered anonymized hosted-API processing and
the expert assessment; no separate ethics-board approval was obtained, and that
status is reported explicitly. Both experts completed two practice items and the
same written rubric, which is reproduced in Supplementary Section S8.

**Action.** Section 8, Table 8, Figure 4 and Supplementary Tables S2/S8; per-rater
and combined effects, agreement, lenient correctness, flags, rubric and the
answer-only limitation are reported.

### R2-2 — Conditioned judge and evaluation reference depend on each other

**Concern.** The conditioned protocol uses the historical response to generate
feedback, while the same response is the evaluation reference. Clarify the
impact.

**Response.** The dependency is real but narrower than direct circularity. The
conditioned judge scores a historical pair (q′, c′) using q′'s recorded
resolution; it never sees the evaluation ticket's reference. The evaluation
metric compares the generated reply for q to q's own reference. The data
boundary keeps q's reference out of retrieval, feedback construction and
generation. The remaining dependency is that both the judge and the metric
reward similarity to a recorded reply, which is why we add the blind protocol,
the reply-similarity baseline and the expert check. The conditioned judge also
receives the candidate title, so the protocol contrast compares two information
configurations; it is not a clean isolation of reference access. The metric still
measures similarity to one recorded reply, not resolution success; we state this
in the limitations.

**Action.** Section 3 data-flow paragraph and Figure 1; Section 8 and Section 10.

### R2-3 — Simulated feedback is not real user feedback

**Concern.** Justify the representativeness of LLM-simulated feedback for
practical IT support.

**Response.** The feedback is simulated and the paper says so. We use it because
the corpus has no user click or rating stream, and because the protocol contrast
requires controlling what the judge knows. The judge is instructed to score
procedural equivalence, not fluency; it runs at temperature 0 with a pinned
prompt. The LLM judges are controlled experimental instruments for studying what
feedback information and score aggregation do to retrieval; they are not validated
substitutes for real user feedback. The results are therefore about simulated
feedback, not about the prevalence of real user signals. The expert study validates
the outcome side, not the judge's labels; we do not claim judge-human agreement. A
deployment should recalibrate π_s on its own feedback and validate on a small expert
sample.

**Action.** Section 3 and Section 10; the abstract says "simulated feedback" in
the limitations sentence.

### R2-4 — Single organisational corpus

**Concern.** Validate on an independent dataset or delimit applicability.

**Response.** We delimit applicability. The revision makes no cross-organisation
claim; it provides a diagnostic that can be computed elsewhere and states that
the magnitudes are corpus-specific.

**Action.** Section 10 and Section 11.

### R2-5 — +0.0021 is not significant; separate harm reduction from benefit

**Concern.** Clearly distinguish reducing degradation from demonstrating a
positive benefit.

**Response.** We agree and separate the two claims throughout. The frozen finalist
still harms under blind feedback on the familiar panel (−0.0444) and the duplicate
panel (−0.0214); on strict history the effect is +0.0008 [−0.0063,+0.0084], p=.86.
The finalist is therefore not a general harm-removal configuration, and the paper
no longer says that calibration removes harm in general. No cell demonstrates a
large, robust gain across metrics and regimes: duplicate conditioned is +0.0149
and above its MDE; strict conditioned is +0.0093, survives mean-based Holm
correction but not the rank correction, is not confirmed by ROUGE-L, and is below
its MDE. The conclusion says that several calibrated configurations attenuate but
none eliminates the familiar blind loss, that Backoff increases it, and that
stronger attenuation generally reduces the conditioned gain.

**Action.** Abstract, Sections 5, 6 and 11; the phrase "removes the harm for free"
is deleted, and the finalist is distinguished from the repair ablation cells in
Section 7.

### R2-6 — Confidence intervals, direct protocol tests, multiplicity

**Concern.** Report CIs for main comparisons, directly test protocol
differences, justify multiple-comparison handling.

**Response.** We report ticket-clustered paired bootstrap intervals for every
main cell, direct conditioned−blind contrasts (random +0.0549 [0.0389, 0.0710];
duplicate +0.0363 [0.0217, 0.0517]; strict +0.0085 [0.0016, 0.0158]), and Holm
correction within three pre-specified families. Because the mean is the primary
statistic, we also report mean-based sign-flip randomization tests and their Holm
correction; the Wilcoxon tests are secondary. Exploratory comparisons are labelled
as such and are not used for confirmation.

**Action.** Section 9.2 and Table 3; the statistical protocol paragraph.

### R2-7 — MDE is not evidence of absence

**Concern.** Clarify MDE interpretation; do not equate non-significance with no
effect.

**Response.** We state that the MDE is a sensitivity floor for the design, not
an equivalence boundary and not a second significance threshold. The strict
conditioned effect (0.0093) and the strict protocol contrast (0.0085) are below
their 80 % MDEs (0.0103 and 0.0101), so we describe their magnitudes as small and
imprecisely estimated even though both survive the mean-based Holm correction. We
do not claim equivalence; an equivalence claim would need a pre-specified margin
and a corresponding test.

**Action.** Section 9, one paragraph; the word "null" is used only for
"no confirmed effect", not for "no effect".

### R2-8 — Novelty versus reranking, empirical Bayes and intervention selection

**Concern.** Distinguish the contribution from existing reranking, EB
calibration and intervention selection.

**Response.** We do not claim a new reranker or a new empirical-Bayes smoother.
The contribution is diagnostic and measurement-oriented: (i) procedure overlap
as the experimental variable, with an audit showing the submitted disjoint split
was not disjoint; (ii) a controlled decomposition showing that scale and scope,
not only the prior, drive the apparent repair; (iii) a reply-similarity baseline that uses no LLM judge that is competitive only where procedures overlap; (iv) a blinded
expert check showing that similarity to one reply and procedural correctness
diverge, and that expert judgement is itself length-sensitive. The gate is not
evaluated in the revision; intervention selection is not a contribution.

**Action.** Introduction contributions, Section 2, Section 10; the abstract lists
the four contributions.

### R2-9 — Relationship to [31] and [32]

**Concern.** Systematic comparison of contributions and experimental results.

**Response.** Same as R1-m7: a side-by-side table with corpus, queries, judge,
pairs, lift, scopes, split, baselines, statistics and findings, plus an expanded
disclosure paragraph.

**Action.** Section 2.5 and Table 1.

### R2-10 — Keep feedback configurations constant across retrievers

**Concern.** Run additional experiments with the same feedback configuration for
all retrieval methods.

**Response.** Done. With EB κ=2 and pool-relative scaling λ=1, the feedback gain
is random +0.033 (dense), +0.064 (BM25), +0.060 (hybrid); strict +0.008, +0.009,
+0.006. The earlier retriever-strength conclusion is withdrawn as a scaling
artefact.

**Action.** Section 7.2, Table 7 and Supplementary Fig. S1.

### R2-11 — Evaluate the blind scenario separately

**Concern.** The intervention selection combines conditioned and blind results;
present the blind scenario separately.

**Response.** All main tables report blind and conditioned separately; no cell
pools them. The expected-value analysis that pooled protocols is removed from the
revision entirely, not moved to an appendix.

**Action.** Tables 3-6; Section 7.

### R2-12 — Substitutability of calibration and control

**Concern.** Phrase the substitutability conclusion cautiously; it holds only
for the tested configurations.

**Response.** We remove the general substitutability claim and the gate analysis
entirely. The learned-policy analysis was insufficiently controlled for a
confirmatory claim, so we withdraw it rather than reframe it. The revision makes no
gate-performance claim and does not compare calibration with control. The abstract
and conclusion contain no substitutability statement.

**Action.** Section 7 and Section 10; the gate analysis and the sentence are
deleted.

### R2-13 — Detailed ablation of EB, scaling and backoff

**Concern.** Present the individual contributions of empirical Bayes,
pool-relative scaling and backoff.

**Response.** Same component-wise dev ablation as R1-M2. On duplicate: legacy
+0.0370, tuned Laplace +0.0423, Laplace+pool +0.0273, EB absolute +0.0497,
EB+pool +0.0238, EB+pool Team +0.0132, EB+pool Backoff +0.0217. On strict:
-0.0083, -0.0023, -0.0042, -0.0008, -0.0002, -0.0002, -0.0052. The table
separates prior, scale, scope and fallback. We also generated answers for six
configurations on both panels and protocols. On familiar data, EB+pool reduces the
blind harm to −0.0137 at intersection and −0.0118 at Team, and tuned Laplace to
−0.0229, against −0.0444 for the finalist; on strict data the finalist keeps the
largest conditioned effect (+0.0093 versus +0.0014, −0.0011 and −0.0014). Backoff
does not repair the blind harm. Several calibrated configurations attenuate but
none eliminates the familiar blind loss, Backoff increases it, and stronger
attenuation generally reduces
the conditioned gain.

**Action.** Section 7.1, Table 5 and Table 6.

### R2-14 — Complete documentation for reproducibility

**Concern.** Document model versions, prompts, hyperparameters and
configurations; give clear reproduction instructions.

**Response.** Same as R1-M11: named models and dates, prompt hashes, κ, λ, π_s,
scope, top-k, pool size, allowed pairs, frozen run manifest and the three
reproduction levels. The repository adds a `REPRODUCE.md` with commands and
expected outputs.

**Action.** Section 3, Section 4, provenance table, `REPRODUCE.md`, `LICENSE`.

### R2-15 — Computational cost and latency

**Concern.** Analyse the cost and latency of feedback generation to show
feasibility.

**Response.** We add an end-to-end cost table from the frozen runs: 611–749
requests per panel and source, 356–617 seconds per run, 0.48–0.87 seconds per
request on CPU, with two requests per ticket for baseline and feedback. Feedback
database preparation is a separate one-off cost and is reported separately. The
calibrated lift adds no model call at inference; its cost is the offline
feedback construction.

**Action.** Section 9.3 and Table 9.

### R2-16 — Semantic similarity versus procedural correctness

**Concern.** Discuss why higher similarity does not guarantee better support
quality.

**Response.** The expert study provides independent but noisy evidence: on the
familiar arm both experts lean positive (+0.147 and +0.029) while cosine penalises
the replies (-0.088 and -0.090). The feedback replies are about 173 characters
longer; the length correlations are +0.63 and +0.30, and the length-matched
effects are 0.000 and +0.077. The experts agree poorly (preference κ=0.105), so
neither their average nor the cosine metric is a clean criterion. The revision
treats the length result as suggestive, not decisive: 13 matched pairs cannot
separate verbosity from genuinely useful additional detail. It discusses what each
measure captures: cosine measures similarity to one recorded reply; the experts
measure procedure but are sensitive to answer length and differ in leniency;
neither measures resolution success.

**Action.** Section 8, Figure 4, Section 10.

### R2-17 — Simplify and reorganise the abstract

**Concern.** State objective, methodology, main results and limitations;
present insignificant results without overestimating them.

**Response.** New ~240-word abstract with that structure; no "for free", no
"opposite sign" causal claim, no ceiling recovery. It states that blind harm is
concentrated in no-match, evidence-dense tickets; that the strict panel also
reduces evidence density and the intervention rate; that the conditioned gain is
positive but imprecise; and that calibration is a trade-off.

**Action.** New abstract.

### R2-18 — Recent RAG evaluation, judge reliability, calibration literature

**Concern.** Supplement the literature review with recent work on RAG
evaluation, LLM evaluator reliability and feedback calibration.

**Response.** Same references as R1-m6: LLM-as-judge reliability and bias, RAG
evaluation suites, unbiased learning to rank, Bayesian/Wilson ranking. Each is
used in the related-work text, not appended as a list.

**Action.** Section 2; verified reference list.

### R2-19 — Dense figures and small labels

**Concern.** Improve readability and distinguish main from exploratory results.

**Response.** The figure plan keeps four main figures (data regime; generated
effects; expert evaluation; lift saturation) and moves exploratory figures to
the appendix. Vector PDF, fonts ≥8 pt at final width, at most four series per
panel, direct labels, colour-blind-safe palette, captions with regime, source,
sample size and interval method.

**Action.** Figures 1–5; appendix; `FIGURE_PLAN.md`.

### R2-20 — Conclusions must reflect the evidence

**Concern.** Reword the conclusions, especially the absence of a significant
positive benefit of the calibrated method in the blind scenario.

**Response.** The conclusion states: blind harm is concentrated in tickets without
a structural match and with dense evidence; the strict panel also reduces evidence
density and the intervention rate, so it does not isolate overlap; the conditioned
gain is positive but small and metric-dependent; several calibrated configurations
attenuate but none eliminates the familiar blind loss, Backoff increases it, and
stronger attenuation generally reduces the conditioned gain; calibration is a
trade-off; two
experts agree poorly and neither
confirms the automatic effects; and similarity to one recorded reply does not by
itself establish procedural correctness. The practical recipe is a set of hypotheses, not a general
law. No positive calibrated benefit is claimed.

**Action.** Section 11.

---

## Additional verification in the final revision

Beyond the original 43 comments, we added the checks a new reviewer would request
for the central subgroup finding:

1. **Team and intent composition.** The 53 no-match/high-evidence tickets span eight
   resolving teams (largest 17) and five intent classes (offboarding 23, onboarding
   17, VPN 9, software 3, absence 1).
2. **Leave-one-team-out sensitivity.** Excluding the largest team gives
   −0.205 [−0.278,−0.133]; every leave-one-team-out estimate remains below −0.13
   (Supplementary Table S7).
3. **Independent-encoder decomposition.** The harmful cell is −0.139
   [−0.169,−0.109] under BGE cosine, versus −0.292 under MiniLM; the sign and
   subgroup pattern replicate, with a smaller magnitude (Table 4).
4. **Baseline quality and reference length.** The harmful cell has the highest mean
   baseline cosine (0.778) and the shortest mean reference reply (377 characters);
   its final cosine is 0.486 under MiniLM and 0.717 under BGE. A strong baseline has
   less headroom and short references may be more sensitive to wording, so these
   remain possible contributors; a median split places the loss in the high-baseline
   half (−0.094 [−0.119,−0.069]) rather than the low-baseline half (+0.005
   [−0.011,+0.021]). Baseline quality is therefore a marker, not a causal
   explanation (Supplementary Table S6).
5. **Expert check in the harmful cell.** The seven familiar-arm items in the
   no-match/high-evidence cell are mixed: E1 preferred feedback on three, baseline
   on two and rated both incorrect on two; E2 preferred feedback on two, baseline
   on three and rated two equal. The expert data therefore do not confirm
   procedural harm; they reinforce that the automatic result is a
   reference-similarity loss, which is how the paper defines harm.
6. **Conditioned interaction.** The conditioned interaction is −0.022
   [−0.074,+0.026] under MiniLM and −0.014 [−0.038,+0.009] under BGE, so there is no
   comparable conditioned interaction.
7. **Overlap literature.** Section II-F now positions the contribution against
   Lewis et al. on QA test–train overlap and Fröbe et al. on train–test leakage in
   zero-shot retrieval.
8. **Standalone method.** Section IV now states the final ranking equation, the
   ticket fields, what each judge sees, scope semantics, score thresholds and the
   inherited 200-candidate lists.
9. **Supplementary statistics.** The separate supplementary PDF contains Tables
   S1-S8b, the expert rubric and the matched-retriever figure; it is attached to the
   submission.
10. **Judge-protocol interpretation.** The conditioned judge receives two additional
    inputs, the candidate title and the historical reference; the paper now
    describes the contrast as two information configurations, not an isolation of
    reference access alone. This does not affect the central blind-regime analysis.

---

## Final pre-submission corrections

The final pass adds eight local clarifications; no experiment, configuration or
analysis changed.

1. **Feedback candidate universe.** Section III-E now states that the original
   175,600 pairs used the top-200 FAISS list from the full 1,595-ticket index, not a
   list rebuilt from `H`. Every panel filters rows to `q′ ∈ H` and `c′ ∈ H` before
   counts, priors and lifts, so no outside-`H` text enters an admissible score; the
   inherited list can still crowd out in-`H` candidates, which is stated as a
   limitation.
2. **Absolute answer quality.** Supplementary Table S1c reports mean baseline and
   post-reranking MiniLM cosine for all nine primary cells. Baseline quality is
   highest on familiar (0.637) and lowest on strict (0.590), so the panels differ in
   available headroom.
3. **Exploratory subgroup.** Section VI now states that the 53-ticket finding is an
   exploratory within-corpus result; 40 of the 53 tickets concern onboarding or
   offboarding, and the sensitivity analyses reuse the same corpus and answers, so
   they establish robustness rather than independent validation of a general
   mechanism.
4. **Figure 1.** The heading is now "Evaluation regimes"; the caption states that
   familiar is a random split while duplicate and prefix are group-aware, and that
   the evaluation reference is excluded from direct inference while its
   reply-derived intent class is used, with the recorded team, as a routing label.
5. **Abstract and wording.** The abstract now says "Using 1,595 enterprise tickets
   and recorded routing labels" and "no detected average loss". The matched-retriever
   contribution says that the comparison does not establish a general monotone
   retriever-strength gradient.
6. **Selection-overlap precision.** Section X-B now says that familiar and duplicate
   effects retain their directions and ticket-level intervals exclude zero after
   exclusion, while duplicate blind remains suggestive under the team-cluster
   bootstrap.
7. **Method descriptions.** Section III-C no longer claims that the prefix split
   cannot reach the target sizes without splitting its 299-ticket component; it
   states that the group-aware assignment produced 856/312/427 without splitting the
   component. Section VII-A and the Table 6 caption describe a separate
   six-configuration generated-answer grid, not a repeat of the development-ablation
   cells.
8. **Artifact release.** Section III-H states that the organizational approval covers
   public redistribution of the anonymized artifacts, and lists exactly which
   artifacts are released.

## Evidence index

| Artifact | Path |
|---|---|
| Split overlap audit | `revision_ieee_access/01_data_protocol/tables/r1m7_split_overlap.csv` |
| Generated effects | `.../tables/generated_deltas.csv` |
| Protocol contrasts | `.../tables/generated_protocol_contrast.csv` |
| Overlap--evidence decomposition | `.../tables/overlap_evidence.csv` and `.../tables/overlap_evidence_interaction.csv` |
| Evidence density and changed-only | `.../tables/evidence_density.csv` |
| Paired common-ticket contrasts | `.../tables/paired_panel_contrasts.csv` |
| Holm and MDE | `.../tables/power_multiplicity.csv` |
| Dev ablation | `.../tables/dev_ablation.csv` |
| Generated ablation | `.../tables/generated_ablation.csv` and `.../tables/generated_ablation_contrast.csv` |
| BGE secondary metric | `.../tables/secondary_metrics.csv` |
| Matched retrievers | `.../tables/matched_retrievers.csv` |
| Cost | `.../tables/generation_cost.csv` |
| Lift diagnostics | `.../LIFT_DIAGNOSTICS.md` and `.../tables/score_distribution.csv`, `vote_saturation.csv` |
| Human evaluation | `revision_ieee_access/02_human_study/HUMAN_EVAL_RESULTS.md` |
| Human agreement | `.../tables/human_eval_agreement_overall.csv` and `.../tables/human_eval_agreement_by_arm.csv` |
| Human combined effects | `.../tables/human_eval_combined.csv` |
| Complete inference | `.../tables/supplementary_statistics.csv` |
| Subgroup decomposition | `.../tables/subgroup_2x2.csv` |
| Leave-one-team-out | `.../tables/subgroup_leave_one_team_out.csv` |
| Supplementary PDF | `revision_ieee_access/04_submission/supplementary.pdf` |
| Frozen runs | `results/revision/frozen/frozen_runs_v1.json` |

## Open items before this letter is final

1. **Second expert E2.** Complete: two experts, 105 items each. Agreement is low
   (preference κ=0.105); per-rater and combined estimates are in Section VIII and
   Table 8.
2. **Generated ablation.** Complete. The generated grid covers legacy, tuned
   Laplace, EB absolute, EB+pool at Team∩Class and Team, and Laplace at Backoff,
   both protocols, on the familiar and strict panels; it is Table 6 and is discussed
   in Section VII.
3. **Final title approval.** The working title is the one in the manuscript.
4. **Compile with the IEEE Access class.** The manuscript compiles locally with the
   official IEEE Access class and fonts (20 pages, plus a 6-page supplementary PDF);
the Overleaf package is the
   submission build.
5. **DOI and volume.** The manuscript sets volume 14 and year 2026; the DOI remains
   a placeholder assigned by IEEE Access production.
6. **Author photos and biographies.** Complete; the photos and biographies are in
   the final PDF.
