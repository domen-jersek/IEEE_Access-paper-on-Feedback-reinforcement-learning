# Human evaluation — two raters, full sample

**Status: two evaluators, 105 items each, descriptive analysis.** Both raters
completed all 105 items. The study is a validity check, not a confirmatory trial:
the arms contain only 2-15 discordant pairs per rater, and the two raters agree
poorly. This document reports the complete sample; it does not claim that the
experts confirm either the harm or the benefit of the automatic results.

- Package: `data/processed/revision/study/v1`, `package_id` matches both ratings.
- Items: 105, 35 per arm, answer block only, A/B blinded and balanced within arm.
- Ratings: `evaluation_alberto/ratings.csv`, `evaluation_timothy/ratings.csv`
  (private; raw ratings are not committed).
- Analysis: `experiments/33_human_eval.py` with both files;
  aggregates in `results/combined_full/`.
- Strict correctness = `correct` only; lenient = `correct` or `partially correct`.
  Ties, both-incorrect and cannot-judge are reported separately.

## 1. Paired correctness by rater

| Arm | Rater | n | Baseline | Feedback | Δ [95 % CI] | McNemar p |
|---|---|---:|---:|---:|---|---:|
| random / blind | Alberto | 34 | 0.647 | 0.794 | **+0.147** [0.000, +0.294] | .125 |
| random / blind | Timothy | 35 | 0.771 | 0.800 | +0.029 [−0.200, +0.257] | 1.00 |
| random / blind | Combined | 34 | — | — | +0.074 [−0.074, +0.235] | — |
| strict / blind | Alberto | 33 | 0.545 | 0.515 | −0.030 [−0.121, +0.061] | 1.00 |
| strict / blind | Timothy | 34 | 0.882 | 0.794 | −0.088 [−0.235, +0.059] | .453 |
| strict / blind | Combined | 32 | — | — | −0.078 [−0.156, 0.000] | — |
| strict / conditioned | Alberto | 34 | 0.559 | 0.559 | 0.000 [−0.088, +0.088] | 1.00 |
| strict / conditioned | Timothy | 35 | 0.771 | 0.886 | +0.114 [−0.057, +0.286] | .344 |
| strict / conditioned | Combined | 34 | — | — | +0.044 [−0.074, +0.162] | — |

Combined is the per-item average of the two raters; it is a descriptive summary,
not a truth estimate, because agreement is low (Section 3).

Lenient correctness:

| Arm | Alberto | Timothy |
|---|---|---|
| random / blind | +0.118 [0.000, +0.265] | −0.029 [−0.200, +0.143] |
| strict / blind | −0.030 [−0.091, 0.000] | −0.059 [−0.147, 0.000] |
| strict / conditioned | +0.029 [−0.059, +0.147] | +0.057 [−0.057, +0.171] |

Every lenient interval includes zero for both raters. The strict results are
therefore not an artefact of the strict-only definition.

## 2. Preferences

| Arm | Rater | Feedback better | Baseline better | Equal | Both incorrect | Cannot judge |
|---|---|---:|---:|---:|---:|---:|
| random / blind | Alberto | 8 | 5 | 16 | 6 | 0 |
| random / blind | Timothy | 18 | 8 | 9 | 0 | 0 |
| strict / blind | Alberto | 2 | 4 | 15 | 13 | 1 |
| strict / blind | Timothy | 9 | 12 | 13 | 0 | 1 |
| strict / conditioned | Alberto | 7 | 3 | 11 | 13 | 1 |
| strict / conditioned | Timothy | 10 | 9 | 16 | 0 | 0 |

Timothy used “both incorrect” zero times and rated far more replies “correct”
(89/105 on the A side vs 62/105 for Alberto). The disagreement is therefore partly
a criterion difference, not only a different reading of individual tickets.

## 3. Inter-rater agreement

Overall, over all 105 common items:

| Statistic | Value |
|---|---:|
| Preference agreement | 31.4 % |
| Cohen κ [95 % CI] | 0.105 [0.002, 0.207] |
| Gwet AC1 | 0.162 |
| Strict-correct agreement (both sides pooled) | 63.8 % |
| Strict-correct κ [95 % CI] | 0.185 [0.062, 0.301] |
| Strict-correct PABAK | 0.276 |
| Pooled 5-category correctness agreement | 55.2 % |
| Pooled 5-category weighted κ | 0.114 |
| Pooled 5-category AC1 | 0.471 |

Per arm:

| Arm | Preference agreement | κ [95 % CI] | AC1 | Strict-correct κ |
|---|---:|---|---:|---:|
| random / blind | 40.0 % | 0.181 [0.014, 0.365] | 0.220 | 0.194 |
| strict / blind | 17.1 % | −0.054 [−0.174, 0.080] | −0.013 | −0.056 |
| strict / conditioned | 37.1 % | 0.191 [0.030, 0.375] | 0.232 | 0.036 |

Agreement is poor to slight. The strict-blind arm is at chance on preference.
This is a result about the task and rubric, not a reason to discard the study:
it shows that expert procedural correctness is itself a noisy criterion.

On items where both experts chose the same preference (14 familiar, 6 strict blind,
13 strict conditioned), the familiar strict difference is +0.286 [0.000, +0.536],
strict blind −0.100 [−0.300, 0.000] and strict conditioned +0.038
[−0.192, +0.269]. One of the six strict-blind consensus items has no usable
correctness pair, so the strict-blind estimate is the mean of five items. The
familiar signal is larger on consensus items but still imprecise; the strict arms
remain null.

## 4. Answer length

| Arm | Alberto Spearman | Timothy Spearman | Alberto matched Δ | Timothy matched Δ |
|---|---:|---:|---:|---:|
| random / blind | +0.63 (p=.0001) | +0.30 (p=.080) | 0.000 (n=12) | +0.077 (n=13) |
| strict / blind | +0.10 (p=.57) | −0.22 (p=.21) | +0.044 (n=25) | −0.083 (n=25) |
| strict / conditioned | −0.02 (p=.89) | +0.02 (p=.92) | 0.000 (n=22) | +0.227 (n=22) |

Both raters see longer feedback replies on the familiar arm (173 and 173
characters); both length correlations are positive, but only Alberto's is
significant. The length explanation is therefore suggestive, not decisive.

## 5. Expert and automatic metric

| Arm | Rater | Automatic Δ | Expert Δ | Sign agreement |
|---|---|---:|---:|---:|
| random / blind | Alberto | −0.088 | +0.147 | 0.14 |
| random / blind | Timothy | -0.090 | +0.029 | 0.33 |
| strict / blind | Alberto | -0.026 | -0.030 | 0.33 |
| strict / blind | Timothy | -0.026 | -0.088 | 0.29 |
| strict / conditioned | Alberto | +0.022 | 0.000 | 0.50 |
| strict / conditioned | Timothy | +0.022 | +0.114 | 0.50 |

On the familiar arm both experts lean positive while cosine is negative; the
divergence is not specific to one rater. On strict arms there is too little
variation to estimate a stable relationship.

## 6. What this means for the paper

1. **The expert check does not confirm the automatic harm or benefit.** Both
   raters' strict intervals include zero; the combined strict-blind interval
   reaches zero at the upper bound.
2. **Agreement is low.** Preference κ is 0.10 overall and −0.05 on strict blind.
   The paper must report this, not claim “two experts confirm.”
3. **The familiar-arm preference is length-consistent but rater-dependent.**
   Alberto +0.147, Timothy +0.029; both replies are longer, but the preference
   is much weaker for Timothy.
4. **The expert study is a validity check, not a gold standard.** Low agreement
   supports the paper's measurement-validity argument: procedural correctness is
   difficult to operationalize even for experts. Implied population effects
   (changed share × combined conditional effect) are +0.065 familiar, −0.038
   strict blind and +0.020 strict conditioned; all are near zero and inherit the
   uncertainty of the combined estimates.
5. **The answer-only design is a limitation.** Timothy noted that team, service
   and subcategory context would have resolved some ambiguities; some items
   depend on whether the ticket was routed correctly. This is a limitation of the
   blinded answer-block design and should be stated.

## 7. Reviewer mapping

| Comment | What this analysis provides | Caveat |
|---|---|---|
| R1-M8, R2-1 | 105 ratings from each of two experts, per reply, with flags and preferences | low agreement; task is noisy |
| R2-16 | direct comparison of expert delta with cosine delta for both raters | strict arms too few non-zero deltas |
| R1-M6, R2-6, R2-7 | paired bootstrap intervals, exact McNemar, MDE, separate ties/both-bad | underpowered; reported as such |
| R2-11 | blind arms reported separately, never pooled with conditioned | — |
| R1-M1, R2-5, R2-20 | no claim of confirmed gain; the familiar-arm signal is length-consistent and rater-dependent | — |
| R1-M11 | concrete failure/neutral cases exist in the comments and ratings | examples must be anonymised |

## 8. Reproduction

```powershell
python experiments/33_human_eval.py --package data/processed/revision/study/v1 `
  --ratings revision_ieee_access/02_human_study/evaluation_alberto/ratings.csv `
  --ratings revision_ieee_access/02_human_study/evaluation_timothy/ratings.csv `
  --label both_full
python -m pytest tests/test_human_eval.py -q
```

The script verifies the frozen details hashes and the package identity before
analysis. It writes only aggregates; ticket text stays in the private package.
