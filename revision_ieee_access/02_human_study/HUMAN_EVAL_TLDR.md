# Human evaluation — what we did and what we found

*Written to be read without prior knowledge of the paper or the dataset.*

## The short version

A support system suggests a first reply to an IT ticket. Two GFT support experts
independently compared two versions of that suggestion, blind, on the same 105 real
tickets. Both experts found no confirmed difference on tickets whose procedure the
system had **not** seen. On familiar procedures the first expert preferred the
feedback version, but that version simply wrote longer replies; the second expert's
preference was much weaker. The two experts also disagreed substantially with each
other, which is itself an important result: procedural correctness is a noisy
criterion, not a gold standard.

## What was compared

An IT ticket arrives. The system retrieves five similar historical tickets and a
language model writes a first reply from them. Two retrieval versions were compared:

- **Baseline:** rank historical tickets by semantic similarity to the new ticket.
- **Feedback:** additionally boost tickets that received good scores in earlier
  ticket–candidate comparisons.

The feedback scores come in two kinds:

- **Blind:** the score is based on the ticket text only, as a real user could
  provide it.
- **Conditioned:** the score is based on the ticket text *and* the recorded
  resolution of the historical ticket. This is a retrospective upper bound; no
  resolution-aware vote about the new ticket exists.

Two data situations were compared:

- **Familiar procedures:** the historical base contains tickets very close to the
  evaluated one, so the system can reuse a procedure it has already seen.
- **New procedures:** such near-duplicates are removed from the historical base, so
  the system has to generalise.

The three groups below combine these two dimensions.

## What the experts did

Two GFT support engineers each rated all 105 tickets, 35 per group. For each ticket
the application showed two candidate replies, A and B, in random order, without
saying which system produced which. For each reply the expert chose **correct**,
**partially correct**, **incorrect** or **cannot judge**, marked whether it
contained a wrong or unsafe step or missed a required step, and then chose the
better reply, with *equal*, *both incorrect* and *cannot judge* available.

**Strict correctness** means the share of replies rated exactly *correct*. The
lenient version also counts *partially correct*.

## The results

| Group | Alberto | Timothy | Combined |
|---|---:|---:|---:|
| Familiar procedures / blind | +14.7 points (0.0 to +29.4) | +2.9 points (−20.0 to +25.7) | +7.4 points (−7.4 to +23.5) |
| New procedures / blind | −3.0 points (−12.1 to +6.1) | −8.8 points (−23.5 to +5.9) | −7.8 points (−15.6 to 0.0) |
| New procedures / conditioned | 0.0 points (−8.8 to +8.8) | +11.4 points (−5.7 to +28.6) | +4.4 points (−7.4 to +16.2) |

1. **On new procedures neither expert confirms a difference.** All intervals
   include zero. The experts do not confirm that feedback helps or harms there.
2. **The familiar-procedure preference is not robust across experts.** Alberto
   prefers feedback by +14.7 points; Timothy by +2.9 points. Both feedback replies
   are about 173 characters longer, and both length correlations are positive, but
   only Alberto's is significant. The length explanation is suggestive, not
   decisive.
3. **The experts agree poorly.** Overall preference agreement is 31.4 % (Cohen
   κ = 0.105, 95 % CI 0.002–0.207); strict-correct agreement is 63.8 %
   (κ = 0.185, 95 % CI 0.062–0.301). On strict blind, preference agreement is only
   17.1 % (κ = −0.054). Timothy rated far more replies “correct” and used “both
   incorrect” zero times; part of the disagreement is a criterion difference.
4. **The automatic metric and the experts disagree in different ways.** On familiar
   procedures the cosine metric is negative while both experts lean positive; on
   strict arms there is too little variation to estimate a stable relationship.

## What this means

- The paper's claim that blind feedback **harms** replies is **not confirmed** by
  either expert on new procedures.
- The paper cannot claim that feedback **helps** either: the familiar-arm signal is
  length-consistent, rater-dependent and imprecise.
- Similarity to one recorded reply and expert judgement measure different things.
  Neither is ground truth, and the experts do not agree closely enough to treat
  their average as one.
- The low agreement is not a failure to hide; it supports the paper's
  measurement-validity argument.

## Limits

- **Two experts, 105 tickets, 35 per group.** The study can detect only large
  differences; the intervals are the honest statement, not the p-values.
- **Low agreement.** The combined estimate is descriptive, not a truth estimate.
- **Changed pairs only.** The sample contains tickets where feedback changed the
  reply; unchanged pairs would show the same reply twice.
- **Answer-only view.** Timothy noted that team, service and subcategory context
  would have resolved some ambiguities; some items depend on whether the ticket was
  routed correctly. This is a limitation of the blinded answer-block design.
- **Procedural correctness, not resolution.** The experts judge whether the reply
  describes the right procedure, not whether the user's problem was ultimately
  solved.

## Status

Both experts complete. The manuscript reports per-rater and combined estimates,
agreement, lenient correctness and the answer-only limitation. The combined
estimate is labelled descriptive because agreement is low.

## Where to read more

- `HUMAN_EVAL_RESULTS.md` — full tables, agreement, sensitivity, reviewer mapping.
- `results/combined_full/` — aggregate tables for both raters.
- `STUDY_DESIGN.md` — the design, fixed before the first rating.
