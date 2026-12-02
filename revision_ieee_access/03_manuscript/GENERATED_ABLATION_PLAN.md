# Generated ablation — plan and status (R1-M2, R2-13)

**Status: complete on the eval panel (2026-12-02).** The valid API key from `.env`
was used without printing it. The first grid covered four configurations (legacy
Laplace, tuned Laplace, EB absolute, EB with pool scaling), two protocols and two
panels. The extension added EB+pool at Team and Laplace at Backoff, to answer
R1 #2 directly. Tags: `legacy_eval`, `tuned_eval`, `ebpool_eval`,
`ebpool_team_eval` and `lap_backoff_eval`; the EB-absolute finalist is the untagged
run.

Key result: on familiar data, EB+pool at intersection reduces the blind harm to
−0.0137 and at Team to −0.0118, against −0.0444 for the finalist; tuned Laplace
reaches −0.0229. Backoff does not repair the blind harm (−0.0535). On strict data
the finalist keeps the largest conditioned effect (+0.0093 versus +0.0014 at
intersection, −0.0011 at Team, −0.0014 for tuned and −0.0101 for Backoff). No
configuration removes the blind harm and preserves the conditioned gain. The aggregated table is
`generated_ablation_20261202_121022/generated_ablation.csv`; the manuscript uses it
as Table 6.

The reviewers asked for generated-answer confirmation of the factor isolation, not
only the retrieval-level proxy. Table 5 remains the retrieval-level one-factor
ablation; Table 3 remains the finalist on all three regimes. The generated grid
adds a direct check of the six main configurations on the two panels that matter
for the overlap argument.

## Cells

Eval split: 398 familiar tickets, 427 strict tickets.

| Configuration | Lift | Scope | Scaling | Tag |
|---|---|---|---|---|
| Legacy Laplace | Laplace, m=.80, cap=.20 | Team∩Class | absolute | `legacy_eval` |
| Tuned Laplace | Laplace, dev-selected m/cap | Team∩Class | absolute | `tuned_eval` |
| EB absolute (finalist) | EB κ=2 | Team∩Class | absolute | untagged |
| EB + pool | EB κ=2 | Team∩Class | pool λ=1 | `ebpool_eval` |
| EB + pool, Team | EB κ=2 | Team | pool λ=1 | `ebpool_team_eval` |
| Laplace + Backoff | Laplace, m=.80, cap=.20 | Backoff | absolute | `lap_backoff_eval` |

Tuned Laplace parameters from dev: familiar conditioned m=.60, cap=.15; familiar
blind m=1.00, cap=.05; strict conditioned m=1.00, cap=.05; strict blind m=.40,
cap=.10.

The generated grid is exploratory with respect to the configuration comparison:
the finalist was frozen before it, and none of these cells is used for selection.
Report intervals and treat any single significant cell as descriptive.

## Commands

```powershell
$common = @('experiments/23_revision_evaluate.py','--split','eval','--concurrency','6')
# legacy_eval, tuned_eval, ebpool_eval, ebpool_team_eval and lap_backoff_eval
# for both protocols and both panels; the EB-absolute finalist is untagged.
```

Aggregate after the runs:

```powershell
python experiments/38_generated_ablation.py --panels legacy_random disjoint_prefix
python experiments/43_format_generated_table.py
```

## Analysis

`experiments/38_generated_ablation.py` reads the generated folders and writes:

1. paired Δ cosine with ticket-level bootstrap intervals per configuration,
   protocol and panel;
2. the direct conditioned−blind contrast within each configuration;
3. paired differences between each configuration and the finalist, within the
   same panel and protocol;
4. a manifest with details-file hashes and the list of missing runs.

The table body is printed by `experiments/43_format_generated_table.py`. The
paper reports the generated grid as a check of the six main configurations, not as
a replacement for the full one-factor proxy ablation.
