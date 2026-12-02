# Generated ablation — plan and status (R1-M2, R2-13)

**Status: complete on the eval panel (2026-12-02).** The valid API key from `.env`
was used without printing it. The earlier key returned `401 User not found`; those
partial folders were removed. The grid ran four configurations (legacy Laplace,
tuned Laplace, EB absolute, EB with pool scaling), two protocols (conditioned,
blind) and two panels (familiar `legacy_random`, strict `disjoint_prefix`). The
EB-absolute finalist already existed untagged; the other three configurations carry
the tags `legacy_eval`, `tuned_eval` and `ebpool_eval`.

Key result: on familiar data, EB+pool reduces the blind harm to −0.0137 and tuned
Laplace to −0.0229, against −0.0444 for the finalist, but on strict data the finalist
keeps the largest conditioned effect (+0.0093 versus +0.0014 and −0.0014). No
configuration removes the blind harm and preserves the conditioned gain. The
aggregated table is `generated_ablation_20261202_121022/generated_ablation.csv`;
the manuscript uses it as Table 5.

The reviewers asked for generated-answer confirmation of the factor isolation, not
only the retrieval-level proxy. Table 4 remains the retrieval-level one-factor
ablation; Table 3 remains the finalist on all three regimes. The generated grid
adds a direct check of the four main configurations on the two panels that matter
for the overlap argument.

## Cells

Eval split: 398 familiar tickets, 427 strict tickets.

| Configuration | Lift | Scope | Scaling | Tag |
|---|---|---|---|---|
| Legacy Laplace | Laplace, m=.80, cap=.20 | Team∩Class | absolute | `legacy_eval` |
| Tuned Laplace | Laplace, dev-selected m/cap | Team∩Class | absolute | `tuned_eval` |
| EB absolute (finalist) | EB κ=2 | Team∩Class | absolute | untagged |
| EB + pool | EB κ=2 | Team∩Class | pool λ=1 | `ebpool_eval` |

Tuned Laplace parameters from dev: familiar conditioned m=.60, cap=.15; familiar
blind m=1.00, cap=.05; strict conditioned m=1.00, cap=.05; strict blind m=.40,
cap=.10.

The generated grid is exploratory with respect to the configuration comparison:
the finalist was frozen before it, and none of these cells is used for selection.
Report intervals and treat any single significant cell as descriptive.

## Commands

```powershell
$common = @('experiments/23_revision_evaluate.py','--split','eval','--concurrency','6')
# legacy_eval, tuned_eval, ebpool_eval for both protocols and both panels;
# the EB-absolute finalist is the existing untagged run.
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
paper reports the generated grid as a check of the four main configurations, not
as a replacement for the full one-factor proxy ablation.
