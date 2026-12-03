#!/usr/bin/env python3
"""35_build_human_eval_notebook.py - build notebooks/09_human_evaluation.ipynb.

The notebook is self-contained: it reads the committed aggregate CSVs for the two
raters and the combined estimates, then displays the reviewer-requested agreement
statistics and figures. It does not read ticket text or raw ratings.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "09_human_evaluation.ipynb"

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text))


def code(text: str) -> None:
    CELLS.append(("code", text))


md(
    """# Human evaluation of feedback reranking - two raters

Two GFT support engineers independently rated the same 105 blinded changed pairs
(35 per arm). Both completed the full sample. This notebook reports per-rater and
combined strict-correctness effects, inter-rater agreement, lenient correctness,
length sensitivity and the answer-only limitation.

The combined estimate is the per-item average of the two raters. It is descriptive,
not a consensus truth: overall preference agreement is only 31.4 % (Cohen
$\\kappa=0.105$), and strict-correct agreement is 63.8 % ($\\kappa=0.185$).

Everything below is computed from committed aggregate CSVs in
`revision_ieee_access/02_human_study/results/combined_full/`.
"""
)

code(
    """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path('.').resolve()
if not (ROOT / 'revision_ieee_access').exists() and ROOT.name == 'notebooks':
    ROOT = ROOT.parent

RESULTS = ROOT / 'revision_ieee_access' / '02_human_study' / 'results' / 'combined_full'
FIG = ROOT / 'notebooks' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

alberto = pd.read_csv(RESULTS / 'rater_alberto_summary.csv')
timothy = pd.read_csv(RESULTS / 'rater_timothy_summary.csv')
combined = pd.read_csv(RESULTS / 'combined_effect.csv')
agreement = pd.read_csv(RESULTS / 'agreement_agreement.csv')
overall = pd.read_csv(RESULTS / 'agreement_overall.csv').iloc[0]
consensus = pd.read_csv(RESULTS / 'agreement_consensus.csv')

print('Alberto items:', int(alberto.query("metric == 'strict'").n.sum()))
print('Timothy items:', int(timothy.query("metric == 'strict'").n.sum()))
print('Rows in combined table:', len(combined))
"""
)

md("## Per-rater and combined strict-correctness effects")

code(
    """def strict_table(frame):
    return frame.query("metric == 'strict'")[
        ['panel', 'source', 'n', 'delta', 'ci_lower', 'ci_upper', 'mcnemar_p']
    ].reset_index(drop=True)

display(strict_table(alberto).style.format({'delta': '{:+.3f}', 'ci_lower': '{:+.3f}',
                                           'ci_upper': '{:+.3f}', 'mcnemar_p': '{:.3f}'}))
display(strict_table(timothy).style.format({'delta': '{:+.3f}', 'ci_lower': '{:+.3f}',
                                           'ci_upper': '{:+.3f}', 'mcnemar_p': '{:.3f}'}))
display(combined.round(4))
"""
)

md("## Inter-rater agreement")

code(
    """print('Overall agreement')
display(overall.to_frame().T.round(3))
print('Per arm')
display(agreement.round(3))
print('Consensus items only')
display(consensus.round(3))
"""
)

md("## Figure: per-rater and combined effects")

code(
    """arms = [('legacy_random', 'blind', 'Familiar\\nblind'),
        ('disjoint_prefix', 'blind', 'Strict\\nblind'),
        ('disjoint_prefix', 'conditioned', 'Strict\\ncond.')]
fig, ax = plt.subplots(figsize=(5.2, 3.0))
y = np.arange(len(arms))[::-1]
colors = {'alberto': '#0072B2', 'timothy': '#D55E00'}
markers = {'alberto': 'o', 'timothy': 's'}
offsets = {'alberto': 0.16, 'timothy': -0.16}
for i, (panel, source, label) in enumerate(arms):
    for rater, frame in [('alberto', alberto), ('timothy', timothy)]:
        row = frame.query("metric == 'strict' and panel == @panel and source == @source").iloc[0]
        ax.plot([row.ci_lower, row.ci_upper], [y[i] + offsets[rater]] * 2,
                color=colors[rater], lw=1.0)
        ax.plot(row.delta, y[i] + offsets[rater], markers[rater], color=colors[rater],
                markersize=4.5, label=rater.capitalize() if i == 0 else None)
    row = combined.query("panel == @panel and source == @source").iloc[0]
    ax.plot([row.ci_lower, row.ci_upper], [y[i]] * 2, color='0.25', lw=1.2)
    ax.plot(row.combined_delta, y[i], 'D', color='0.25', markersize=4.2,
            label='Combined' if i == 0 else None)
ax.axvline(0, color='0.35', lw=0.7)
ax.set_yticks(y)
ax.set_yticklabels([label for _, _, label in arms])
ax.set_xlabel('Expert $\\\\Delta$ strict correctness')
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / 'human_eval_correctness.pdf')
fig.savefig(FIG / 'human_eval_correctness.png', dpi=180)
plt.show()
"""
)

md("## Figure: preference agreement (Cohen's kappa)")

code(
    """fig, ax = plt.subplots(figsize=(4.8, 2.8))
y = np.arange(len(arms))[::-1]
kappa = [agreement.query("panel == @p and source == @s").iloc[0].preference_kappa
         for p, s, _ in arms]
lo = [agreement.query("panel == @p and source == @s").iloc[0].preference_kappa_ci_lower
      for p, s, _ in arms]
hi = [agreement.query("panel == @p and source == @s").iloc[0].preference_kappa_ci_upper
      for p, s, _ in arms]
ax.errorbar(kappa, y, xerr=[np.array(kappa) - np.array(lo), np.array(hi) - np.array(kappa)],
            fmt='o', color='#0072B2', ecolor='0.4', capsize=2)
ax.axvline(0, color='0.35', lw=0.7)
ax.set_yticks(y)
ax.set_yticklabels(['Familiar', 'Strict\\nblind', 'Strict\\ncond.'])
ax.set_xlabel("Cohen's $\\\\kappa$ (preference)")
ax.set_title(f"Overall agreement {overall.preference_agreement:.1%}", loc='left')
fig.tight_layout()
fig.savefig(FIG / 'human_eval_agreement.pdf')
fig.savefig(FIG / 'human_eval_agreement.png', dpi=180)
plt.show()
"""
)

md("## Figure: length-matched effect")

code(
    """alberto_len = pd.read_csv(RESULTS / 'rater_alberto_length.csv')
timothy_len = pd.read_csv(RESULTS / 'rater_timothy_length.csv')
fig, ax = plt.subplots(figsize=(4.8, 2.8))
x = np.arange(len(arms))
width = 0.34
for j, (rater, frame) in enumerate([('Alberto', alberto_len), ('Timothy', timothy_len)]):
    vals = [frame.query("panel == @p and source == @s").iloc[0].delta_matched for p, s, _ in arms]
    ax.bar(x + (j - 0.5) * width, vals, width, label=rater)
ax.axhline(0, color='0.35', lw=0.7)
ax.set_xticks(x)
ax.set_xticklabels(['Familiar', 'Strict\\nblind', 'Strict\\ncond.'])
ax.set_ylabel('Length-matched $\\\\Delta$')
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / 'human_eval_length.pdf')
fig.savefig(FIG / 'human_eval_length.png', dpi=180)
plt.show()
"""
)

md(
    """## Interpretation

- Neither expert confirms a difference on new procedures; all strict intervals
  include zero.
- The familiar-arm preference is rater-dependent: Alberto +0.147, Timothy +0.029,
  combined +0.074 [-0.074, +0.235].
- Agreement is low: preference 31.4 %, $\\kappa=0.105$; strict-correct 63.8 %,
  $\\kappa=0.185$. The combined estimate is descriptive, not ground truth.
- Both raters see longer feedback replies on the familiar arm, but the matched
  effect is near zero and the length result is suggestive only.
- The answer-only design omits team, service and subcategory context; some
  ambiguity is caused by the design.

Full write-up: `revision_ieee_access/02_human_study/HUMAN_EVAL_RESULTS.md`.
"""
)


def main() -> int:
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(text) if kind == "markdown" else nbf.v4.new_code_cell(text)
        for kind, text in CELLS
    ]
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    OUT.write_text(nbf.writes(nb), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
