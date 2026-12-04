# Submission package — revised IEEE Access manuscript

This folder contains a flat copy of the revised manuscript, its figures and the
supplementary PDF:

```
access.tex             assembled manuscript (Overleaf main document)
access_revision.tex    same file, revision name
supplementary.tex      supplementary source
supplementary.pdf      supplementary PDF (6 pages)
ieeeaccess.cls         IEEE Access class
figures/
  fig1_regime_generated.png  data-regime schematic (TikZ source: fig1_regime.pdf)
  fig2_generated.pdf   generated-answer effects
  fig3_matched.pdf     matched-retriever comparison (supplementary)
  fig4_saturation.pdf  lift saturation
  fig5_expert.pdf      expert assessment
  domen.JPG, blaz.jpg, klemen.jpg   author photographs
```

The submitted `access.tex` is not included and is not modified.

## Compile

Use the official IEEE Access LaTeX template and fonts. The Overleaf package is
self-contained: it includes the class, the Formata and Times fonts, the journal
logos, the manuscript, the figures and the supplementary source. Compile `access.tex`
with pdfLaTeX; compile `supplementary.tex` separately.

## Before upload

1. The three author photographs are included and wired into the biography
   environments. Check their placement in the compiled PDF.
2. Replace the DOI placeholder `10.1109/ACCESS.2026.XXXXXXX` if the production
   office provides a real DOI.
3. Check the volume/year header (`VOLUME 14, 2026`).
4. The main article is 20 pages; the supplementary PDF is 6 pages.

## Files outside this package

- `../03_manuscript/RESPONSE_TO_REVIEWERS_DRAFT.md` — response letter.
- `../03_manuscript/COVER_LETTER_DRAFT.md` — cover letter.
- `../02_human_study/` — human-evaluation protocol, results and ratings.
- `../../REPRODUCE.md` — revision commands and artifact provenance.
