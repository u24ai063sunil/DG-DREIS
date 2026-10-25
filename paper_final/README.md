# DG-DREIS paper (IEEE conference format, target 7–8 pages including references)

## Compile on Overleaf
1. Overleaf → **New Project → Upload Project** → choose `DG-DREIS_overleaf.zip`.
2. Menu → Settings: **Compiler = pdfLaTeX**, **Main document = main.tex**.
3. Click **Recompile**. Overleaf runs BibTeX automatically.

The zip contains `main.tex`, `references.bib`, `IEEEtran.cls`, `IEEEtran.bst` and `figures/*.pdf` (vector).

## Before submitting
* **Authors:** replace the placeholder block in `main.tex` (marked `% TODO`) with the real names, affiliations and emails.
* **Page count:** estimated at about 7 pages (≈ 3,470 words of text, 5 figures, 6 tables, 1 algorithm, 31 references).
  It could not be compiled locally, so check the count on Overleaf.
  * If it exceeds 8 pages, drop Table `tab:sens` first (its key numbers are already in the text), then `fig:inverse`.
  * If it is under 7, the supplementary material in `../paper/` has more detail.
* **DREIS reference:** the DREIS paper had no public DOI or arXiv record when checked. Update `yu_dreis` in
  `references.bib` if it has been published since.
* **Reproducibility statement:** if the repository is made public, replace "available from the authors" with the URL.

## Where the numbers come from
* `scripts/paper_stats.py` computes every ratio, 95% confidence interval (t-interval on log-ratios across paired
  seeds) and sign test from `results/v2_all` (570 runs). Its output is `scripts/paper_stats.json`.
* `scripts/make_figures.py` regenerates all five figures from the same runs.
* Both are run from the project root with `.venv/bin/python paper_final/scripts/<name>.py` and need the local
  `results/v2_all` archive, which is not in git.
* Every reference was verified against Crossref (DOI) or the proceedings page; see `docs/RELATED_WORK.md`.

## Writing choices
* **Venue format:** IEEE conference (two-column, "8 pages including references" is the usual limit).
* **Claim:** robustness to the grid choice and measure consistency. It does **not** claim to beat DREIS on its own tuned
  grid, matching the evidence.
* **Two propositions:** mass amplification under per-region weights, and exact reduction to DREIS on a uniform grid.
  Both have short proofs, and the second is backed by an automated test.
* **Statistics:** paired ratios with 95% CIs, fresh-seed confirmation, pre-registered rules. Failed rules and wrong
  predictions are reported.
