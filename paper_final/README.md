# DG-DREIS paper (IEEE conference format, target 7–8 pages including references)

## Compile on Overleaf
1. Overleaf → **New Project → Upload Project** → choose `DG-DREIS_overleaf.zip`.
2. Menu → Settings: **Compiler = pdfLaTeX**, **Main document = main.tex**.
3. Click **Recompile**. Overleaf runs BibTeX automatically.

The zip contains `main.tex`, `references.bib`, `IEEEtran.cls`, `IEEEtran.bst` and `figures/*.pdf` (vector).

## Before submitting
* **Authors:** replace the placeholder block in `main.tex` (marked `% TODO`) with the real names, affiliations and emails.
* **Page count:** the 25 Oct version compiled to 7 pages on Overleaf. The 19 Nov update (professor's review) adds about 480 words and Fig. `fig:rescue`; expect 7.7–8 pages. The 10 Nov update added Section VI-E (heterogeneity gate, learning-progress and gradient-norm energies; ≈ 490 words and Table `tab:refine`), compiled on Overleaf (10 Nov) to 7 pages.
  The 22 Nov update (notebooks 19–20: Section `sec:sharp`, two table rows, open markers in Fig. `fig:rescue`, Schrödinger on 10 seeds) adds about 330 words; expect about 8 pages.
  The 3 Dec update (notebook 21: paragraph `sec:family` and Table `tab:family`, ≈ 330 words; notebooks 22/22b: "Other samplers" paragraph, ≈ 250 words; 4 Dec, notebook 23: third paragraph of `sec:refine`, ≈ 300 words) may push it past 8 pages.
  It could not be compiled locally, so check the count on Overleaf.
  * The last page is balanced with `\IEEEtriggeratref{14}` (reference 14 starts the second column). Adjust the number if the references move.
  * If it exceeds 8 pages, drop Table `tab:sens` first (its key numbers are already in the text), then `fig:inverse`.
  * If it is under 7, the supplementary material in `../paper/` has more detail.
* **DREIS reference:** the DREIS paper had no public DOI or arXiv record when checked. Update `yu_dreis` in
  `references.bib` if it has been published since.
* **Reproducibility statement:** if the repository is made public, replace "available from the authors" with the URL.

## Where the numbers come from
* `scripts/paper_stats.py` computes every ratio, 95% confidence interval (t-interval on log-ratios across paired
  seeds) and sign test from `results/v2_all` (620 runs). Its output is `scripts/paper_stats.json`.
* `scripts/make_fig_rescue.py` draws Fig. `fig:rescue` (rescue vs grid sensitivity, six PDEs) and prints its numbers.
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
