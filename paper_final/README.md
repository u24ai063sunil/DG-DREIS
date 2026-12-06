# DG-DREIS paper (IEEE conference format, target 7–8 pages including references)

## Compile on Overleaf
1. Overleaf → **New Project → Upload Project** → choose `DG-DREIS_overleaf.zip`.
2. Menu → Settings: **Compiler = pdfLaTeX**, **Main document = main.tex**.
3. Click **Recompile**. Overleaf runs BibTeX automatically.

The zip contains `main.tex`, `references.bib`, `IEEEtran.cls`, `IEEEtran.bst` and `figures/*.pdf` (vector).

## Before submitting
* **Authors:** the author block in `main.tex` is filled in; check names, affiliation and emails once more.
* **Page count (target: 8 pages including references).** Calibration from earlier Overleaf compiles: 25 Oct, 4,697 source
  words (`wc -w main.tex`) and 13 floats → 6.5 pages; 10 Nov, 5,319 words and 14 floats → 7 full pages. So one page ≈
  1,000 source words. After the December additions (notebooks 21–23) the source reached 7,880 words and 17 floats
  (≈ 10 pages). On 4 Dec it was cut to ≈ 6,050 words and 16 floats (≈ 8 pages): Table `tab:sens` became two sentences,
  and every section was tightened without dropping a reported result or failed rule. **Compiled on Overleaf (4 Dec):
  exactly 8 pages, page 8 full, no unresolved references** (`DG-DREIS_paper.pdf`). Any addition now needs an equal cut.
  After notebook 24 the h-adaptive result was added to "Other samplers" and Limitations with an equal cut
  (6,043 → 6,044 words, same floats). Recompiled on Overleaf 4 Dec 17:09: still exactly 8 pages, page 8 full. Then Table `tab:repro` Schrödinger moved from one seed to five (1.81×, 5/5; same length). On 5 Dec notebook 25 put KdV, Allen–Cahn and VCMS-FL on five seeds too (1.14×, 1.00×, 0.95×; one clause added to "Reproducing DREIS", equal cut, 6,044 → 6,045 words, test count 138): recompiled on Overleaf 5 Dec 14:16: still exactly 8 pages. Then the run count in the abstract and Protocol was corrected from 849 to 867 (same length).
  * If it still exceeds 8 pages, drop `fig:inverse` next (the text gives both phases), then shorten the captions.
  * The last page is balanced with `\IEEEtriggeratref{16}` (reference 16 starts the second column; 6 Dec: 49 vs 50 lines). Adjust the number if the references move.
  * If it is under 7, the supplementary material in `../paper/` has more detail.
* **DREIS reference:** the DREIS paper had no public DOI or arXiv record when checked. Update `yu_dreis` in
  `references.bib` if it has been published since.
* **Reproducibility statement:** if the repository is made public, replace "available from the authors" with the URL.

## Where the numbers come from
* `scripts/paper_stats.py` computes every ratio, 95% confidence interval (t-interval on log-ratios across paired
  seeds) and sign test from `results/v2_all` (867 runs). Its output is `scripts/paper_stats.json`.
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
