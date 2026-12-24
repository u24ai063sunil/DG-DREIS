# Tree-DREIS: journal version

This folder is the version for submission to **Computational and Applied Mathematics** (Springer). The method was called
DG-DREIS until 24 Dec 2026. The IEEE conference version stays in `../paper_final/`, unchanged, under the old name.

`main.tex` is edited directly.

## Files

| file | what it is |
|---|---|
| `main.tex`, `main.pdf` | the manuscript (21 pages) |
| `supplement.tex`, `ESM_1.pdf` | Online Resource 1: decision rules, full list of rules, scaling with dimension, cost of each component, the two registered experiments |
| `scripts/plain_ledger.py` | rewrites the rule ledger of `../paper_final/` in plain words for Online Resource 1 |
| `svjour3.cls`, `svglov3.clo`, `spmpsci.bst` | Springer's LaTeX package |
| `references.bib`, `main.bbl` | bibliography and its BibTeX output |
| `figures/` | vector PDFs |
| `Tree-DREIS_overleaf.zip` | all source files, for Overleaf and for the submission system |

## Compile

* **Overleaf:** New Project, then Upload Project, and choose `Tree-DREIS_overleaf.zip`. Compiler: pdfLaTeX. Main document:
  `main.tex`. For the supplement, set the main document to `supplement.tex`.
* **Locally:** `tectonic main.tex` and `tectonic supplement.tex` (then rename `supplement.pdf` to `ESM_1.pdf`).

After a rebuild, copy `main.pdf` to `../Tree-DREIS_paper.pdf` and `ESM_1.pdf` to `../Tree-DREIS_supplement.pdf`, and
rebuild the zip.

## Before submitting

1. Check the journal's guidelines: https://link.springer.com/journal/40314/submission-guidelines
2. Check whether the DREIS preprint (SSRN, 10.2139/ssrn.7014098) has been published, and update `yu_dreis` in
   `references.bib` if so.
3. Upload `main.pdf`, `ESM_1.pdf` and all source files.
