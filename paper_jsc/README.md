# Tree-DREIS for the Journal of Scientific Computing (Springer)

This folder is the version for submission to the **Journal of Scientific Computing** (JSC), Springer. The method was called
DG-DREIS until 24 Dec 2026. The IEEE conference version stays in `../paper_final/`, unchanged, under the old name.

`main.tex` is edited directly. It was first generated from the IEEE text; the script for that was removed on 24 Dec 2026,
because running it would overwrite the revision below.

## Revision of 24 Dec 2026

| comment | what changed |
|---|---|
| corresponding author's e-mail and ORCID | still missing: red placeholders on the title page and in the supplement |
| why the original formulas slightly beat DREIS on the tuned grid | new Section 6.8, "The original formulas on the tuned grid" |
| why not a fine fixed grid | new Section 6.3, "Is a fine fixed grid enough?" |
| weak RAD and h-adaptive comparisons | removed from the results; one paragraph in the limitations says why |
| main Burgers result is exploratory | stated in the abstract, introduction, Section 6.5, limitations and conclusion |
| the name "DG" | renamed to Tree-DREIS (macro `\ours` in `main.tex` and `supplement.tex`) |
| contact-weighted neighbours | no longer listed as a contribution; Section 4.2 says they had no measurable effect |
| data availability | article, supplement and repository README now say the same |
| wording, internal codes, notebook numbers | text simplified; experiments are numbered and described in words (`../docs/EXPERIMENT_INDEX.md`) |

## Files

| file | what it is |
|---|---|
| `main.tex`, `main.pdf` | the manuscript (20 pages) |
| `supplement.tex`, `ESM_1.pdf` | Online Resource 1: decision rules, rule ledger, scaling with dimension, cost of each component, the two registered experiments |
| `scripts/plain_ledger.py` | rewrites the rule ledger of `../paper_final/` in plain words for Online Resource 1 |
| `svjour3.cls`, `svglov3.clo`, `spmpsci.bst` | Springer's LaTeX package, from the JSC guidelines page (`468198_LaTeX_DL_468198_240419.zip`) |
| `references.bib`, `main.bbl` | bibliography and its BibTeX output |
| `figures/` | vector PDFs; same data as the IEEE version, labels of Figs. 2, 3, 5 and 6 reworded |
| `Tree-DREIS_JSC_overleaf.zip` | everything above, for Overleaf |

## Compile

* **Overleaf:** New Project, then Upload Project, and choose `Tree-DREIS_JSC_overleaf.zip`. Compiler: pdfLaTeX. Main document:
  `main.tex`. For the supplement, set the main document to `supplement.tex`.
* **Locally:** `tectonic main.tex` and `tectonic supplement.tex`. These were used on 24 Dec 2026: no errors, no overfull
  lines, no undefined references.

## How the journal's guidelines were applied

Source: https://link.springer.com/journal/10915/submission-guidelines (read 18 Dec 2026).

| JSC requirement | in this version |
|---|---|
| Springer LaTeX package, option `smallextended` | `\documentclass[smallextended]{svjour3}` |
| Title page: names, affiliation (institution, department, city, country), corresponding author with active e-mail, ORCID if available | full institute name and department, one entry per author with e-mail and ORCID; A. Joshi's still to be added |
| Abstract of 150–250 words, no undefined abbreviations | the abstract is just under 250 words; DREIS and the confidence interval are spelled out |
| 4–6 keywords | 5 keywords |
| MSC codes | 65M50 (mesh refinement), 65C05 (Monte Carlo), 68T07 (neural networks), 65M99 |
| Decimal headings, at most three levels | sections and subsections only |
| Numbered citations in square brackets, DOIs | `spmpsci` style, DOIs printed |
| Figure captions start with bold "Fig." | done by svjour3 |
| Supplement called "Online Resource", file `ESM_1.pdf`, with title, journal, authors and corresponding-author details | done. The three mentions of "the supplement" now say "Online Resource 1" |
| "Declarations" section before the references: funding, competing interests, ethics, data and code availability, author contributions | added and filled in |
| Acknowledgements | SVNIT, Head of Department, Director, department faculty |

Checked again on 22 Dec 2026 against every item of the guidelines, and fixed:
* **Abbreviations** are defined at first mention in the text, not only in the abstract: DREIS, CI, SGD and KdV.
* **Figures** are numbered in the order they are first cited (Fig. 1 is the grid-search cost), and the files are named
  `Fig1.pdf`–`Fig6.pdf`.
* **Figure captions** have no full stop at the end.
* **The exponential e** is set upright.
* **DOIs** are printed as full `https://doi.org/...` links.
* **Rules' history.** The sentence on the decision rules no longer calls the git history "private", since the
  repository is public.

Formatting-only changes: the IEEE proof environment became svjour3's `proof` with a qed mark. Tables shrink to the text
width but are never enlarged, and all tables use one font size. `microtype` is loaded for line breaking.

## Status (24 Dec 2026)

Done:
* **Authors and contact.** Abhinav Joshi is the corresponding author. Each author has their own e-mail and ORCID iD on
  the title page, except A. Joshi. A. Shukla (Director) is listed at institute level.
* **Declarations.**
  * Funding: none.
  * Competing interests: none (confirmed).
  * Ethics: not applicable.
  * Author contributions: the four students contributed equally; T. Hazra and A. Shukla supervised the work and
    reviewed the manuscript.
  * No AI-tool statement (the authors' decision).
* **Acknowledgements.** SVNIT, the Head of the Department of AI, the Director and the department's faculty.
* **DREIS reference.** Still an SSRN preprint on 18 Dec 2026 (Crossref shows no journal version), so it is cited by
  its DOI, 10.2139/ssrn.7014098.
* **Code availability.** Points to https://github.com/u24ai063sunil/DG-DREIS, which is public.

## Before submitting

1. **A. Joshi's e-mail and ORCID iD.** These are the last red placeholders. Put them in `main.tex` (the `\institute`
   block) and the e-mail in `supplement.tex` (the corresponding-author line), then recompile both.
2. **Repository public.** Check that the link above opens without logging in.
3. **DREIS reference.** Check again whether it has been published, and update `yu_dreis` in `references.bib` if so.
4. **Figures.** JSC prefers EPS for vector art, but it accepts PDFs in a LaTeX submission. Check that the figure lettering
   is legible at the final width of 119 mm.
5. **Top-level copies.** After any rebuild, copy `main.pdf` to `../Tree-DREIS_paper.pdf` and `ESM_1.pdf` to
   `../Tree-DREIS_supplement.pdf`. These are the copies linked from the repository README.
6. Submit through Editorial Manager (https://www.editorialmanager.com/jomp/) with `main.pdf`, `ESM_1.pdf` and the
   source files (or the Overleaf zip).
