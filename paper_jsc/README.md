# DG-DREIS for the Journal of Scientific Computing (Springer)

This folder is the version for submission to the **Journal of Scientific Computing** (JSC), Springer. The
IEEE conference version stays in `../paper_final/`, unchanged.

The body text is the same as `paper_final/main.tex`, including the 18 Dec cost measurements: the "Cost and
implementation" paragraph, and the new supplement section with its rule-ledger entry. Only what the journal requires was
changed. `scripts/build_from_ieee.py` regenerates `main.tex` from `paper_final/main.tex`, so later edits to the IEEE text
can be carried over without retyping:

```
python3 paper_jsc/scripts/build_from_ieee.py paper_final/main.tex paper_jsc/main.tex
```

## Files

| file | what it is |
|---|---|
| `main.tex`, `main.pdf` | the manuscript (18 pages) |
| `supplement.tex`, `ESM_1.pdf` | Online Resource 1: decision rules, rule ledger, scaling with dimension, cost of each component, notebooks 28 and 29 |
| `svjour3.cls`, `svglov3.clo`, `spmpsci.bst` | Springer's LaTeX package, from the JSC guidelines page (`468198_LaTeX_DL_468198_240419.zip`) |
| `references.bib`, `main.bbl` | bibliography and its BibTeX output |
| `figures/` | vector PDFs, same as the IEEE version |
| `DG-DREIS_JSC_overleaf.zip` | everything above, for Overleaf |

## Compile

* **Overleaf:** New Project, then Upload Project, and choose `DG-DREIS_JSC_overleaf.zip`. Compiler: pdfLaTeX. Main document:
  `main.tex`. For the supplement, set the main document to `supplement.tex`.
* **Locally:** `tectonic main.tex` and `tectonic supplement.tex`. These were used on 18 Dec 2026: no errors, no overfull
  lines in the manuscript, no undefined references.

## How the journal's guidelines were applied

Source: https://link.springer.com/journal/10915/submission-guidelines (read 18 Dec 2026).

| JSC requirement | in this version |
|---|---|
| Springer LaTeX package, option `smallextended` | `\documentclass[smallextended]{svjour3}` |
| Title page: names, affiliation (institution, department, city, country), corresponding author with active e-mail, ORCID if available | full institute name and department added. **Corresponding author and ORCIDs: still to be filled in (red placeholder)** |
| Abstract of 150–250 words, no undefined abbreviations | the abstract is about 250 words. It was cut by deleting a few clauses; no sentence was reworded. DREIS and CI are spelled out, and "2-D/3-D" are written as "two-/three-dimensional" |
| 4–6 keywords | 5 keywords |
| MSC codes | 65M50 (mesh refinement), 65C05 (Monte Carlo), 68T07 (neural networks), 65M99 |
| Decimal headings, at most three levels | sections and subsections only |
| Numbered citations in square brackets, DOIs | `spmpsci` style, DOIs printed |
| Figure captions start with bold "Fig." | done by svjour3 |
| Supplement called "Online Resource", file `ESM_1.pdf`, with title, journal, authors and corresponding-author details | done. The three mentions of "the supplement" now say "Online Resource 1" |
| "Declarations" section before the references: funding, competing interests, ethics, data and code availability, author contributions | added. **Funding and author contributions: still to be filled in (red placeholders)** |
| Acknowledgements | an optional placeholder; delete it if not needed |

Formatting-only changes: the IEEE proof environment became svjour3's `proof` with a qed mark. Tables shrink to the text
width but are never enlarged, and all tables use one font size. `microtype` is loaded for line breaking.

## Before submitting

1. **Corresponding author.** This is the person the journal writes to and who answers for the paper. Fill in the name
   and e-mail in `main.tex` (the `\institute` block) and in `supplement.tex`. Add ORCIDs if the authors have them.
2. **Funding, author contributions, competing interests.** Replace the red text under Declarations. Check that the
   competing-interests sentence is true for every author.
3. **Use of AI tools.** JSC's policy, quoted from the guidelines page: use of a large language model "should be properly
   documented in the Methods section". AI-assisted copy editing of human-written text does not need to be declared. The
   authors must decide what applies and state it if needed.
4. **DREIS reference.** It is still an SSRN preprint. JSC asks that the reference list contain only published or accepted
   works. Check whether it has been published, and update `yu_dreis` in `references.bib` if so.
5. **Code availability.** JSC strongly encourages a public, permanent repository (e.g. GitHub). The academic homepage
   does not count. The repository is private now, so the statement says "available from the authors". If it is made
   public, put the URL there.
6. **Figures.** JSC prefers EPS for vector art, but it accepts the PDFs in a LaTeX submission. Check figure lettering
   at the final 119 mm width.
7. Submit through Editorial Manager (https://www.editorialmanager.com/jomp/) with `main.pdf`, `ESM_1.pdf` and the
   source files (or the Overleaf zip).
