# DG-DREIS Research Manuscript Project

This directory contains the submission-oriented research manuscript and supplementary material for **DG-DREIS** (Dynamic-Grid Discrete Residual Energy Importance Sampling for Physics-Informed Neural Networks), prepared according to the standards of **IEEE Transactions on Neural Networks and Learning Systems (TNNLS)**.

---

## 1. Directory Structure and Manifest

```
paper/
├── main.tex                    # Main research manuscript (target: 8 pages in IEEE two-column format)
├── supplementary_material.tex  # Supplementary material (derivations, algorithms, per-seed tables)
├── references.bib              # Verified BibTeX bibliography with full DOIs and venues
├── IEEEtran.cls                # Official IEEE Transactions LaTeX document class (v1.8b)
├── IEEEtran.bst                # Official IEEE Transactions BibTeX style file (v1.14)
├── figures/                    # High-resolution figures generated from verified experiments
│   ├── gridsens.png            # Figure 1 / Main: Burgers accuracy vs initial grid resolution (10 seeds)
│   ├── ablation.png            # Figure: Ablation study showing catastrophic failure of unweighted sampling
│   ├── direction.png           # Figure: Direction-adaptive splitting vs quadtree on Burgers
│   ├── energy.png              # Figure: Energy fields across all six paper PDE benchmarks
│   ├── area.png                # Concept: Measure consistency and area weighting vs naive count
│   ├── propagation.png         # Concept: Shared-edge-length weighted contact adjacency
│   ├── splits.png              # Concept: Quadtree vs anisotropic directional split shapes
│   ├── merge.png               # Concept: Sibling-group coarsening under persistent low energy
│   └── loop.png                # Concept: DG-DREIS end-to-end operational execution cycle
├── CLAIM_VERIFICATION.md       # Audit table linking every manuscript claim to underlying data
├── OPEN_ISSUES.md              # Documentation of unverified metadata, reproduction caveats, and rules
└── README.md                   # This instruction and verification document
```

---

## 2. Compilation Instructions

The manuscript is written in standard LaTeX compatible with `pdflatex` and `bibtex`. The required class file (`IEEEtran.cls`) and bibliography style (`IEEEtran.bst`) are included locally in this folder.

### Compiling Locally with TeX Live / MacTeX / MikTeX

To compile the main paper:
```bash
cd paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

To compile the supplementary document:
```bash
cd paper
pdflatex supplementary_material
pdflatex supplementary_material
```

### Compiling on Overleaf
1. Create a new blank project in Overleaf.
2. Upload the contents of the `paper/` folder (including `IEEEtran.cls`, `IEEEtran.bst`, `references.bib`, and the `figures/` directory).
3. Set the root document to `main.tex`.
4. Select `pdfLaTeX` as the compiler.

---

## 3. Scientific and Evidence Governance

All quantitative claims and figures in this manuscript derive strictly from verified records in the project repository:
- **Metrics database:** `report_build/metrics.json` (consolidated from 570 runs across `results/v2_all`, `results/P3`, and `results/P3b`).
- **Algorithm implementation:** `dreis_lab/` (v0.12.0) with 85 automated test cases in `tests/`.
- **Pre-registered protocols:** Multi-seed paired comparisons, median over last $20\%$ of training (`l2re_med`), and fresh-seed confirmations.

No experimental metrics or underlying source code were altered during manuscript preparation.
For line-by-line verification of claims, see `CLAIM_VERIFICATION.md`.
For known limitations, baseline caveats, and reproducibility boundaries, see `OPEN_ISSUES.md`.
