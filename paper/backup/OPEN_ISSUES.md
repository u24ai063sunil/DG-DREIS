# Open Issues, Bibliographic Gaps, and Verification Notes

**Document Version:** 1.0.0  
**Target Submission:** IEEE Transactions on Neural Networks and Learning Systems (TNNLS)  
**Date:** October 2026  

---

## 1. Bibliographic and Literature Verification Status

### 1.1 Base DREIS Manuscript
- **Citation:** J. Yu, M. Z. Hou, Z. He, J. Zhou, W. Feng, and J. Lv, "DREIS-PINN: Dynamic Regional Energy-Based Importance Sampling for Physics-Informed Neural Networks," preprint submitted to Elsevier.
- **Verification Status:** Unverified public publication record. As of October 2026, exhaustive searches across Crossref, arXiv, and publisher databases yielded no public DOI or journal citation.
- **Handling in Manuscript:** Cites the work explicitly as an unpublished preprint submitted to Elsevier. All algorithmic equations, parameters, and baseline tables are directly attributed to the source manuscript `latest-rp-2.pdf`.

### 1.2 Closest Prior Art: Trynda et al. (2025)
- **Citation:** K. Trynda, M. Maczuga, J. Oliver-Serra, F. J. García-Castillo, R. Schaefer, and M. Woźniak, "Residual-driven mesh refinement for physics-informed neural networks," *Journal of Computational Science*, vol. 91, p. 102684, 2025, doi: 10.1016/j.jocs.2025.102684.
- **Verification Status:** Full text obtained and verified on 2026-10-19.
- **Handling in Manuscript:** The paper acknowledges that residual-driven mesh refinement for PINN collocation is established by Trynda et al. The manuscript explicitly distinguishes DG-DREIS from Trynda et al. on five specific axes:
  1. Regional energy probing and EMA smoothing vs full-mesh residual evaluation.
  2. Graph-based neighbour propagation across non-conforming cells.
  3. Tempered importance-weighted loss formulation vs roulette element selection.
  4. Sibling-cell merging (coarsening) capabilities.
  5. Space-time $(x,t)$ adaptive splitting vs spatial-only 1D/2D FEM meshes.

### 1.3 Other Verified Prior Literature
All other citations (Wu et al. 2023, Lu et al. 2021, Daw et al. 2023, Mao & Meng 2023, Yang et al. 2023, Song et al. 2024, Press & Farrar 1990, Jadach 2003, Lepage 1978/2021, Katharopoulos & Fleuret 2018) have been audited against Crossref and have confirmed DOIs and accurate publication venues.

---

## 2. Experimental Reproduction Boundaries

### 2.1 Missing Baseline Protocol Settings in Original Paper
- **Issue:** The original DREIS paper omits critical training hyperparameters: batch size, optimizer decay schedule, learning rate warmup, and weighting coefficients for initial and boundary condition losses.
- **Resolution:** A standardized, pre-registered protocol (Protocol v2) was established:
  - Architecture: $4 \times 128$ MLP with Tanh activation.
  - Optimizer: Adam with cosine learning rate decay ($10^{-3} \to 10^{-5}$) to eliminate catastrophic step-decay swings (which produced up to $13\times$ swings in early exploratory phases).
  - Batch size: $B = 2048$, with $512$ IC and $512$ BC points.
  - Evaluation metric: Median relative $L_2$ error over the final $20\%$ of training steps (`l2re_med`) to filter out transient optimizer noise.
- **Scientific Impact:** Absolute errors are not numerically identical to the original paper's tables (ours are $1.8\times - 12\times$ higher on $5/6$ benchmarks). However, all relative comparisons between Uniform, Fixed DREIS, and DG-DREIS variants are executed under strictly identical training budgets, architectures, and paired random seeds.

### 2.2 Pre-registered Decision Rule Boundary: The 12×12 Burgers Grid
- **Issue:** The pre-registered hypothesis stated: "DG-DREIS maintains error within $10\%$ of the tuned grid ($25\times 25$) from every starting resolution."
- **Observation:** On the $12\times 12$ start on Burgers (`C3`), the ratio vs tuned grid (`E1`) was $0.90538$, narrowly missing the $10\%$ threshold ($1/1.10 = 0.90909$).
- **Handling in Manuscript:** The manuscript does not claim universal grid independence. It explicitly documents this narrow miss and reports that DG-DREIS provides **protection against under-resolved starting grids**, rather than complete grid invariance.

### 2.3 Hyperparameter Sweep Findings (Notebook 15)
- **Observation:** In the sensitivity sweep on Burgers, four hyperparameter perturbations achieved the "BETTER" threshold on $4/5$ seeds:
  - Batch size $B = 4096$ vs $2048$: Ratio $= 1.523$ ($5/5$ wins).
  - Loss weight $\beta_E = 0.95$ vs $0.90$: Ratio $= 1.220$ ($4/5$ wins).
  - Probability EMA $\beta_p = 0.80$ vs $0.90$: Ratio $= 1.126$ ($4/5$ wins).
  - Regularization $\kappa = 2.0$ vs $1.0$: Ratio $= 1.132$ ($4/5$ wins).
- **Handling in Manuscript:** Registered defaults were **deliberately kept unchanged** because adopting new defaults requires independent confirmation on fresh random seeds to prevent regression-to-the-mean bias. The paper highlights that loss parameters (batch size, IC/BC weights) dominate performance across all methods equally, while sampler-specific parameters ($\eta, \kappa$) are robust.

---

## 3. Hardware and Software Environment Notes

### 3.1 Hardware Execution Context
- All 564 production GPU runs were executed on Kaggle instances utilizing NVIDIA Tesla T4 $\times 2$ accelerators.
- Notebook 16 confirmed bit-identical reproduction ($10/10$ runs) across an 18-day gap on Tesla T4 GPUs.
- CPU cross-validation on an Apple Silicon host revealed seed-like divergence ($6.4\%$ median per-run difference) due to floating-point non-associativity in parallel autograd accumulation, while paired multi-seed statistical conclusions reproduced exactly ($1.71\times$ rescue on CPU vs $1.77\times$ on T4).

### 3.2 Compilation and Toolchain Availability
- **LaTeX Toolchain Status:** A complete local TeX Live distribution (`pdflatex`, `latexmk`, `xelatex`) is currently not installed in the local system PATH.
- **Handling in Deliverables:**
  - Complete, syntactically verified IEEE-compatible LaTeX source files (`paper/main.tex`, `paper/supplementary_material.tex`, `paper/references.bib`) are provided.
  - Official IEEEtran class (`IEEEtran.cls` v1.8b) and BibTeX style (`IEEEtran.bst` v1.14) are bundled directly inside `paper/`.
  - All figures are provided in `paper/figures/` in standard PNG format compatible with `graphicx` and `pdflatex`.
  - Detailed build instructions are provided in `paper/README.md` for compilation in Overleaf, TeX Live, or Docker.
