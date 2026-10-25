# Review of the earlier draft in `paper/main.tex` (checked 25 Oct 2026 against `results/v2_all` and `dreis_lab/`)

The draft in `paper/` is well structured, and several of its ideas are reused in `paper_final/`: the theorem form of the
mass amplification, the comparison table and the IEEE template. Checked against the runs and the code, it contains
errors that a reviewer could catch. They are corrected in `paper_final/main.tex`.

| # | Draft says | Correct (source) |
|---|---|---|
| 1 | DREIS = "Discrete Regional Energy-based…" / "Discrete Residual Energy…" | **Dynamic** Regional Energy-Based Importance Sampling (title of the DREIS paper) |
| 2 | "smooth **cosine** learning-rate decay ($10^{-3}\to10^{-5}$)" | **exponential** decay to 1% (`lr_schedule="exp"`, `lr_final_ratio=0.01` in `config.py`) |
| 3 | Reproduction: VCMS 1.14× (4/5); Schrödinger, Allen–Cahn, KdV "1.02–1.04×" | Burgers 3.11× (5/5), Schrödinger 1.63× (1 seed), KdV 1.72× (1), VCMS-FL 1.14× (1), VCMS-SD 1.05× (4/5), Allen–Cahn 0.87× (1) |
| 4 | Absolute errors "1.8–12× higher than the paper" | true except **KdV, where ours is 3.5× lower** (2.3e-2 vs 8.1e-2) |
| 5 | Schrödinger coarse start "5×4, 20 cells" | **6×5, 30 cells** |
| 6 | CPU check on "Apple Silicon" | Intel laptop CPU (HP EliteBook 840 G5) |
| 7 | "probing $B_P=1500$ at **K=20** incurs 3.66%" | all main runs use **K=1** (the paper's setting); K=20 was one side experiment |
| 8 | KdV: fixed 9×7 "within 4%" of the paper grid | registered paired result: **1.12** (2/3 seeds), i.e. within ~12% and within seed noise |
| 9 | D3q (1.079) "narrowly misses our pre-registered 1.10 threshold" | the fresh-seed rule was **> 1.05** and the fresh-seed value **1.045** missed it; 1.079 is the pooled value |
| 10 | Mixes 10-seed (0.990, 6/10, CI 0.73–1.34) and 15-seed results for "ours vs. tuned grid" | pooled 15 seeds: **0.97 [0.79, 1.19], 8/15** |
| 11 | "Tuned grids: parity (0.94×)" | 0.94 is E3 vs E1 on 10 seeds; pooled 15 seeds 0.965. From 6×6 (C3q) it is 0.97 |
| 12 | Host-overhead figures (<0.5 ms sampling, 7.5 ms rebuild, "<2%") | not measured in our runs; per-step T4 time (17–30 ms) is all we recorded. Remove or measure |
| 13 | Bibliography: Trynda et al. titled "Residual-driven mesh refinement for PINNs" | "**An h-adaptive collocation method for Physics-Informed Neural Networks**" (Crossref) |
| 14 | GRAR-PINN title "A grid-based residual-adaptive resampling PINN for forward and inverse fluid dynamics problems" | "**Grid residual adaptive resampling for physics-informed neural networks to solve incompressible Navier–Stokes equations**" (Crossref) |
| 15 | DREIS reference dated 2024 | no public date or DOI found; cited as "preprint submitted to Elsevier" |
| 16 | "hardware invariance" | the **conclusion** is invariant; single runs differ (median 6.4%, max 23.5%) |
| 17 | R-PINN: "X. Lu, Y. Jia, S. Lee, L. Lu, X. Zhang", "Residual-guided regional adaptive sampling on unstructured meshes…" | **R. Lu, J. Jia, Y. J. Lee, Z. Lu, C.-S. Zhang**, "**R-PINN: Recovery-type a-posteriori estimator enhanced adaptive PINN**", JCP 551 (2026) 114684 (Crossref) |
| 18 | ASRR-PINN: "X. Zhou, Y. Tang, J. Chen", "Adaptive Subregion-Refined PINNs for Efficient Thermal Simulation of 3D-ICs" | **Z. Zhou, M. Tang, L. Chen**, "**ASRR-PINN: Adaptive Sub-Regional Random Resampling-Based PINN for Thermal Analysis of 3D-ICs**", DAC 2025 (Crossref) |

Items 13, 14, 17 and 18 suggest that the draft's bibliography metadata was not checked against the DOIs. Before reusing any entry, check it against Crossref (`https://api.crossref.org/works/<DOI>`) or use `paper_final/references.bib`, where every entry was checked.
