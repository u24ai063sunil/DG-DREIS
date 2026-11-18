# Answers to the professor's questions of 14 Oct 2026

*All numbers come from `results/v2_all` (570 runs: 564 on Tesla T4 GPUs plus 6 on a laptop CPU; notebooks 12–16 added 196 on 14–21 Oct) and the paper (`latest-rp-2.pdf`).
"Ratio" = error of the second method / error of the first, so > 1 means the first is better. "(w/n)" = the first
wins on w of n paired seeds. Errors are the median relative L2 error over the last 20% of training (`l2re_med`).*


**Status on 20 Oct (short answers; details below):**

| # | Question | Short answer |
|---|---|---|
| 1 | Hyperparameters, with proof | Each value is tagged and sourced: paper (page/table), tuned by us on a held-out seed with a criterion that does not use the reference solution, or justified by the ablation. **Notebook 15 (20 Oct, T4×2):** κ and η insensitive; batch 4096 **1.52× (5/5)**; IC/BC 0.3 **0.52× (0/5)**; four variants BETTER on 4/5 seeds need fresh seeds before adoption. **Registered defaults unchanged.** See Q1 and "Notebook 15 result" at the end. |
| 2 | Related papers | `docs/RELATED_WORK.md`, 48 checked references. Trynda, GRAR and ASRR **full texts read 19 Oct**. Closest prior art is still Trynda (FEM guiding mesh, refine-only). Novelty locked: DREIS-specific probing + neighbour propagation + tempered IS; area-weighting necessity; robustness + direction-adaptive on Burgers. Optional extra PDEs not required. |
| 3 | Machine dependency | **Done** (notebook 16). **Same hardware (T4):** all 10 reruns bit-identical to the originals, every logged evaluation included, 18 days and code 0.4.0 → 0.12.0 apart. **Different hardware (laptop CPU, no P100 on Kaggle):** runs differ like different seeds (median 6.4%, max 23.5%), but the conclusion holds: ours vs fixed 6×6 1.71× (3/3) on CPU vs 1.77× on T4. |
| 4 | Inverse problems | **Tested (notebooks 14, 14b).** The method transfers: DREIS and our grid speed up the Adam phase (1.65×, 1.37×, 5/5). After L-BFGS polishing every method recovers ν to ~0.5%, and the sampler then gives no final advantage. |
| 5 | Other PDEs | All 6 paper PDEs were tested. Ours helps where grid resolution matters (Burgers 1.63×, Schrödinger 1.16×) and is neutral elsewhere. **KdV tested (notebook 13b): not grid-sensitive, ours neutral (1.00) with a quarter of the cells.** |
| 6 | Merging | Works as a cell-economy tool: 29–42% fewer cells at equal error from a too-fine start. Combined with direction-adaptive splitting it is 9.5% more accurate (5/5) with 10% fewer cells. It never fires from a coarse start. |
| – | Direction-adaptive splitting (from the ablation) | **Confirmed on fresh seeds:** ~10% more accurate at the same cell count on Burgers (15/15), never worse, neutral on Schrödinger. Not made the default (registered rule). |

---

## Q1. How were the hyperparameters chosen, and what is the proof?

Every value in `dreis_lab/config.py` carries one of three tags. The proof differs by tag.

### (a) [PAPER]: taken from the paper, so the proof is the page

| Value | Our setting | Where in the paper |
|---|---|---|
| Probe budgets B_R, B_P | 200, 1500 | Table 1 caption, p. 5 ("All main experiments use B_R = 200, B_P = 1500 …") |
| Probe exploration ratio ξ | 0.3 | Table 1 caption, p. 5 |
| Refresh interval K | 1 | Table 1 caption, p. 5 (K = 20 is the paper's cheap variant, our E12a) |
| Grid (n_x, n_t), 4/8-neighbourhood, γ, λ_c | per PDE | Table 1, p. 5 (e.g. Burgers 25×25, 4-nbr, γ 0.30, λ_c 0) |
| Initial energy E_r = 1 | 1 | Sec. 3.2, p. 4 |
| Probe allocation ∝ p_r·√n_r, energy = mean log(1+ρ²) (+λ_c curvature) | as printed | Eq. 3 and Alg. 1, p. 4–5 |
| PDE constants (ε = 0.01 AC, ν = 0.01/π Burgers, β = 0.0025 KdV, VCMS speeds 0.85/0.58) | as printed | Sec. 4.1, p. 5 |
| Network 3–5 layers, width 64–256, Adam, 40k–100k iterations, lr ∈ [7e-4, 2e-3] | 4 × 128, Adam, lr 1e-3; 40k Burgers, 60k AC/NLS/VCMS, 100k KdV | Sec. 4.1, p. 5 (paper gives **ranges only**; our values sit inside them) |
| Tempered importance weight (Nq+ε)^(−τ), τ ∈ [0, 1], batch-mean normalised | as printed | Eq. 6, p. 4 |

The paper gives ranges only for the network and optimiser, so "4 × 128, lr 1e-3" is our choice inside those ranges.
The same values are used for **every** method, so they cannot favour any one of them.

### (b) [ASSUMPTION]: not given in the paper, so the proof is our evidence

| Value | Setting | Evidence |
|---|---|---|
| α (concentration) and τ_max (weight strength) | α = 1, τ = 1 | **Tuned before any comparison** on a held-out seed (1999), on Burgers and VCMS-SD, over the grid α ∈ {1, 2, 3} × τ ∈ {0.5, 1}. The criterion is the held-out PDE residual, which **never uses the reference solution**, so nothing leaks from the test metric. α=1, τ=1 had the lowest geo-mean held-out residual (1.06× the best on each PDE; every other cell scored 1.49–2.47×). τ = 0.5 was 2–3× worse on both PDEs. Table: `analysis.tune_table`, data in `results/P3b`. |
| Learning-rate schedule | smooth exponential decay to 1% of the initial rate | With the paper-style step decay (P3), the error over the last 20% of training swung **up to 13×** (Burgers uniform; 10× VCMS-SD). After the switch (v2), it swings at most 1.4× on all 6 PDEs. Same comparison for every method. |
| Candidate pool N | 131,072 = 2^17 | Rule (complete_solution.docx §5.10): N ≥ R₀ · 4^D_max · n_child so every child cell keeps ≥ 8 points; the largest paper grid (VCMS-SD, 1008 cells) needs 129,024. Using one pool for all PDEs and methods keeps them comparable. |
| κ, β_E, β_p, η, ε, E_min, batch 2048, 512 IC + 512 BC points, unit loss weights | see config | **Not tuned; plain defaults, used for all methods.** Only the sign of κ was tested (ablation A_skm: no effect). Untested values remain the main gap in the "proof" (see "What is still missing" below). |

### (c) [OURS]: parameters of our method, so the proof is the ablation study (notebook 11, Burgers from 6×6, 5 fresh seeds)

| Parameter | Value | What the ablation shows (ratio vs our default; < 1 = the change hurts) |
|---|---|---|
| Area-weighted region mass | on | **Essential**: off (A_lit) 0.47 (0/5), worse than doing nothing |
| θ_split (split threshold) | 2 | 1.5: 0.97, no effect; 3: 0.92 (0/5), slightly worse. 2 lies on the flat part of the curve |
| K_G (grid-decision interval) | 500 | 100: no effect; 2000: 0.907, **hurts** |
| P_split (persistence) | 2 | 1: no effect |
| k_warm (warm-up) | 5000 | 0: no effect |
| D_max (depth) | 3 from 6×6 (2 from the paper grid) | 2: 0.914 (0/5), worse |
| L_max (cell cap) | 622 < paper grid's 625 | removing it changes nothing (cap never reached); kept for a fair cell budget |
| Child mass by area vs by point count | area | no effect |
| Contact-weighted adjacency | on | no effect |
| Children per split | 2×2 | x-only same accuracy with 4.7× fewer cells; t-only 0.65 (**hurts**); 3×3 no gain → **direction matters**. Notebook 12 (per-cell direction): same or ~10% better accuracy with about half the added cells from the coarse start; not adopted as default (see the notebook 12 section) |
| θ_merge, P_merge | 0.5, 3 | set below θ_split for hysteresis; **untested** |
| dir_bins, dir_rho, dir_min (new, notebook 12) | 4, 0.25, 64 | checked offline on trained models: the choice is the same with 300 or 2,000 probe points; used in notebook 12; sensitivity **untested** |

The rules for every test were written **before** the runs (pre-registration). A failed rule (e.g. S2 at 0.905 vs 0.909)
stays failed; thresholds are never moved afterwards. The seeds are separate: 1999 for tuning, 2000–2009 for the
main study and 2010–2014 for the ablation.

**Notebook 15 (run 20 Oct, kernel `kavyabhatiya/dreis-nb15-sensitivity`, T4×2).** The untuned defaults (κ, β_E, β_p, η,
batch size, IC/BC weights) were swept one at a time on C3q, Burgers, seeds 2010–2014 ($65$ runs), with verdicts registered
before the run. Full REPORT table: **"Notebook 15 result"** at the end of this file. Summary: sampler settings are robust;
loss settings (batch size, IC/BC weights) matter most; four variants cleared the BETTER bar on 4/5 seeds — **registered
defaults in `dreis_lab/config.py` are unchanged** until fresh-seed confirmation.

---

## Q2. Papers related to DREIS and to our approach

The full study is in `docs/RELATED_WORK.md`. It covers 48 checked references, a comparison table and a novelty
assessment. In short:

* **DREIS and its baselines:** RAD (Wu et al. 2023), R3 (Daw et al. 2023), ASM II (Mao & Meng 2023, a specific
  method), DMIS (Yang, Qiu & Fu, AAAI 2023), and the tempered weights of Katharopoulos & Fleuret (2018).
  The DREIS paper itself names "an adaptive grid that refines high-energy regions" as future work (p. 11).
* **Adaptive Monte Carlo:**
  * VEGAS (Lepage 1978)
  * MISER (Press & Farrar 1990): splits in two, along the one axis that best separates the variance.
  * Foam (Jadach 2003): binary splits, and cell probability ∝ volume × density, which is our area-weighting rule.
* **Adaptive mesh refinement:** Berger–Oliger (1984) and Berger–Colella (1989); quadtree AMR with complete-family coarsening; anisotropic refinement.
* **Closest prior art:** Trynda et al., *An h-adaptive collocation method for PINNs*, J. Comput. Sci. 91 (2025)
  102684. **Full text read 19 Oct.** Nested *h*-FEM guiding mesh; elements are broken when mean residual / size exceeds
  a tolerance; a fixed budget *N* is placed by roulette then uniformly in the element. There is **no merge**, no DREIS
  probed energy, no neighbour-energy fallback, and no tempered IS weights. GRAR-PINN (fixed residual-sensor grid + extra
  LHS rectangles) and ASRR-PINN (3-D-IC thermal recursive split + volume-weighted loss) were also read. Overlap is not
  large enough to drop claim 1 or to require extra PDEs.
* **Honest novelty position** (locked 19 Oct, to our knowledge):
  1. Split/merge of a quadtree inside a DREIS-style regional importance sampler (probed energy + neighbour propagation + tempered weights).
  2. The demonstration that area weighting is *necessary* there (0.47× without it).
  3. Robustness to the starting grid, plus direction-adaptive splitting as a confirmed Burgers improvement (not the default).

---

## Q3. Does the implementation depend on the machine?

**What is known:**

1. **All 404 reported runs ran on the same hardware** (Tesla T4, Kaggle; recorded in each `final.json`). Every
   comparison in the reports is therefore like-for-like.
2. **Same machine, same settings, same seed → bit-identical results.** Each random stream (pool, network
   initialisation, IC/BC points, probes, batches) has its own seed. Tests T13 and T28 check that a run stopped and
   resumed gives exactly the same losses as an uninterrupted one. Re-running version 0.8.0 and 0.9.0 code gave identical numbers. Across Kaggle sessions too: notebook 12 (D3q, D3, run 14 Oct) and the C3q/E3 runs from earlier notebooks (other days, other Kaggle T4 machines) have bit-identical logs up to the first grid split at step 5,000, checked on 4 seeds.
3. **Different hardware or a different number of CPU threads → different last bits**, because floating-point
   additions happen in a different order (measured: see the thread test below).
   * Over a full 40k-step training these tiny differences *can* grow into a seed-sized difference. Our own data
     shows it: E1 and E2 compute the same mathematics through different code paths (on a uniform grid, area weights
     and contact weights are constants), yet they ended about 25% apart on a single seed.
   * The thread test below shows that the growth is not immediate.
4. **Consequence: no claim rests on a single run.** All conclusions use paired comparisons over 5–15 seeds. The
   seed-to-seed spread is large (fixed DREIS on Burgers varies 2.8× across seeds). Hardware-induced differences
   are of the same kind as seed noise, so they average out in the same way.
5. **What does depend on hardware:**
   * wall-clock times: the paper's iso-accuracy tables (Tables 4–5) are in seconds on the authors' GPU;
   * memory limits.
   We report accuracy at a fixed number of iterations, which is hardware-independent. A T4 needs ~17–30 ms per step;
   the laptop CPU needed ~0.2 s per step for the full Burgers model (measured 14 Oct, two runs sharing 8 cores), i.e. 7–10× slower. That is why all experiments run on Kaggle.

**Thread test (local CPU, tiny Burgers run of 400 steps, identical except the thread count):**
* 1 thread vs 1 thread: bit-identical.
* 1 vs 4 threads: the loss differs from step 2 onwards, but only at the 1e-7 relative level. It stays there for
  400 steps, and the final error agrees to 7 digits (5.939690e-01 both).

So the implementation is deterministic on a given setup, and machine-level rounding differences start tiny. Whether
they stay tiny over 40k steps is not shown by this test; the E1/E2 pair suggests they can grow. That is the reason
for the confirmation experiment below.

**Notebook 16 result (19 Oct, `ojassrivastava05/dreis-nb16-hardware`).** The Kaggle session used a **Tesla T4** (not P100);
runs are tagged `HWT4_C1q` / `HWT4_C3q`. Without the original T4 `C1q`/`C3q` folders from `results_prior_nb14b.zip`,
per-run bit-identity (HW1) and HW2 drift tables could not be filled in the Kaggle session. **They were filled locally on
20 Oct**, where the originals are in `results/v2_all` (table below).

```
# Notebook 16: hardware check (originals: Tesla T4)

## T4
C3q vs C1q on T4: 1.780 (5/5); on T4, same seeds: - (0/0)

## Automatic verdicts (pre-registered 2026-10-17)
T4: incomplete data (0/10 runs)   [missing original C1q/C3q in the same results tree]
```

**HW1 (same GPU type, computed locally 20 Oct): REPRODUCED EXACTLY.** All 10 reruns are bit-identical to the originals:
the final and median-last-20% L2RE match, and so does **every one of the 80 evaluations in each training log** (losses,
errors, grid diagnostics). Only the wall-clock time differs. The originals were run on 1–2 Oct with code **0.4.0** in
other Kaggle sessions. The reruns used code **0.12.0** on 19 Oct. So eight code versions and 18 days later, on another T4
machine, the results are identical to the last bit.

| run | seeds | identical to the original? | wall-clock original → rerun |
|---|---|---|---|
| C1q (fixed 6×6) | 2000–2004 | 5/5, full logs identical | 775–1183 s → 1128–1150 s |
| C3q (ours from 6×6) | 2000–2004 | 5/5, full logs identical | 716–1155 s → 767–1158 s |

**HW3 (coarse-start rescue on the new session): holds**: 1.78× with 5/5 wins, identical to the original 1.78× on these
seeds (as it must be, since every run is identical).

**HW2 (different hardware): run on the laptop CPU, 20–21 Oct.** Kaggle offered no P100 (only T4 ×2 and a TPU, which
our PyTorch/CUDA code cannot use), so the different-hardware test ran on an Intel laptop CPU instead. That is a larger
change than P100 vs T4: a different processor type and different maths libraries. C1q and C3q, seeds 2000–2002 (the
short version, so HW3 needs 3/3 wins), tagged `HWCPU_*`.

| run | seed | T4 | CPU | CPU / T4 |
|---|---|---|---|---|
| C1q | 2000 | 8.59e-3 | 8.87e-3 | 1.03 |
| C1q | 2001 | 3.32e-3 | 3.48e-3 | 1.05 |
| C1q | 2002 | 7.39e-3 | 8.03e-3 | 1.09 |
| C3q | 2000 | 4.78e-3 | 5.90e-3 | 1.23 |
| C3q | 2001 | 1.76e-3 | 1.91e-3 | 1.08 |
| C3q | 2002 | 4.50e-3 | 4.41e-3 | 0.98 |

* **HW2:** 0/6 runs identical; per-run difference median **6.4%**, max **23.5%**, as predicted ("a few percent up to
  about 25%"). The logs show how this happens: for C1q seed 2000, the CPU and T4 runs agree to 0.03% at step 500, 0.3% at step 1,000, 8% at
  step 2,500 and 34% at step 5,000. After that, the run behaves like a different seed. Five of the six CPU runs ended
  slightly worse than their T4 twin; with 6 runs this is not evidence of a systematic effect.
* **HW3 on CPU: holds.** Ours vs fixed 6×6 is **1.71× (3/3)**, against 1.77× on the T4 for the same seeds.
* **Cost:** about 2.6–3.4 h per run on the CPU, against 13–20 min on a T4 (about 10× slower).

**Answer to Q3:** the implementation is exactly reproducible on the same hardware type (T4: every logged number
identical, 18 days and eight code versions apart). On different hardware (CPU vs GPU), individual runs differ like
different seeds (median 6%), but the conclusions, which are always paired comparisons over several seeds, do not change.

---

## Q4. Does the same method work for inverse problems?

*Update 15 Oct: tested. See "Notebook 14 result" and "Notebook 14b result" at the end.*

**In principle, yes, unchanged.** In an inverse problem (example: Burgers with unknown viscosity ν), the loss is:
* the PDE residual on collocation points, plus
* a data misfit on fixed observation points, plus
* the IC/BC terms.

ν becomes a trainable parameter. DREIS and DG-DREIS act **only on the choice of collocation points for the residual
term**, and that term still exists. So the sampler, the grid, the importance weights and the area weighting all apply
as they are.

**What is different, and could break it:**

* The residual now mixes "network error" with "parameter error". Early on, a wrong ν makes the residual large
  everywhere. That flattens the energy field and could trigger splits in the wrong places. The warm-up before splitting
  (k_warm) and the slowly rising τ already help with this.
* The data term is not sampled, so the method cannot help where the problem is a lack of data.
* Success is measured differently: by the error of the recovered ν, as well as the field error.

**Literature:** residual-driven adaptive sampling has already been applied to inverse problems:
* FI-PINNs Part III, 2024;
* Mao & Meng 2023, *inverse Burgers with ν unknown, on fixed subdomains*: the closest precedent to us;
* VW-PINNs 2024: volume weighting cut the inverse error > 10×, which supports our area-weighting argument.

**Concrete test (now built: code 0.10.0, `notebooks/14_inverse_burgers.ipynb`, 25 runs, ~2–2.5 h; rules J1–J3 in `analysis.inverse_report`):**
* *Code:* an `inverse` option in which ν = exp(trainable), plus 2,000 noisy observations of u (1% noise) drawn from the reference solution.
* *Metrics:* relative error of ν and L2RE of u.
* *Runs:* compare uniform, fixed DREIS (E1), fixed 6×6 (C1q) and ours from 6×6 (C3q). That is 4 methods × 5 seeds = 20 Burgers runs ≈ 1.5 h on Kaggle.
* *Pre-registered question:* does the coarse-grid protection (C3q vs C1q) survive when ν is unknown?

---

## Q5. Other PDEs

*Update 17 Oct: the KdV coarse-start test ran. See "Notebook 13b result" at the end: KdV is not grid-sensitive, and ours is neutral.*

We have already run more PDEs than Burgers. The method was tested on all **six** settings of the paper (Allen–Cahn,
Burgers, KdV, Schrödinger, VCMS-FL, VCMS-SD) from the 2× coarser start:

| PDE | DREIS vs uniform | ours vs fixed, 2× coarser start | ours vs fixed, 4× coarser start | Does grid resolution matter? |
|---|---|---|---|---|
| Burgers (shock) | 3.11 (5/5) | **1.28 (10/10)** | **1.63 (15/15)** | yes: fixed 6×6 is 1.71× worse than 25×25 |
| Schrödinger (localized peak) | 1.63 (1 seed) | 1.08 (5/5) | **1.16 (5/5)** | mildly (1.14×) |
| KdV (solitons) | 1.72 (1 seed) | 1.09 (2/3) | from 4× coarser: 1.00 (2/5) | **no** (notebook 13b: fixed 4× coarser is within ~12% of the paper grid, 2/3) |
| Allen–Cahn (interfaces) | 0.87 (1 seed) | 1.00 (2/3) | not run | no (coarse fixed grid = paper grid) |
| VCMS-FL (fast source) | 1.14 (1 seed) | 0.94 (2/3) | not run | no |
| VCMS-SD (slow source) | 1.05 (4/5) | 1.01 (4/5) | not run | no (sampling barely matters: uniform ≈ DREIS) |

**Pattern:** our method helps exactly where the grid resolution matters for fixed DREIS (Burgers, Schrödinger,
probably KdV), and is neutral elsewhere. It never clearly hurt; VCMS-FL at 0.94 on 3 seeds is within noise.

**What would strengthen this:**
1. **KdV from 4× coarser (C1q/C3q/D3q, 5 seeds; done in notebook 13b: not grid-sensitive, ours neutral).** This is the one paper PDE where resolution seems to matter but the
   evidence is only 3 seeds. Cost: 15 runs × 80 min ≈ 5 h on Kaggle.
2. **New PDEs outside the paper,** chosen to *need* local resolution and to have exact solutions, for example:
   * Burgers with ν/4 (a sharper shock, exact Cole–Hopf reference; "Route B");
   * a 2-D Poisson/Helmholtz problem with a sharp peak or a boundary layer (a boundary layer is a one-direction feature, a natural test for direction-adaptive splitting).

   Each needs a new PDE class + reference (~half a day) and ~2–4 h of GPU.
3. A problem where DREIS is known to be weak (Allen–Cahn) is not a good test for a grid method: resolution does not matter there.

---

## Q6. Merging of cells

*Update 15 Oct: merging + direction-adaptive splitting was tested. See "Notebook 13 result" at the end.*

**We tried it** (notebooks 09–10b, code in `Grid.merge` and `RegionalSampler._merge_phase`). A complete group of sibling
cells merges back into its parent when all siblings have stayed easy (S < 0.5) for 3 consecutive grid decisions.
Results:

| Start | PDE | Merges per run | Final cells (merge vs split only) | Accuracy merge vs split only | Wall time |
|---|---|---|---|---|---|
| 2× finer than the paper grid (F3m vs F3) | Burgers, 10 seeds | 475 | **1,958 vs 3,380 (−42%)** | 1.00 (5/10), equal | −1.5% |
| 2× finer (F3m vs F3) | Schrödinger, 5 seeds | 312 | **2,252 vs 3,173 (−29%)** | 1.00 (2/5), equal | equal |
| 4× coarser (C3q) | Burgers and Schrödinger | **0, cannot fire** | — | — | — |

What the logs show:

1. **Merging is a one-off coarsening, not continuous tracking.** Most merges happen by step 8,000, i.e. in the first
   grid decisions after warm-up: 83–90% on Burgers and 95–96% on Schrödinger, over all F3m runs. In those decisions
   the too-fine start is coarsened back toward the paper grid in easy regions. After step 10,000 only 3–12% (Burgers)
   and 2–3% (Schrödinger) of the merges happen.
2. **From a coarse start, merging can never fire.** We checked every complete sibling group in the saved grids of all
   C3q runs (Burgers and Schrödinger, steps 10k/20k/40k). **None** had all four children below the merge threshold.
   The median group's hottest child was 5–15× the average difficulty. Cells only split where the error is high, so their children stay hot.
3. **So merging is a cell-economy tool, not an accuracy tool.** It gives the same accuracy with 29–42% fewer cells
   when the start is too fine. It would matter for accuracy only if the hard region moved a lot during training.
   In our space-time PINNs it does not, because a moving source is a fixed diagonal band in the (x, t) domain.

**Untested and worth adding:**
* merging combined with direction-adaptive splitting (shapes now mix 2×1, 1×2 and 2×2; the code supports merging any shape: test T25);
* a sensitivity check of θ_merge / P_merge.

The first is now built (D3m in `notebooks/13_confirm_merge.ipynb`, rules M1–M2). Both are cheap additions to a follow-up notebook. Merging's real use case is a *too-fine* starting grid, so the
natural test is F3m with direction-adaptive splitting from the 2× finer start.

## Notebook 12 result: direction-adaptive splitting (run 14 Oct 2026, 30 runs, T4)

Each hot cell is halved along x, along t, or both, depending on where its error changes (rules in
`docs/ARCHITECTURE.md`). D3q = C3q (6×6 start) with this rule; D3 = E3 (paper grid start) with this rule.
Paired over seeds; ratio > 1 means the first-named method has lower error.

| PDE | comparison | error ratio (wins) | cells added | pre-registered rule |
|---|---|---|---|---|
| Burgers (10 seeds) | D3q vs C3q | 1.096 (10/10) | 142 vs 299 (0.48×) | R1 ✓, R2 ✓ |
| Burgers | D3q vs fixed 6×6 (C1q) | 1.86 (10/10) | | R3 ✓ |
| Burgers | D3 vs E3 | 1.094 (10/10) | 926 vs 936 (0.99×) | R1 ✓, **R2 ✗** |
| Schrödinger (5 seeds) | D3q vs C3q | 1.01 (4/5) | 179 vs 322 (0.56×) | R1 ✓, R2 ✓ |
| Schrödinger | D3q vs fixed 6×5 (C1q) | 1.17 (5/5) | | R3 ✓ |
| Schrödinger | D3 vs E3 | 1.01 (3/5) | 750 vs 750 (1.00×) | R1 ✓, **R2 ✗** |

**Registered verdict: do not adopt as the default**, because R2 failed for the paper-grid start. We keep that verdict.

**Why R2 failed: a flaw in the rule, not in the method.** E3 and D3 both stop at the same cell cap (2.5× the
starting cells: 1,562 on Burgers, 1,250 on Schrödinger). E3 hit the cap in every run, and this was already visible in
the notebook 10 data. So "cells added" could not differ by construction, and R2 was untestable for that start. I
should have caught this before fixing the rules. We do not re-score it afterwards, as with S2.

**What the data does show (not pre-registered, so reported as observations):**
1. **From the coarse start the method does what it was built for, on both PDEs:** the same or better accuracy, about half the added
   cells, and the coarse-grid rescue kept.
2. **Burgers is about 10% more accurate at both starts, 10/10 seeds each** (worst seed 1.03×). With a full cell
   budget (D3 vs E3) the same number of cells gives 9% lower error. On Schrödinger there is no accuracy change (1.01).
   D3q from 6×6 also has the lowest geo-mean error of all Burgers methods (3.41e-3; paper grid E1 3.70e-3), but
   paired against E1 that is only 1.085 with 6/10 wins (seed noise), so it is not a claim.
3. **My split-direction prediction was only half right.** Up to step 10,000 Burgers splits were mostly along x (70% x,
   17% t, 13% both), as predicted. After that most splits were along t, so the run total is 31% x / 61% t / 8% both.
   The reason: by step 8,000 every Burgers and Schrödinger D3q run had reached full x-depth (D_max = 3) in the shock/peak cells.
   After that the rule can only refine those cells further in t. In the final grids, 97% (Burgers) and 100%
   (Schrödinger) of the t-refined cells already have full x-depth. So the rule first spends cells where they help most (x),
   then continues in t, and never spends cells on t alone in cells that are still coarse in x.
4. **No measurable cost.** The rule reuses the probe points. Wall times differ more between Kaggle sessions (C3q:
   716–1,264 s for the same work) than between methods. The CPU timing check (801 s vs 816 s) is the clean comparison.

**Possible follow-up, if wanted, with rules fixed first:** a fine-start test that compares at an equal cell budget
(error at the same cap) or raises the cap, plus a few fresh Burgers seeds to check the ~10% gain. Until then the safe
statement is: *direction-adaptive splitting reaches the quadtree's accuracy from a coarse start with about half the
added cells; on Burgers it was also ~10% more accurate in all 20 paired runs.*

## Notebook 13 result: fresh-seed check and merging (run 15 Oct 2026, 25 runs, T4)

Burgers. Seeds 2010–2014 had never been used for direction-adaptive runs. Ratio > 1 means the first-named method is better.

| comparison | seeds 2000–2009 | fresh 2010–2014 | pooled 15 seeds | rule | verdict |
|---|---|---|---|---|---|
| D3 vs E3 (paper-grid start, **equal cell budget**) | 1.094 (10/10) | **1.098 (5/5)**, every seed 1.06–1.13 | 1.095 (15/15) | C2: > 1.05, ≥ 4/5 | **CONFIRMED** |
| D3q vs C3q (6×6 start) | 1.096 (10/10) | 1.045 (5/5), every seed 1.03–1.07 | 1.079 (15/15) | C1: > 1.05, ≥ 4/5 | not confirmed (just below the bar) |
| D3q vs paper DREIS E1 | 1.085 (6/10) | 0.969 (2/5) | 1.045 (8/15) | C3: > 1.10, ≥ 12/15 | not better (as predicted) |
| D3m vs F3m (2× finer start, merging) | – | 1.095 (5/5), seeds 2000–2004 | – | M1: ≥ 1/1.10 | accuracy kept (in fact better) |
| final cells D3m vs F3m | – | 1,786 vs 1,975 (0.90×) | – | M2: ≤ 0.85× | **not met** |

**What this means:**
1. **First confirmed accuracy gain of our method on fresh seeds.** With the same number of cells (both runs fill the
   cell cap), direction-adaptive splitting is about 10% more accurate on Burgers: 15 of 15 seeds, and the gain is the same
   size on the fresh seeds as on the original ones.
2. **From the coarse start the gain is smaller than first measured.** It was 4.5% on the fresh seeds, below the 5% bar we
   set, although every one of the 15 seeds favours D3q. The robust statement is: about half the added cells, never worse, and a small
   consistent gain. As with S2, we do not re-score the narrow miss.
3. **Merging + direction-adaptive splitting works together.** It is 9.5% more accurate (5/5) with 10% fewer cells than F3m.
   The 15% cell saving I predicted did not happen. Direction-adaptive splits add fewer cells each (78% were x-only), but the
   run made twice as many of them (604 vs 302), reinvesting the saving into finer x resolution near the shock.
   The number of merges was unchanged (486 vs 477).
4. **Still not better than the paper's own method** on its own grid from the coarse start (C3 fails, as predicted). D3
   (ours from the paper grid) vs E1 is 1.057 (11/15), not a registered test.
5. **Schrödinger (notebook 12) showed no change (1.01)**, so the gain is problem-dependent. On Burgers the shock is a
   vertical line in (x, t), which suits splits along one axis. On Schrödinger the sharp peak is localised in both x and t.

## Notebook 14 result: inverse Burgers (run 15 Oct 2026, 25 runs, T4) — answer to Q4

ν is unknown: the initial guess is 0.05, the true value 0.01/π = 3.18e-3. It is learned from 2,000 observations with 1% noise. Seeds 2000–2004.
Ratio > 1 means the first-named method is better.

| comparison | u error ratio | ν error ratio | rule | verdict |
|---|---|---|---|---|
| fixed DREIS (I1) vs uniform (I0) | 1.65 (5/5) | 1.80 (5/5) | J1: > 1.10, ≥ 4/5 | **DREIS helps** |
| ours from 6×6 (I3q) vs fixed 6×6 (I1q) | 1.37 (5/5) | 1.44 (5/5) | J2: > 1.10, ≥ 4/5 | **coarse-start rescue** |
| ours from 6×6 (I3q) vs paper grid (I1) | 1.02 (3/5) | 1.02 (3/5) | J3: ≥ 1/1.10 | **parity kept** (349 vs 625 cells) |
| direction-adaptive (ID3q) vs quadtree (I3q) | 1.025 (5/5) | 1.03 (5/5) | reported only | small, consistent |

**All registered rules hold, and every prediction held.** The method carries over to the inverse problem with the
same ordering as in the forward problem: DREIS beats uniform, ours rescues a too-coarse grid, ours from 6×6 matches
the paper grid with about half the cells, and direction-adaptive splitting is slightly better. The gains are smaller than in the
forward problem (DREIS vs uniform 1.65 here vs 3.1 forward), as predicted, because the observations already carry the
shock. The feared failure (a wrong early ν misleading the sampler) did not happen.

**Important limitation: no method identified ν within 40,000 steps.**
* The learned ν ended at 4.5e-3 (ours, paper grid) to 5.6e-3 (uniform), against 3.18e-3: errors of 42–79%.
* The u error (≈ 2e-2) is about 5× the forward problem's. Both were still falling smoothly at step 40,000 in every run.
* The data loss (≈ 1.5e-4) was still about 4× above the noise level (≈ 4e-5).
* So the runs are under-trained, not stuck: ν falls only as fast as the network sharpens the shock (a 10× learning
  rate for ν did not help in the CPU check).
* The comparison therefore measures **how fast each sampler gets there**. That is a fair comparison, since all
  methods had the same budget, but it is not a demonstration of accurate parameter identification.
* Raissi et al. reached ~1% ν error with a long L-BFGS optimisation.

**To claim identification (optional follow-up):** add an L-BFGS polishing stage after Adam (standard for inverse
PINNs; the sampler would fix the final collocation set), or train longer. Either way, I1, I3q and I0 on 5 seeds take ≈ 2–3 h.

## Notebook 14b result: inverse Burgers after L-BFGS polishing (run 15 Oct 2026, 25 runs, T4)

Each notebook-14 run was continued with up to 5,000 L-BFGS iterations. The residual points were a fixed set of 10,000
drawn from that run's final sampling distribution. Polishing took ~6 min per run on top of ~20 min of Adam.

| method | u L2RE: Adam → + L-BFGS | ν error: Adam → + L-BFGS | learned ν (true 3.183e-3) |
|---|---|---|---|
| uniform (I0L) | 3.3e-2 → **5.7e-4** | 79% → **0.36%** | 3.198e-3 |
| paper DREIS (I1L) | 2.0e-2 → **6.4e-4** | 44% → **0.53%** | 3.186e-3 |
| fixed 6×6 (I1qL) | 2.7e-2 → **5.8e-4** | 62% → **0.63%** | 3.200e-3 |
| ours 6×6 (I3qL) | 2.0e-2 → **5.7e-4** | 43% → **0.48%** | 3.197e-3 |
| ours, direction-adaptive (ID3qL) | 1.9e-2 → **5.7e-4** | 42% → **0.35%** | 3.188e-3 |

**Verdicts (rules fixed before the run):**
* P1 (polishing helps every method): holds, 5/5 each.
* P2 (ν within 5%): **holds by a wide margin**. Every method ends at 0.35–0.63%, and no single run exceeded 1.5%.
* J1L (DREIS beats uniform): **not met**. After polishing, uniform is slightly *better*: 0.89 on u (1/5) and 0.69 on ν (1/5).
* J2L (rescue): not met on u (1.02, 3/5), met on ν (1.31, 4/5).
* J3L (ours vs paper grid): parity kept. Ours is slightly ahead (u 1.12, ν 1.10; 4/5), which was not a "better" test.

**What it means:**
1. **The inverse problem is solved.** ν is recovered to about 0.5% from data with 1% noise, which matches Raissi et al.
   The u error (≈ 6e-4) is better than any forward result in this project (best forward ≈ 3.4e-3) and better than the
   paper's DREIS Burgers figure (1.24e-3), because the 2,000 observations add information.
2. **After L-BFGS the sampler no longer matters, and uniform is at least as good.** The sampler's advantage is real
   during the Adam phase: DREIS 1.65× better than uniform, ours rescuing a coarse grid by 1.37×, all 5/5. But it
   disappears once all methods share the same full-batch optimiser. The per-seed ν errors move together across
   methods: seed 2000 gives 0.9–1.5% for every method, seed 2004 0.06–0.7%. So what remains is mainly the noise in each
   seed's observations, not the sampler. A likely reason uniform edges ahead is that the importance weights reduce the effective
   number of the 10,000 fixed points. This is not tested.
3. **Honest summary for Q4:** DREIS and our grid make the stochastic (Adam) phase of an inverse PINN converge faster.
   They give no final-accuracy advantage once the run is finished with L-BFGS on a fixed point set. Our method was never
   worse than the paper's, and it used about half the cells.

## Notebook 13b result: KdV from the 4× coarser start (run 17 Oct 2026, 15 runs, T4)

The start is 9×7 = 63 cells; the paper grid is 36×30 = 1,080. Seeds 2000–2004; E1/C1/C3 exist for seeds 2000–2002 only.

| method | cells | geo-mean L2RE |
|---|---|---|
| fixed 9×7 (C1q) | 63 | 2.43e-2 |
| ours, quadtree (C3q) | 258 (207–306) | 2.44e-2 |
| ours, direction-adaptive (D3q) | 160 | 2.44e-2 |
| fixed 18×15 (C1, 3 seeds) | 270 | 2.89e-2 |
| paper grid (E1, 3 seeds) | 1,080 | 2.31e-2 |

**Verdicts (rules fixed before the run):**
* K1 (does the coarse grid hurt?): paper grid vs fixed 9×7 is 1.12 (2/3), which **fails** the rule (> 1.10 on all seeds). So KdV is not grid-sensitive at this scale, and K2/K3 become no-harm checks.
* K2: ours vs fixed 9×7 is 0.996 (2/5): no rescue, and none was needed.
* K3: direction-adaptive vs quadtree is 0.998 (2/5): not met.
* **My K1 prediction was wrong.**

**What it means:**
1. **The grid barely matters on KdV.** The 63-cell fixed grid was as good as the 270-cell one and within about 12% of the
   1,080-cell paper grid. The seed-to-seed spread is larger than that: the paper grid alone ranges from 1.78e-2 to 2.79e-2.
   The earlier "2× coarser is 1.25× worse" came mostly from one bad seed (C1 seed 2001, 3.94e-2).
2. **Ours refined, but it changed nothing.** It made 48–81 splits per run (207–306 cells) with an unchanged error (0.996). KdV's
   error is spread over the whole domain rather than concentrated in a thin feature, so sampling resolution is not the bottleneck.
   Ours did no harm and used about a quarter of the paper's cells.
3. **This completes Q5.** Ours helps exactly where grid resolution matters (Burgers 1.63×, Schrödinger 1.16×). It is neutral
   wherever the grid does not matter (KdV 1.00, Allen–Cahn, the VCMS cases), and it never clearly hurt.

## Notebook 15 result: sensitivity of the untuned settings (run 20 Oct 2026, 65 runs, T4×2) — answer to Q1

One setting at a time was changed on C3q (Burgers from 6×6), seeds 2010–2014. Ratio > 1 means the **variant** is better
than the default.

| setting (default) | variant: ratio (wins/5), registered verdict | variant: ratio (wins/5), registered verdict | reading |
|---|---|---|---|
| batch size (2048) | 1024: 0.82 (1/5), **MATTERS** | 4096: **1.52 (5/5), BETTER**; every seed 1.28–1.91 | more residual points help clearly; 4096 took only 6% more wall time on T4 |
| IC/BC weight (1) | 0.3: **0.52 (0/5), MATTERS** | 3: 1.63 (3/5), unclear (seeds 0.76–3.96) | weakening the conditions hurts badly; strengthening them often helps, but not reliably |
| β_E, energy memory (0.9) | 0.8: 0.88 (3/5), unclear | 0.95: 1.22 (4/5), BETTER | consistent direction: smoother energies help |
| β_p, probability memory (0.9) | 0.8: 1.13 (4/5), BETTER | 0.95: 0.93 (1/5), insensitive | consistent direction: faster-reacting probabilities help |
| κ, neighbour weighting (1) | 0.5: 1.06 (4/5), insensitive | 2: 1.13 (4/5), BETTER | **probably noise**: κ barely changes the sampling probabilities (checked: at most ~2% of a cell's probability), and both directions came out "better" |
| η, uniform floor (0.05) | 0.02: 1.02 (2/5), insensitive | 0.10: 1.00 (3/5), insensitive | insensitive |

**My prediction ("no variant is BETTER") was wrong:** four variants passed the BETTER rule.

**How much of this is noise.** Single runs are noisy. Any change, even one that barely touches the sampler (κ), moves
individual seeds by up to ±30%. The default runs on seeds 2013 and 2014 are among C3q's worst (4.4e-3 and 5.8e-3; the
seed 2000–2004 average is 3.1e-3), so a perturbed run tends to look better on those seeds. This is why the rule says
"BETTER → confirm on fresh seeds" before any default is changed.

**What is solid:**
1. **The loss settings matter more than the sampler settings.** The batch size and the IC/BC weights produce the large,
   consistent effects. The sampler's own settings (κ, η, and to a lesser degree β_E/β_p) are within noise or moderate.
2. **The default batch is too small.** 4,096 points per step was better on every seed, 1.52× overall, for 6% more wall
   time on T4; 1,024 was worse. This is a training-protocol setting shared by every method, uniform and DREIS included.
   All our comparisons used the same batch for every method, so they remain fair, but absolute errors could be lower.
3. **IC/BC weights below 1 hurt badly** (0.52, 0/5). Above 1 is promising but inconsistent across seeds.

**Not yet known:** whether the main conclusions (coarse-start rescue, direction-adaptive gain) keep their size with a
larger batch and a stronger IC/BC weight. A follow-up would rerun C1q/C3q/D3q with batch 4096 (and possibly IC/BC
weight 3 and β_E 0.95) on fresh seeds. Rules would be fixed first, and it would take ~2–3 GPU-hours.
