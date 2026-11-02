# Answers to the professor's questions of 2 November 2026

*Update: the Q2 and Q4 proposals are implemented (code 0.13.0) and are tested by notebook 17 (`notebooks/17_refinement_rules.ipynb`, rules H1, H2 and P1 fixed before running). The Q2 gate compares the 4 strips along each axis rather than two halves. An offline check on the trained models showed that a halves test would wrongly treat a cell with a peak in its middle as uniform: it would have blocked 52% of the hot Schrödinger cells, against 27% for the strip test and 0% on Burgers.*

The evidence comes from our 570 runs in `results/v2_all`. Three analyses are new, computed from the saved grid snapshots:
sibling-energy spread (Q2), probe gaps (Q3), and per-cell learning progress (Q4). Each answer gives what we already do,
what the data shows, and a concrete proposal with a test design.

---

## Q1. Could the splitting be direction-aware instead of always splitting in both directions?

**Already built and tested: direction-adaptive splitting** (notebooks 11–13).

* **How it works.** Between grid events, the probe scores inside each hot cell are collected in 4 strips along x and
  4 along t, reusing the existing probes, so no extra residuals are computed. The cell is halved along every axis whose
  between-strip variance is at least 25% of the stronger axis. It splits along x only, t only, or both (2×2).
  Depth is capped per axis, so the smallest cell matches the quadtree's.
* **Why we built it:** the ablation showed that the **direction matters, not the number of children**:

| split rule (Burgers, 6×6 start, 5 seeds) | error ratio vs 2×2 | cells |
|---|---|---|
| x only | 1.03 | **76** vs 361 |
| t only | **0.65** (loses the whole benefit) | 119 |
| 3×3 | 0.99 | 487 |

* **Results:**
  * **Burgers:** at the same number of cells, **9.5% more accurate** than 2×2 on 15/15 seeds (95% CI 1.08–1.12),
    confirmed on 5 fresh seeds. From 6×6 it uses about half the added cells.
  * **Schrödinger:** neutral (1.01). Its peak is localised in both x and t.
  * **KdV:** same accuracy with 38% fewer cells (160 vs 258).
* **Behaviour:** on the Burgers shock, cells split along x first (70% of early splits) until x reaches its finest level,
  then along t. The rule finds the right axis by itself.

**What is still open, and how to address it:**
1. **Diagonal features** (the VCMS moving source travels diagonally in (x, t)). Axis-aligned cuts can only follow a
   diagonal band with a staircase.
   * **Proposal:** estimate the feature's direction inside a cell from the probe points (a residual-weighted principal
     axis of the probe positions), and cut perpendicular to it.
   * **Alternative:** cut along the characteristic direction x − vt, which is known for VCMS.
   * **Test:** VCMS-FL/SD, oblique vs axis-aligned splitting, 5 seeds each.
2. **Where to cut, not only which axis.** We always halve at the midpoint. Like a k-d tree, the cut could be placed at
   the strip boundary that maximises the difference between the two halves, so one child holds most of the difficulty.
3. **Make it the default?** Our pre-registered rule kept 2×2 as the default because the gain was confirmed on one
   equation only. Confirming it on a second axis-aligned problem (e.g. Burgers with ν/4, already planned as notebook 18)
   would justify switching.

---

## Q2. When difficulty is uniform, splitting adds cells and cost without benefit. How can this be addressed?

**The concern is right, and our data shows exactly where it happens.** For each complete 2×2 family of siblings at the
end of training, we measured the spread of the four children's energies (max E / min E). A spread close to 1 means the
split separated nothing: all four children get the same sampling probability, as the parent did.

| PDE | splits made by our method | median sibling spread | families with spread < 1.2 | did refining help? |
|---|---|---|---|---|
| Burgers | 103 | **2.24** | 3% | yes, 1.63× |
| Schrödinger | 107 | 1.42 | 8% | yes, 1.16× |
| VCMS-FL / SD | 120 / 140 | 1.69 / 1.61 | 12% / 18% | no (0.94 / 1.01) |
| **KdV** | **65** | **1.01** | **99%** | **no (1.00)** |
| Allen–Cahn | **3** | 1.11 | 58% | no (1.00) |

* **Where it already works:** on Allen–Cahn, whose difficulty is spread evenly, our relative threshold
  (split only if a cell is more than 2× the average) prevented almost all splits (3 in total).
* **Where it fails:** on KdV, cells were hard enough to pass the threshold, but **99% of the splits produced four
  identical children**. These splits did not change where points were sampled. They used cells and spread the fixed
  probe budget thinner, for no gain.
* **What the waste costs:** compute is not the issue. The probe budget is fixed and grid events are rare, so wall-clock
  time was unchanged. The cost is cell count and probe dilution.

**The root cause.** Our split rule asks "is this cell hard?" The right question is "**is this cell non-uniform
inside?**" Splitting only helps if the children would get different probabilities.

**Proposed fix: an information-gain rule, using statistics we already collect.**
1. **Split only if the cell is heterogeneous.**
   * The direction-adaptive strips already give, for each cell, the variance *between* strips and the variance
     *within* strips (probe noise).
   * Their ratio is an ANOVA **F-statistic**. Split only if F exceeds a threshold, i.e. the differences inside the
     cell are larger than the probe noise.
   * A uniformly hard cell (KdV) has F ≈ 1 and is not split. A cell containing the shock has a large F and is split.
2. **Similarity merge.**
   * Merge a sibling family back if its energies stay within 20% of each other for several grid events, even if the
     cell is not cold.
   * Our current merge rule (all children below 0.5× average) never fires on KdV, because the cells are hard. The
     similarity rule would undo **99% of the KdV families**, and only 3% of the Burgers families.
3. **Global gate (optional).** Skip grid events while the energy distribution across cells is nearly flat (coefficient
   of variation below a threshold), as on Allen–Cahn.

**Expected effect:** KdV back to roughly 70 cells instead of 258 at the same accuracy; Burgers and Schrödinger
unchanged. **Test:** C3q with rules 1 + 2 on KdV, Burgers and Schrödinger, 5 seeds, rules fixed in advance. The
pass criteria are fewer cells on KdV and no loss on Burgers. It costs about half a day of code and 6–7 GPU-hours
(KdV runs are long).

---

## Q3. A child cell may not be probed again for 20–30 rounds, so the sampler uses a stale value.

**What the code already does.** An unprobed cell is not frozen.
* At every refresh its energy moves toward the average of its neighbours (DREIS's neighbour fallback, with memory
  β_E = 0.9).
* After 5 unprobed rounds 59% of the old value remains; after 20 rounds, 12%; after 30 rounds, 4%.
* So a long-unprobed cell carries a **neighbour estimate**, not its old measurement. That is better than a frozen value
  but still not a measurement.

**How often does it happen?** We simulated the probe selection (200 of the cells per refresh, chosen by probability plus
30% area-weighted exploration) with the real final sampler states. One refresh = one training step (K = 1).

| configuration | cells | typical gap between probes | worst 5% of cells | worst cell |
|---|---|---|---|---|
| paper's DREIS (E1) | 625 | 4 steps | 4 | 5 |
| **ours from 6×6 (C3q, main setting)** | 357 | **2 steps** | 4.5 | 5 |
| ours from the paper grid (E3) | 1,561 | 11 steps | **57** | 81 |
| ours from 50×50 (F3) | 3,424 | 20 steps | **49** | 91 |

* **In our main setting the scenario does not arise:** every cell is re-probed within about 5 steps.
* **On large grids it does:** 5% of cells wait 50–90 steps.
* **Children right after a split** are re-probed quickly, because a hot cell's children inherit high probability.
  The cells that wait longest are low-probability cells. They are rarely sampled anyway, so their stale value matters
  only if they *become* hard while unobserved.

**Direct experimental evidence (notebook 9).** We tested removing staleness entirely:
* probing every cell at every refresh: 1.04×, not significant;
* guaranteeing every selected cell a probe: 1.09×, 4/10 seeds, not confirmed.

Eliminating staleness gave at most a small, unconfirmed gain. At our grid sizes it is not the bottleneck.

**Proposed fix for large grids:**
1. **Age-aware probe selection.** Add a bonus for cells not probed recently, as in bandit algorithms:
   σ_r ∝ (1−ξ) p_r + ξ a_r + ζ a_r · min(age_r / T, 1). Alternatively, guarantee that any cell older than T rounds is
   probed.
2. **Confidence-aware energy** (a Kalman-filter style update).
   * Each cell keeps an uncertainty that grows with its age, and a re-probe after a long gap gets a larger weight
     than the usual 10%.
   * A new child starts with inflated uncertainty, so it is measured soon.
   * This also lets the sampler distinguish "low energy" from "unknown".
3. **Test:** E3 and F3 (large grids) with age-aware probing, 5 seeds; report the probe-gap distribution and accuracy.
   Cost: about 2 hours of code and 3 GPU-hours.

---

## Q4. A small region with a large residual may not be fixable without making errors elsewhere; a region with a medium residual might give an update that improves much of the domain.

**This is a real risk, and three of our experiments show it.** Each time the sampler concentrated too hard on the
highest-residual points, accuracy got worse:

| experiment | what concentrated | result |
|---|---|---|
| paper's formula on a refined grid (A_lit) | 92% of samples on 24% of the domain | **0.47×**; the error *away from the shock* grew **2.5×** |
| feeding the top-residual probe points into the batch | gradients dominated by a few points | **0.15–0.33×** (0/10) |
| raising α globally to sharpen the distribution | all mass onto the hardest cells | **0.59×** |

The first row is exactly the professor's mechanism: chasing the small hard region damaged the rest of the domain.

**Why our method is mostly protected.**
* **Unbiased weights.** With τ = 1, the importance weights make the *expected* gradient equal to the gradient of the
  full-domain loss. The sampler does not change what the network is asked to minimise; it changes which points
  estimate it, i.e. the variance. A hot region cannot pull the parameters in expectation.
* **Variance is the risk, and it is bounded.** Too much focus shrinks the effective batch. In the A_lit case,
  (Σw)²/Σw² was only **14%** of the batch. DREIS limits this with a log-scaled energy, a 5% uniform floor, 30%
  exploration and neighbour smoothing. Our area weighting removes the extra concentration that refinement would add.
* **The data agrees.** On Burgers, the hardest 10% of cells received 50% of the samples, and their energy fell as
  much as everywhere else (to 0.07 of its step-10k value vs 0.08 for other cells). The focus was not wasted: the hard
  region was learnable.
* **What remains unaddressed:** the residual measures *where* the error is, not *how useful* a point is for the next
  update. The professor's second case, a medium-residual region whose gradient helps many regions, is not captured.

**Proposed fixes, in order of cost:**
1. **Learning-progress energy (cheap).**
   * Use the *rate* at which a cell's energy decreases, alongside its level.
   * A cell that stays hard without improving (unfixable at the current capacity) loses weight; a cell that responds
     gains it.
   * This needs only the energy history we already store.
2. **Gradient-norm importance (moderate cost).**
   * For SGD, the sampling distribution that minimises gradient variance is proportional to each point's gradient
     norm, not its loss (Katharopoulos & Fleuret, ICML 2018, the paper DREIS takes its weights from).
   * A cheap bound uses the gradient of the last layer, computable at the probe points.
3. **Influence-based selection (expensive).**
   * Pick points by their effect on the loss over the whole domain, via the neural tangent kernel. This is the idea
     behind PINNACLE (Lau et al., ICLR 2024).
   * It captures "updates that improve many regions" directly, at a higher cost.
4. **Test:** variants 1 and 2 against the current residual energy on Burgers and Schrödinger from 6×6, 5 seeds,
   rules fixed in advance. About 1 day of code and 3–4 GPU-hours.

---

## Summary

| question | status | evidence | next step |
|---|---|---|---|
| Q1 direction-aware splitting | **done** | +9.5% at equal cells on Burgers (15/15); KdV 38% fewer cells | oblique splits for diagonal features; confirm on a second PDE |
| Q2 wasted splits under uniform difficulty | **diagnosed** | KdV: 99% of sibling families identical; Allen–Cahn: already prevented | split only if heterogeneous (F-test); merge similar siblings |
| Q3 stale energies | **measured** | gap ≤ 5 steps in our main setting; 50–90 steps on large grids; removing staleness gave ≤ 1.09× (not significant) | age-aware probing / confidence-aware energy for large grids |
| Q4 high residual ≠ useful update | **partly protected** | over-focus hurts (0.47×, 0.15–0.33×, 0.59×); unbiased weights; hard Burgers cells kept improving | learning-progress energy; gradient-norm or NTK-based importance |
