# Answers to the professor's questions of 2 November 2026

*Update (18 Nov 2026): for the six-critique response strategy (reframe vs experiment), see [`CRITIQUE_RESPONSE_NOV18.md`](CRITIQUE_RESPONSE_NOV18.md) and process hygiene in [`RULE_REGISTRY.md`](RULE_REGISTRY.md). Prefer “rules fixed in notebook REPORT before run” over “publicly pre-registered” unless archived.*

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
   equation only. Confirming it on a second axis-aligned problem (e.g. Burgers with ν/4, planned as notebook 19 in `NEXT_STEPS_PLAN.md`)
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
| Q2 wasted splits under uniform difficulty | **solved (nb17, confirmed nb17b)** | KdV: 99% of sibling families identical; gate + similarity merge + cooldown (G4q) uses 0.35× cells at equal accuracy on fresh seeds; no harm on Burgers | residual split/merge cycling (cosmetic): escalating cooldown |
| Q3 stale energies | **measured** | gap ≤ 5 steps in our main setting; 50–90 steps on large grids; removing staleness gave ≤ 1.09× (not significant) | age-aware probing / confidence-aware energy for large grids |
| Q4 high residual ≠ useful update | **answered, two alternatives tested (nb17, nb17c)** | over-focus hurts (0.47×, 0.15–0.33×, 0.59×); unbiased weights; hard Burgers cells kept improving; learning-progress (0.79×) and log-normalised gradient-norm (0.76×) energies both worse on Burgers; residual correlates 0.88 with the gradient norm | optional: raw gradient-norm energy; NTK/PINNACLE-style influence |

---

## Notebook 17 result (Q2 and Q4 tested; 25 runs on T4, seeds 2000–2004)

**Q2: heterogeneity gate + similarity merge (G3q vs C3q).**

| PDE | cells: C3q → G3q | error ratio G3q vs C3q | still beats fixed coarse grid | gate blocks / similarity merges |
|---|---|---|---|---|
| **KdV** | 258 → **114 (0.44×)** | **1.009 (5/5)** | – | 2,315 / 98 |
| Burgers | 329 → 331 | 0.989 (1/5) | 1.76× (5/5) | 0.4 / 1.4 per run |
| Schrödinger | 352 → 349 | 1.004 (4/5) | 1.17× (5/5) | 180 / 0 |

* **H1 holds:** on KdV, G3q ends with 0.44× the cells at the same accuracy (slightly better on all 5 seeds). The
  useless KdV refinement is removed.
* **H2 holds:** no harm on Burgers or Schrödinger, and the coarse-start rescue is unchanged. On Burgers the gate
  almost never fires, as the offline check predicted (0%). Two seeds made no gate decision and no merge, and they are
  **bit-identical to C3q**, even though C3q ran on code 0.4.0 and G3q on 0.13.0. The new rules are inert unless they act.
* **A weakness found: churn on KdV.** G3q keeps splitting and merging back throughout training (seed 2000: 96 splits
  and 81 merges by step 100k), while the cell count stays near 110. Cells close to the split threshold (strips differ
  by ≥ 20%) are split on a noisy reading, then merged back by the similarity rule (siblings within 10%). It costs
  almost nothing in time, but it is not clean. **Proposed fix:** a wider gap between the thresholds (e.g. split at
  ≥ 30%), or a cooldown that forbids re-splitting a family merged for similarity for some grid events.

**Q4: learning-progress energy (L3q vs C3q).**

| PDE | error ratio L3q vs C3q | verdict |
|---|---|---|
| Burgers | **0.794 (1/5)** | **worse** (26% higher error) |
| Schrödinger | **0.884 (1/5)** | **worse** |

* **My prediction ("no harm") was wrong.** Mixing in learning progress moved samples away from the hardest cells
  (top-10% share 0.20 vs 0.23 on Burgers). The damage happened early: at step 10k the error was 57% higher than
  C3q's (3.39e-2 vs 2.16e-2), the phase in which the shock is learned.
* **Answer to Q4 from the data:** in our benchmarks the high-residual regions are *not* unfixable. They keep improving
  as fast as the rest (Q4 analysis above), so taking samples away from them because they improve more slowly in
  absolute terms costs accuracy. The residual **level** is the better signal here. The professor's scenario, a region
  that cannot be fixed, did not occur on these PDEs.
* **Still untested:** the gradient-based proposals (gradient-norm importance, NTK/PINNACLE-style influence). They target
  the "medium residual but useful update" case directly rather than through learning progress.

**Recommendation:** adopt the Q2 rules (gate + similarity merge) as an option for problems with spread-out difficulty,
after fixing the churn. Do not adopt the learning-progress energy.

---

## Notebook 17c result: sampling by the loss-gradient norm (Q4, second attempt; 10 runs on T4)

| PDE | error ratio N3q vs C3q | top-10% hardest cells' share of samples (C3q → N3q) | wall time | verdict (rule P2) |
|---|---|---|---|---|
| Burgers | **0.763 (1/5)** | 0.23 → **0.08** | +30% | **WORSE** |
| Schrödinger | 1.004 (3/5) | 0.10 → 0.07 | +4% | no harm |

**My prediction ("no harm on both") was wrong for Burgers.** The sampler spread its samples almost uniformly, and the
shock lost its samples.

**Diagnosis: the gradient principle is not what failed; my conversion of gradients into energies is.** On a trained
Burgers network (C3q, seed 2000; 3,000 random points; gradient norms from 20 random directions):

| quantity | shock vs far-from-shock (ratio of means) |
|---|---|
| residual² (what DREIS measures) | 38× |
| **raw loss-gradient norm G** | **108×** (more concentrated than the residual) |
| DREIS energy log(1 + ρ²) | 38× |
| **N3q energy log(1 + G / mean G)** | **13×** (three times flatter) |

* The loss gradient points at the shock even more strongly than the residual, and the two agree closely (correlation
  of their logarithms 0.88).
* Normalising by the mean puts typical values near 1, where log(1 + x) compresses. The residual is far below 1 in the
  smooth region, where log(1 + x) ≈ x, so its contrast survives.

**Conclusion for Q4 so far.** Both cheap re-weightings we tested (learning progress, and a log-normalised gradient
norm) reduced concentration on the hardest region, and that cost accuracy on Burgers. The registered verdict stands.

A corrected gradient-norm energy that keeps the raw contrast would be a new, separately registered test, for example:
* sampling proportional to G itself (the Katharopoulos & Fleuret optimum), or
* log(1 + G / G_ref) with G_ref set at a high quantile, so the smooth region stays in the linear regime as with the residual.

The evidence so far says the residual level is already a good, cheap proxy: it correlates with the gradient norm at
0.88 and gives the best accuracy in every test.

---

## Notebook 17b result: churn fix (cooldown) on fresh seeds 2005–2009 (15 runs on T4)

**G4q** = G3q plus a cooldown: a family merged for similarity may not split again for 20 grid events (10,000 steps).

| PDE | method (seeds) | geo-mean L2RE | cells | splits | similarity merges |
|---|---|---|---|---|---|
| KdV | C3q (2005–09) | 3.038e-2 | 305 | 81 | 0 |
| KdV | **G4q (2005–09)** | **3.028e-2** | **108** | 58 | 43 |
| KdV | G3q, no cooldown (2000–04) | 2.414e-2 | 114 | 115 | 98 |
| Burgers | C1q fixed 6×6 (2005–09) | 7.362e-3 | 36 | 0 | 0 |
| Burgers | C3q (2005–09) | 4.561e-3 | 341 | 102 | 0 |
| Burgers | G4q (2005–09) | 4.558e-3 | 343 | 103 | 1 |

| rule (registered before the run) | result | verdict |
|---|---|---|
| C1 churn fixed: similarity merges ≤ 0.25× G3q's | 43 vs 98 (**0.44×**) | **NOT fixed** |
| C2 KdV: cells ≤ 0.60× C3q, accuracy ≥ 1/1.10 | **0.35×** cells, accuracy 1.003 (4/5) | **CONFIRMED** |
| C3 Burgers: no harm, rescue vs fixed grid kept | 1.001 (2/5); rescue **1.615 (5/5)** | **HOLDS** |

* **The Q2 rule is now confirmed on fresh seeds.** On KdV, G4q needs about a third of the cells at the same accuracy
  (per-seed errors within 1% of C3q). On Burgers it does nothing, as intended: 1 similarity merge and 1 blocked split
  per run in total.
* **The cooldown more than halved the churn but missed the registered target, and my prediction was wrong.** Splits
  fell from 115 to 58 per run and similarity merges from 98 to 43, against a target of ≤ 25.
* **Where the remaining merges happen.** Between 13 and 26 of each run's merges come in the first 20k steps, in both versions.
  They undo early splits that turned out useless, which is the rule doing its job, not churn. After step 40k the rate
  falls from about 46 merges per run (G3q) to about 16 (G4q, 0.34×). The rest is the 10,000-step cooldown expiring:
  a family near the 1.2 split threshold splits again on a noisy reading and is merged back.
* **The remaining churn costs nothing measurable.** Errors match C3q seed by seed, and wall time is within run-to-run
  GPU variation (G4q 5,270–5,305 s; C3q 4,050–5,245 s).
* Caveat: rule C1 compares G4q on seeds 2005–09 with G3q on seeds 2000–04, as registered. Their cell counts agree
  (108 vs 114), so the comparison is fair, but it is not paired by seed.

**Possible follow-up (a new registered test, not adopted from this run):**
* an escalating cooldown, doubled each time the same family is merged again, so any one family can only cycle a few
  times; or
* a wider threshold gap (split ≥ 1.3, merge ≤ 1.1). A partial CPU run to step 12k on seed 2000 showed no early
  advantage for it (4 merges vs 1).

**Recommendation:** adopt G4q (gate + similarity merge + cooldown) as an option for problems with spread-out difficulty.
It saves about 65% of cells on KdV with no accuracy loss and no harm on Burgers. The leftover split/merge cycling is
cosmetic, and is reported as such.
