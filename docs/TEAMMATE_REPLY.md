# Reply to the internal review (Issues 5 and 6)

Thank you for the careful reading. Below is what we changed and what we measured. Every number here comes from
files in the repository (`paper_final/scripts/profile/*.json`, `results/v2_all`, `docs/COSTS.md`).

## Issue 5: does DG-DREIS beat established adaptive samplers (RAD, h-adaptive) when all are tuned comparably?

**Short answer: we do not know, and the paper does not claim it.**

What we did run (seeds 2000–2004, main paper, "Other samplers"):
- We ran RAD and h-adaptive collocation (starting from our 6×6 grid) inside our protocol: the same 4×128 tanh network,
  Adam for a fixed 40k steps on Burgers (60k on Schrödinger), a residual batch of 2048, and initial and boundary
  conditions as loss terms.
- Both lost to uniform sampling: 6–9× worse with their published settings, and 1.2–6.5× worse with a fresh batch every
  step. At most 1 of 15 seeds was better than uniform.
- Fixed Hammersley points were 8–11× worse than uniform on both Burgers problems, as in Wu et al. They matched DG-DREIS
  on Schrödinger.

This shows our protocol is unfavourable to those methods. It does not show that DG-DREIS beats them. They were designed
and tuned with exact boundary constraints, L-BFGS and a stopping tolerance.

The tuning was not comparable either:
- RAD and h-adaptive got their published settings plus one variant (a fresh batch every step).
- DG-DREIS uses the DREIS settings unchanged, plus two parameters (α = τ = 1) chosen once on a held-out seed by the
  held-out residual.
- Neither side was given a matched tuning budget.

A fair comparison needs three things:
- each method under its own protocol, or all of them under one protocol, with the same tuning budget;
- the rule fixed and registered before the runs;
- 10 or more seeds.

That is a new study, so the Limitations section states it as open: "No comparison with RAD or h-adaptive collocation is
claimed; comparisons under their own protocols … remain open."

The contribution we claim is narrower and is tested:
- Area weighting makes a dynamic grid measure-consistent. Without it the error is 2.54× worse (15 seeds,
  CI 2.19–2.95).
- Starting from a coarse 6×6 grid, DG-DREIS recovers most of what fixed DREIS loses on that grid:
  - Burgers: 1.63× better than fixed DREIS on the same grid, on all 15 seeds. That matches the tuned 625-cell grid
    (0.97, CI 0.79–1.19).
  - Schrödinger: 1.17×, 10/10. But there the coarse grid costs fixed DREIS only 1.07× over ten seeds.
  - Sharper shock: partial, 1.18×.
- So one run from a coarse grid matches a DREIS grid search over about 3.4 grids on Burgers. On Schrödinger the gain
  over a search is small (1.05–1.07×, and the confidence intervals include 1).
- None of this is a claim against RAD or h-adaptive collocation.

If the team wants the head-to-head, we would write and register its rules first, then run it on Kaggle.

## Issue 6: the computational advantage needs direct measurement

**Why a new measurement was needed.** The Kaggle T4 clocks vary more between GPU sessions than between methods. For
example, DREIS 25×25 took anywhere from 680 to 1,250 s over 15 runs. So we timed one full run per method (Burgers,
seed 2000, 40k steps) on one machine (CPU, 4 threads), one after another, using the unmodified trainer with timers
around each component. The script is `paper_final/scripts/profile_costs.py`.

**Results.** Component times are given as shares of each run's own clock. The machine's load drifted between runs: the
training step does identical work in every method, yet it took 55–85 ms per step. So the totals do not rank the methods,
but the shares are stable.

| method | probing | batch draw | grid events, whole run (s) | of which adjacency (s) | rebuilds | peak memory |
|---|---|---|---|---|---|---|
| uniform | 0% | 0.16% | 0.04 | 0.000 | 0 | 467 MB |
| DREIS 25×25 | 18.2% | 0.95% | 0.09 | 0.024 | 1 | 478 MB |
| DREIS 6×6 | 18.0% | 0.81% | 0.08 | 0.000 | 1 | 476 MB |
| DG-DREIS from 6×6 | 17.9% | 0.80% | 0.46 | 0.080 | 23 | 481 MB |
| direction-adaptive from 6×6 | 18.8% | 0.94% | 0.60 | 0.039 | 49 | 483 MB |

Your points one by one:

1. **Total wall-clock time.** On Kaggle T4, over 5–15 runs each:
   - uniform: 829 s
   - DREIS 25×25: 1,058 s
   - DREIS 6×6: 1,139 s
   - DG-DREIS: 1,103 s
   - direction-adaptive: 1,185 s

   The ranges overlap: 680–1,265 s for the regional methods.
2. **Time spent probing residuals.** This is the only real overhead of a regional sampler: 18–19% of the clock, the
   same for DREIS and DG-DREIS. Every regional method evaluates 1,500 probe residuals per step. This is a CPU figure.
   On a GPU the share will differ, and our T4 clocks are too noisy to isolate it.
3. **Grid rebuild and adjacency time.** All grid events of a run, up to 49 rebuilds, took at most 0.6 s, which is
   0.02% of the clock or less. The adjacency took at most 0.08 s of that. The grid code runs in NumPy on the CPU on
   Kaggle as well, so these absolute times carry over. In 4-D, the new lattice lookup builds the adjacency for 7,500
   cells in 0.07 s; the all-pairs search took 13 s.
4. **Memory.** Peak memory is 467–483 MB for every method, including the 131,072-point pool.
5. **Total residual evaluations per run.**
   - Every method: 81.9M training residuals and 0.33M held-out residuals.
   - Regional methods also evaluate 60M probe residuals.
   - From the trainer's counters, on Burgers: RAD 2.5M and h-adaptive 5.1M resampling residuals with their
     published settings, and 52.3M each with a fresh batch every step.
6. **Cost of selecting the best configuration by held-out residual.**
   - Selection itself costs no extra residuals. Every method computes the held-out residual during training
     (4,096 points every 500 steps, 0.2% of the clock).
   - The real cost of a grid search is the number of training runs. One DG-DREIS run from the coarse grid matches a
     DREIS search over about 3.4 grids on Burgers (3.3 on Schrödinger).
   - Since every regional method costs about the same per run (point 2), that is about 3.4× the training time. At the
     mean T4 clocks: 3.4 × 1,058 = 3,596 s against 1,103 s.
   - This analysis is post hoc, and the paper labels it so.

**What changed:**
- **Paper:** the sentence "negligible next to training; run-time differences … below those between GPU sessions" is
  replaced by the measured numbers. Probing takes 18–19% of each regional run, and grid events take at most 0.6 s in
  total (≤ 0.02%). The length is the same.
- **Supplement:** a new section, "Cost of each component (post hoc)", with both tables
  (`paper_final/supplement_costs.tex`).
- **Rule ledger:** a new post hoc entry for the cost profile. There are now 17 post hoc items.

**What is not measured:** the GPU breakdown. If needed, the same profiler can run on Kaggle (one session, about 1.5 h
for five runs) to give GPU shares from a single session.
