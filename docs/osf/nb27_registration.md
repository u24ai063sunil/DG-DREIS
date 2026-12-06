# Pre-registration: DG-DREIS on (x, y, t) problems (notebook 27)

> **Not submitted.** This text was prepared for OSF but never registered (decision of 7 Dec 2026). The same rules were committed and pushed in e4b91bc before any run; see `docs/RULE_REGISTRY.md`.

Registered before any of the runs below were started (including the selection pilot).

## Study
DG-DREIS refines the region grid of DREIS (regional importance sampling for physics-informed neural networks). All
earlier benchmarks were 1-D in space plus time, or 2-D steady. This study tests a problem with two space dimensions
and time, comparing octree refinement (each split adds 2^3 - 1 = 7 cells) with direction-adaptive refinement (halve
only the axes along which the residual varies), against fixed DREIS grids and uniform sampling.

## Design
- Domain [0, 1]^3 in (x, y, t). Network 4x128 tanh, Adam 1e-3 -> 1e-5 (exponential), 20k steps, batch 2048, 512
  initial and 512 boundary points (Dirichlet data from the exact solution), candidate pool of 2^18 uniform points.
- Metric: relative L2 error against the exact solution on a 41x41x21 grid, median over the last 20% of training.
  Paired by seed; ratio = geometric mean of per-seed error ratios (> 1: first-named better), 95% t-interval on
  log-ratios. "Better" = ratio > 1.10 with at least 4 of 5 seeds.
- Candidate problems, exact solutions:
  - 2-D coupled viscous Burgers, u = 3/4 - 1/(4(1 + exp(R(-4x + 4y - t)/32))), v = 3/2 - u, R = 400 and R = 1000;
  - heat equation u_t = 0.01 (u_xx + u_yy) + f with u = exp(-|z - c(t)|^2 / 0.05^2),
    c(t) = (0.5, 0.5) + 0.25 (cos 2 pi t, sin 2 pi t).

## Rules and predictions (verbatim from the code, printed by the notebook before training)

```
# Notebook 27 rules (fixed and registered publicly before any run; ratio > 1 = first-named better)
Professor's review of 6 Dec: all benchmarks are 1-D in space; higher-dimensional scalability is untested. New: a
d-dimensional grid (GridND) and sampler; problems on (x, y, t) in [0, 1]^3, 20k steps, pool 2^18, otherwise the
protocol of every other run (code 0.21.0). Methods: T0 uniform; T1 fixed DREIS on a fine 12^3 grid (1,728 cells, the
paper's formulas); T1c fixed DREIS on a coarse 3^3 grid (4x coarser per axis, as 25x25 -> 6x6); T3o ours from 3^3 with
octree splits (2x2x2: +7 cells per split); T3k ours from 3^3 with direction-adaptive splits (halve only the axes along
which the residual varies: +1 to +7 cells). Our cap is the fine grid's 1,728 cells; depth <= 3 per axis.
Candidates: 2-D Burgers with an exact sharp planar front, R = 400 and R = 1000 (front width about 32/R: 0.08 and 0.03;
burgers2d_R400, burgers2d_R1000), and a heat equation with a Gaussian peak (sigma = 0.05) moving on a circle
(heatpeak_s0.05).
Step 1, selection pilot (seed 1999 only, never used in the comparison): T1 and T1c on each candidate. A candidate
passes if T1 beats T1c by >= 1.3x and T1 reaches L2RE < 0.1. The passing candidate with the largest T1c/T1 ratio is
used. If none passes, the trained candidate (T1 L2RE < 0.1) with the largest ratio is used and H2-H3 become no-harm
checks (>= 1/1.10); if no candidate trains, step 2 is not run.
Step 2 (seeds 2000-2004, 25 runs): T0, T1, T1c, T3o, T3k on the selected problem.
H1 resolution matters: T1 vs T1c > 1.10 with >= 4/5 (else H2-H3 become no-harm checks).
H2 rescue with octree splits: T3o vs T1c > 1.10 with >= 4/5.
H3 rescue with direction-adaptive splits: T3k vs T1c > 1.10 with >= 4/5.
H4 the 2^d cost: T3k ends with <= 0.75x the cells of T3o (mean over seeds) and T3k vs T3o >= 1/1.10.
H5 ours matches the fine grid: T3o vs T1 >= 1/1.10 and T3k vs T1 >= 1/1.10 (each reported separately).
Reported (no rule): T1 vs T0 (DREIS vs uniform); training time per run of every method; cells; axes halved per split.
Predictions: a Burgers candidate is selected; H1, H2, H3 hold; H4 holds (the front y = x + t/4 varies mostly in x and
y, so most adaptive splits halve 2 axes, not 3); H5 holds for T3k, uncertain for T3o; ours costs < 15% more time per
run than fixed DREIS.
```

## Analysis plan
The selection and all verdicts are computed automatically by `nb27_select` and `nb27_report`. Every outcome is reported,
including failed rules and wrong predictions.
