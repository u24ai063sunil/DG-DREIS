# Pre-registration: DG-DREIS on a 3-D problem where the grid limits accuracy (notebook 28)

Registered before any of the runs below were started (including the selection pilot). Code version 0.22.0; the rules
below are printed verbatim by the notebook before training.

## Study
DG-DREIS refines the region grid of DREIS (regional importance sampling for physics-informed neural networks, PINNs).
Its rescue of a coarse starting grid has been shown on problems in one space dimension plus time. An earlier 3-D test
(notebook 27) found no problem where the grid mattered. This study first selects, by a fixed pilot rule, an
(x, y, t) problem on which a fine fixed grid clearly beats a coarse one, and then tests whether DG-DREIS started from
the coarse grid recovers the fine grid's accuracy, with octree and with direction-adaptive refinement.

## Design
- Domain [-1, 1]^2 x [0, 1] in (x, y, t). Network 4 x 128 tanh, Adam 1e-3 decaying exponentially to 1e-5, 40k steps,
  batch 2048, 512 initial and 512 boundary points, candidate pool of 2^20 uniform points (at least 64 points in the
  smallest cell the method can create).
- Metric: relative L2 error against the exact Cole-Hopf solution on a 129 x 129 x 26 grid, median over the last 20% of
  training. Paired by seed; ratio = geometric mean of per-seed error ratios (> 1: first-named better), with a 95%
  t-interval on log-ratios. "Better" = ratio > 1.10 with at least 8 of 10 seeds; "non-inferior" = ratio >= 1/1.10.
- Candidate problems (a Burgers shock that forms inside the domain from a smooth initial condition), see the rules.

## Rules and predictions (verbatim from the code)

```
# Notebook 28 rules (fixed and committed before any run; ratio > 1 = first-named better)
Professor's review of 7 Dec: "add at least one higher-dimensional problem where the grid really does limit accuracy
(chosen by first showing coarse and fine fixed grids differ clearly)". In notebook 27 no candidate was grid-sensitive:
the front was given by the initial and boundary data and every sampler reached 5e-4. New candidates: a Burgers shock
that forms inside the domain from a smooth start, on (x, y, t) in [-1, 1]^2 x [0, 1], with exact Cole-Hopf references:
  shock3d_x          u_t + u u_x = nu (u_xx + u_yy), u0 = -sin(pi x), nu = 0.01/pi; shock on the plane x = 0
                     (faces x = +-1: u = 0; faces y = +-1: u_y = 0, so no shock data on the boundary);
  shock3d_diag       u_t + u (u_x + u_y) = 2 nu (u_xx + u_yy), u0 = -sin(pi (x + y)/2), nu = 0.01/pi; the same shock on
                     the oblique plane x + y = 0 (Dirichlet data on the side faces);
  shock3d_diag_sharp as shock3d_diag with nu = 0.005/pi (the 1-D sharper shock).
40k steps, pool 2^20 (>= 64 points in the smallest cell ours can make; here 256), otherwise the protocol of every run
(code 0.22.0). Methods: V0 uniform; V1 fixed DREIS on a fine 16^3 grid (4,096 cells, the paper's formulas); V1c fixed
DREIS on a coarse 4^3 grid (4x coarser per axis, as 25x25 -> 6x6); V3o ours from 4^3 with octree splits; V3k ours from
4^3 with direction-adaptive splits. Our cap is the fine grid's 4,096 cells; depth <= 2 per axis (finest cells = V1's).

Step 1, selection pilot (seeds 1998 and 1999, never used in the comparison): V1 and V1c on each candidate. A candidate
passes if, on both seeds, V1 reaches L2RE < 0.1 and beats V1c by >= 1.3x. The passing candidate with the largest
geometric-mean V1c/V1 ratio is used. If none passes, step 2 is not run and the result is reported as is.
Step 2 (seeds 2000-2009, 50 runs): V0, V1, V1c, V3o, V3k on the selected problem. Better = ratio > 1.10 with >= 8/10
wins; non-inferior = ratio >= 1/1.10. Every ratio is reported with its 95% CI.
H1 the grid matters on fresh seeds: V1 vs V1c better (else H2-H3 become no-harm checks).
H2 rescue with octree splits: V3o vs V1c better.
H3 rescue with direction-adaptive splits (primary): V3k vs V1c better.
H4 the 2^d cost: V3k ends with <= 0.75x the cells of V3o (mean over seeds) and V3k vs V3o non-inferior.
H5 ours matches the fine grid: V3o vs V1 and V3k vs V1 non-inferior (each reported separately).
Reported (no rule): V1 vs V0 (DREIS vs uniform); training time per run; cells; axes halved per split; points per
smallest cell.
Predictions: at least one candidate passes (1-D Burgers: 25x25 vs 6x6 1.68x); H1, H2, H3 hold; H4 holds (the shock is
nearly stationary in t after it forms, so adaptive splits halve x only (shock3d_x) or x and y (diag), rarely t); H5
holds for V3k, uncertain for V3o; ours costs <= 15% more time per run than fixed DREIS on the fine grid.
```

## Analysis plan
The selection (`nb28_select`) and all verdicts (`nb28_report`) are computed automatically. Every outcome is reported,
including failed rules and wrong predictions. Effect sizes with 95% confidence intervals are the primary result; the
thresholds label them.
