# Pre-registration: DG-DREIS, Sharp Burgers rescue on fresh seeds (notebook 26)

> **Not submitted.** This text was prepared for OSF but never registered (decision of 7 Dec 2026). The same rules were committed and pushed in e4b91bc before any run; see `docs/RULE_REGISTRY.md`.

Registered before any of the runs below were started.

## Study
DG-DREIS is a dynamic-grid extension of DREIS (regional importance sampling for physics-informed neural networks).
An earlier experiment (seeds 2000-2004) found that DG-DREIS started from a coarse 6x6 grid reduces the error of fixed
DREIS on the same grid by 1.865x on Burgers' equation with viscosity 0.005/pi (4 of 5 seeds; 95% CI 1.03-3.38).
This registration fixes the rules for a confirmatory replication on 10 fresh seeds that were never used before.

## Design
- Problem: viscous Burgers, u_t + u u_x = nu u_xx, nu = 0.005/pi, x in [-1, 1], t in [0, 1], u(x,0) = -sin(pi x),
  exact Cole-Hopf reference.
- Methods (identical to the earlier experiment): E1 = fixed DREIS on a 25x25 grid; C1q = fixed DREIS on a 6x6 grid;
  C3q = DG-DREIS started from 6x6.
- Seeds 2015-2024 (10), 30 runs. Network 4x128 tanh, Adam 1e-3 -> 1e-5, 40k steps, batch 2048.
- Metric: relative L2 error, median over the last 20% of training. Comparisons are paired by seed; ratio = geometric
  mean of per-seed error ratios (> 1 means the first-named method is better), 95% t-interval on log-ratios.

## Rules and predictions (verbatim from the code, printed by the notebook before training)

```
# Notebook 26 rules (fixed and registered publicly before any run; ratio > 1 = first-named better)
Professor's review of 6 Dec: many results rest on five seeds. The weakest headline result is the Sharp Burgers rescue
(Burgers with nu = 0.005/pi, start 6x6): on seeds 2000-2004 ours from 6x6 (C3q) beat fixed DREIS on the same 6x6 grid
(C1q) by 1.865x (4/5, 95% CI 1.03-3.38); fixed DREIS on the paper grid 25x25 (E1) vs C1q was 1.789x (4/5, CI 0.81-3.97);
C3q vs E1 1.042 (2/5). New runs: E1, C1q, C3q on 10 fresh seeds 2015-2024, never used in any earlier run (30 runs).
Same protocol, settings and code paths as notebook 19 (code 0.20.0). The verdicts use the fresh seeds only; the
original verdicts stay as recorded.
RC1 resolution matters: E1 vs C1q > 1.10 with >= 8/10.
RC2 rescue confirmed (primary): C3q vs C1q > 1.10 with >= 8/10.
RC3 ours matches the paper grid: C3q vs E1 >= 1/1.10 (geometric mean over the 10 seeds).
Reported (no rule): ratios with 95% CIs on the fresh seeds and pooled over all 15 seeds; cells of C3q.
Predictions: RC1 and RC2 hold; RC3 holds (uncertain: the 5-seed CI was 0.63-1.72); the fresh-seed rescue ratio is
lower than 1.865 (regression to the mean) but its CI excludes 1.
```

## Analysis plan
Verdicts are computed automatically by `nb26_report` from the fresh seeds only. The original 5-seed verdicts are not
revised. Fresh-seed and pooled 15-seed estimates are both reported, whatever the outcome.
