# Pre-registration: DG-DREIS claims extended to 10-15 seeds (notebook 29)

Registered before any of the runs below were started. Code version 0.22.0; the rules below are printed verbatim by the
notebook before training.

## Study
Three claims in the abstract of the DG-DREIS paper rest on 5 seeds: (1) without area weighting the method is worse
than no refinement; (2) on Schrodinger it matches the hand-tuned grid; (3) over eight shifted and stretched starting
grids it is 1.17x more accurate than fixed DREIS. This study re-runs the same configurations on new seeds so that each
rests on 10-15 seeds. Part of the data for (3) existed before these rules were written; this is disclosed in the
rules.

## Design
Same protocol as the original experiments (1-D Burgers and Schrodinger in space plus time; network 4 x 128 tanh, Adam,
batch 2048; 40k steps on Burgers, 60k on Schrodinger). Metric: relative L2 error against the reference, median over
the last 20% of training; paired by seed; geometric-mean ratio with a 95% t-interval on log-ratios.

## Rules and predictions (verbatim from the code)

```
# Notebook 29 rules (fixed and committed before any run; ratio > 1 = first-named better)
Professor's review of 7 Dec: "bring every claim in the abstract and conclusion up to at least 10-15 seeds". Three
abstract claims rest on 5 seeds. Existing configurations and code paths only (code 0.22.0); 65 new runs.
Verdicts use the new seeds only; the earlier verdicts stay as recorded; pooled estimates with 95% CIs are reported.
Q1 area weighting (Burgers; the ablation used seeds 2010-2014, now A_lit on 2000-2009; C3q, C1q exist):
   Q1a ours vs ours without area weighting: C3q vs A_lit > 1.10 with >= 8/10 (5 seeds: 2.14x, 5/5).
   Q1b no refinement beats ours without area weighting: C1q vs A_lit > 1.10 with >= 8/10 (5 seeds: 1.43x, 5/5).
Q2 ours matches the tuned grid on Schrodinger (E1 on 2005-2009; C3q exists): C3q vs E1 >= 1/1.10 on the 5 new seeds
   (5 seeds: 1.02, 3/5, CI 0.91-1.15); the 10-seed estimate with CI is the reported effect.
Q3 shifted and stretched starting grids (Burgers; notebook 21 rules GF1-GF5 re-evaluated on the new seeds 2005-2009;
   the 6x6, 12x12 and 25x25 grids already have these seeds):
   Q3a (primary; GF3) grid chosen at random: ours vs fixed > 1.10 with >= 4/5 (5 seeds: 1.17x, 5/5).
   Q3b never worse: ours vs fixed >= 1/1.10 on every one of the 8 grids, 10 seeds pooled (5 seeds: lowest 0.999).
   GF1, GF2, GF4, GF5 are recomputed on 2005-2009 and on 2000-2009 and reported (no new rule).
Known before these rules were written (disclosed): the unshifted 6x6, 12x12 and 25x25 grids already have seeds
2005-2009 for both methods; there ours vs fixed is 1.61, 1.27 and 0.89 (10 seeds: 1.70, 1.28, 0.94 with 4/10 wins).
So the abstract's "never worse on any grid" no longer holds as stated over 10 seeds and will be rephrased whatever
Q3b gives; Q3a and Q3b depend on these known values and on the 5 new grids, and only the new grids are unseen.
Predictions: Q1a, Q1b, Q2, Q3a hold; the Q3a ratio is lower than 1.17 (regression to the mean); Q3b holds (the known
25x25 value 0.94 is inside the margin); GF2 fails again (ours is not less grid-sensitive).
```

## Analysis plan
All verdicts are computed automatically by `nb29_report`. Every outcome is reported, including failed rules and wrong
predictions. Effect sizes with 95% confidence intervals are the primary result; the thresholds label them.
