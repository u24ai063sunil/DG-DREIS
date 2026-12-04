# Professor's suggestions of 2 Dec 2026: response and evidence

Four suggestions on the paper version before notebooks 19–20. Step A (no new GPU runs) is done here; steps B–D need
Kaggle notebooks 21–23 (plan at the end).

| # | Suggestion | Status |
|---|---|---|
| 1 | Split by highest benefit (within-cell variation), not hottest first; compare with the true best split on a frozen network | Oracle study done (below); GPU test in nb 23 |
| 2 | On ~3000-cell grids many cells are rarely probed; add a staleness bonus | Staleness measured (below); bonus test in nb 23 |
| 3 | Our win is "no grid search"; measure it (equal GPU hours, error vs time, many grid shapes); fix the negative "what we claim" | Equal-budget and error-vs-time done and in the paper; shifted/stretched grids in nb 21 |
| 4 | More baselines: quasi-random fixed points, RAD, h-adaptive collocation | Done: nb 22, 22b, 24 (RAD and h-adaptive lose to uniform in our protocol; nothing claimed against them) |

---

## 3. Cost of finding a grid (done; paper Fig. `fig:budget`, Section VI-B)

Script: `paper_final/scripts/make_fig_budget.py`. **Post hoc reanalysis of existing runs, not covered by a rule fixed
before the runs; the paper says so.**

Wall time per run is the same for every grid size (Burgers ~1,100–1,270 s from 36 to 10,000 cells), so GPU time =
number of runs. A DREIS user trains on k of the fixed grids (Burgers 6², 12², 25², 50², 100²; Schrödinger four grids)
and keeps the run with the lowest held-out residual (the reference is unknown). A DG-DREIS user does the same over its
four starting grids. Averaged over every subset of k grids, paired seeds:

| runs k | Burgers DREIS search | Burgers ours | DREIS/ours (CI, wins) | Schrödinger DREIS/ours (wins) |
|---|---|---|---|---|
| 1 | 4.66e-3 | 3.95e-3 | **1.18** [1.09, 1.28] 9/10 | 1.05 (4/5) |
| 2 | 4.04e-3 | 3.59e-3 | 1.13 [0.93, 1.36] 7/10 | 1.07 (4/5) |
| 3 | 3.81e-3 | 3.48e-3 | 1.09 [0.86, 1.39] 7/10 | 1.06 (4/5) |
| 4 | 3.64e-3 | 3.38e-3 | 1.08 [0.82, 1.42] 4/10 | 1.06 (4/5) |
| 5 | 3.52e-3 | — (4 starts) | 1.04 [0.78, 1.40] 4/10 | — |

- The held-out residual picks the truly best fixed grid on only 6/10 Burgers and 3/5 Schrödinger seeds, even with all
  grids tried.
- One run of ours from the coarse start matches a DREIS search over **about 3.4 grids (Burgers) and 3.3 (Schrödinger)**.
- Error vs time (Fig. `fig:budget`b): from 6×6, ours follows the error curve of the tuned 25×25 grid throughout
  training. Steps to reach 1.1× the tuned grid's final error: median 27k (ours, 9/15 seeds reach it) vs 34k (tuned
  grid, 11/15); fixed 6×6 reaches it on 3/15. The saving is the search, not faster training.

Paper changes: "Scope of claims" replaced by "What DG-DREIS buys" (leads with "one run replaces a grid search", ends
with "as accurate as a tuned grid but not more"); abstract sentence; new paragraph + Fig. `fig:budget` in Section VI-B;
Discussion opening.

## 2. Probe staleness (measured; bonus to test)

Script: `scripts/probe_staleness.py`. Each step probes 200 leaves, drawn without replacement ∝ 0.7 p + 0.3 area.
Expected steps between probes, from the saved grid snapshots at step 20k (5 seeds):

| Burgers | leaves | median gap | leaves with gap > 10 / > 100 steps | sampling mass in those leaves (>10 / >100) |
|---|---|---|---|---|
| ours, 6×6 start (C3q) | 314 | 1.6 | 0% / 0% | 0% / 0% |
| fixed 25×25 (E1) | 625 | 4.0 | 0% / 0% | 0% / 0% |
| fixed 50×50 (E4) | 2,500 | 18.7 | 83% / 0% | 42% / 0% |
| ours, 50×50 start (F3) | 3,320 | 20.1 | 92% / 0% | 70% / 0% |
| fixed 100×100 (F1) | 10,000 | 76.4 | 98% / 8% | 75% / 3% |

Schrödinger is the same (fine start: 94% of leaves, 86% of mass with gap > 10). An unprobed leaf's energy moves 10%
toward its neighbours' mean per step, so after 10–20 unprobed steps it is mostly neighbour-derived.

- The professor is right for grids of a few thousand cells: most leaves' energy is neighbour-derived there.
- It does not apply to the recommended coarse start (≈300 leaves, every leaf probed every ~2 steps).
- DREIS's area term (ξ = 0.3) already caps the worst gaps: only 100×100 has leaves waiting > 100 steps.
- Plausible link (untested): over-fine fixed grids lose 11–14% against 25×25; a staleness bonus might recover some of it,
  for fixed DREIS as well as for ours.

## 1. Benefit-first splitting: oracle study on frozen networks (done; GPU test in nb 23)

Script: `scripts/oracle_split.py`. **True benefit** of splitting leaf c (MISER-style): with the pointwise loss f = r²
and the best per-leaf sampling density, the variance of the loss estimate is (Σ_c A_c √mean_c f²)² − I², so a split
lowers the sum by B_c = A_c √mean_c f² − Σ_children A_ch √mean_ch f² ≥ 0. Computed from 4,096 uniform points per leaf on
the final network of each DG-DREIS run (6×6 start, C3q) with its final grid. Only leaves that can still split
(depth < 3) are ranked. "Captured" = oracle benefit of the top q leaves by a score ÷ oracle benefit of the best q
leaves.

| captured at top 10% / top 25% (Spearman) | Burgers, 15 seeds | Sharp Burgers, 5 | Schrödinger, 10 |
|---|---|---|---|
| random | 0.14 / 0.29 | 0.12 / 0.27 | 0.14 / 0.29 |
| **energy, hottest first (current rule)** | 0.16 / 0.45 (0.11) | 0.18 / 0.41 (0.07) | 0.36 / 0.58 (−0.41) |
| exact energy (no probe noise) | 0.35 / 0.72 (0.34) | 0.37 / 0.83 (0.34) | 0.49 / 0.76 (0.33) |
| heterogeneity gate statistic (nb 17) | 0.12 / 0.39 (0.33) | 0.33 / 0.45 (0.36) | 0.15 / 0.41 (0.36) |
| **benefit estimated from the probes the sampler already collects** | **1.00 / 1.00 (0.99)** | **1.00 / 1.00 (0.99)** | **1.00 / 1.00 (0.99)** |
| leaf's variance term A √mean f² alone | 0.96 / 0.98 (0.83) | 0.99 / 0.98 (0.82) | 0.97 / 0.98 (0.90) |

The probe estimate uses independent points, as many per leaf as the sampler collects between two grid events
(median ≈ 2,500 per splittable leaf on Burgers, ≈ 8,500 on Schrödinger), so it is implementable without extra
residual evaluations: accumulate Σ f² per quadrant and per half of each leaf.

**Direction.** Among the top-25% benefit leaves, the oracle's best split per added cell is a halving in 96–100% of
cases (x 57–64%, t 32–43%), never 2×2, and it gives ≈ 2.2× the benefit per added cell of a 2×2 split. Our
direction rule (between-strip variance of log(1 + r²)) agrees with the oracle on only 41–52% of these leaves. This may
explain why direction-adaptive splitting gave only ~5–10% and failed on Sharp Burgers (B4): it often picks the wrong
axis.

**Answer to the professor.** Hottest-first ranks splittable leaves barely better than random by this criterion, and
the professor's "highest benefit first" can be computed from data the sampler already has, nearly exactly.

**Caveats.**
- Frozen *final* networks; a mid-training check (CPU checkpoint at 5k–10k steps) is below.
- The benefit is variance reduction of the loss estimate. Whether that improves PINN accuracy is not shown here:
  it needs the GPU test (nb 23: benefit-ranked split + benefit-chosen direction vs C3q / D3q).
- Our density is tempered (α on log energy), not the variance-optimal one, so B is the right target only if we
  also accept that objective.

**Mid-training check (CPU run, Burgers C3q seed 2000; checkpoints copied during training).**

| step | leaves | energy (current) captured top 10% / 25% (Spearman) | probe benefit | direction rule agrees |
|---|---|---|---|---|
| 5,000 (first grid decision) | 36 | 0.62 / 0.85 (0.90) | 1.00 / 1.00 (1.00) | 67% |
| 10,000 | 258 | 0.79 / 0.89 (0.29) | 1.00 / 1.00 (0.99) | 65% |
| 15,000 | 327 | 0.44 / 0.65 (0.07) | 1.00 / 1.00 (0.99) | 45% |
| 20,000 | 342 | 0.34 / 0.67 (0.03) | 1.00 / 1.00 (0.99) | 41% |
| 40,000 (final, 15 seeds) | 344 | 0.16 / 0.45 (0.11) | 1.00 / 1.00 (0.99) | 41% |

(random: 0.12–0.22 / 0.27–0.30.) Hottest-first is a good proxy for benefit while the grid is coarse (up to ~10k
steps, when most splits happen) and degrades as the grid refines; from ~15k steps it picks leaves only somewhat
better than random. The direction rule follows the same path (67% → 41% agreement). The probe-estimated benefit
stays ≈ exact throughout. One seed, CPU run (not bit-identical to the GPU run), so the step-by-step numbers are
indicative.

---

## Step D: notebook 23 (done 4 Dec; paper §"Refining the split rule and the sampling signal")

**Point 1:** benefit-ranked splitting at equal cells: Burgers 1.061 (4/5), Sharp 0.983, Schrödinger 1.027 (5/5); the
rule for "better" (> 1.10) held on no PDE, no harm anywhere. It halves 99% of the time, more along t than x, and is no
more accurate than direction-adaptive splitting with about half the cells (0.96–1.02). **Point 2:** the staleness bonus
changed the error by 0.96–1.03 on five fine-grid pairs (no rule met, no harm). Answer to the professor: both ideas are
sound on paper (the oracle shows hottest-first is a weak ranking late in training, and fine grids do have stale cells),
but neither limits accuracy in our tests: most splits happen early, when hottest-first is already a good proxy, and the
stale cells carry little sampling mass.

 (done 3 Dec; paper `tab:family`)

**Result (5 seeds, 8 starting grids, rules fixed before the run):** on a randomly chosen grid ours is 1.17× more
accurate than fixed DREIS (5/5, CI 1.15–1.18) and never worse on any grid; a DREIS search must try 3 grids to match
one run of ours (confirms step A's 3.4 on new grids). But ours is **not less grid-sensitive**: spread 1.60× vs
1.55× (GF2 failed), worst-grid gain 1.09× (GF4 failed, rule 1.20). Shifting the 6×6 grid made ours 34% worse (0/5).
Post hoc: grid differences are near the seed noise for both methods (F 1.9 / 1.6, p > 0.05); ours hit the cell
cap only on the stretched grids, where it gained least. Answer to the professor: report average (1.17×), worst
(1.09×) and spread (no reduction) exactly as he asked; the "no grid search" saving stands, "insensitive to the
grid" does not.

### Build notes

Code 0.16.0: `Grid(..., shift=(sx, st))` moves grid lines by a fraction of a cell (half-width cells at the domain
edges); config `grid_shift_x/t`; experiments `G6s_1/3, G12s_1/3, G25s_1/3, G16x8_1/3, G8x16_1/3`; rules GF1–GF5 in
`RULE_REGISTRY.md`; tests `tests/test_notebook21.py` (117 tests pass). Upload: new versions of **dreis-lab-code**
(0.16.0) and **dreis-lab-data**, plus a new dataset **dreis-nb21-prior** from `kaggle/results_prior_nb21.zip`.

## Step E: notebook 24, h-adaptive collocation (done 4 Dec)

Transcribed from Trynda et al. 2025 (PDF supplied by the user): mesh rebuilt from the 6×6 (6×5) coarse start at every
adaptation, elements broken 2×2 while mean r² > 10⁻³, down to depth 3; elements drawn ∝ residual L2 norm, uniform
inside, no weights. BH as published (2,048 points held for 1,000 steps); BHs adapted every 100 steps with a fresh batch
every step. Rules BH0–BH2 approved 4 Dec before the run (`RULE_REGISTRY.md`).

**Result:** both variants are worse than uniform sampling on every PDE (BH 7–9×, BHs 2.4–6.5×; 0/30 seeds better), so
BH0 fails everywhere and, as with RAD, no comparison is called fair and BH1/BH2 are not evaluated. Answer to the
professor: two published residual-driven baselines (RAD, h-adaptive) were implemented from their papers and run in two
variants each; neither beat uniform sampling in our soft-constraint, Adam-only protocol. Both resample without
importance weights (post hoc observation, untested as a cause).

## Step C: notebook 22 (done 3 Dec) and 22b (built)

**Result:** fixed Hammersley points lose badly to every resampling method on both Burgers problems (8–11× worse than
uniform; same direction as Wu et al.) but equal DREIS and ours on Schrödinger (BL1 fails there: 1.016, 3/5). RAD as
transcribed (held set of 2,048 for 2,000 Adam steps) failed as a baseline (6× worse than uniform on Burgers): Wu et
al. train each set with L-BFGS and exact IC/BC, which our protocol does not. Its BL2 ratios are not claimed.
Notebook 22b runs RAD the way our other samplers run (density every 100 steps, fresh batch every step; probe cost
≈ DREIS). Rules RB0–RB2 in `RULE_REGISTRY.md`, approved 3 Dec.

**22b result (3 Dec):** RAD with a fresh batch every step is still worse than uniform (Burgers 2.0×, Sharp 1.2×,
Schrödinger 1.5×; 1/15 seeds better), so by RB0 no RAD comparison is called fair. Answer to the professor: fixed
quasi-random points lose to resampling on shocks and tie on Schrödinger; RAD could not be made to work in our
Adam-only, soft-IC/BC protocol (two variants), so the paper claims nothing against it; h-adaptive pending the PDF.

### Build notes (22)

Code 0.16.1: `QMCSampler` (fixed Hammersley set, the pool is replaced by batch_size points), `RADSampler`
(Wu et al. 2023: ε = |r|, p ∝ ε/mean ε + 1, 2,048 points redrawn every 2,000 steps from the 131k pool, plain mean);
experiments BQ, BR; rules BL1–BL2; `tests/test_notebook22.py`. RAD settings checked against the paper (arXiv
2207.10289 §2.3.2, §3.3: k = c = 1 "usually a good default", Burgers N = 2000 resampled every 2,000 iterations).
**h-adaptive collocation (Trynda et al. 2025):** the publisher, SSRN and both repositories block automated download,
and our docs record only its mechanism, not its tolerance or schedule. It will be added as BH from the PDF.
**Update 4 Dec:** the user supplied the PDF; implemented as BH/BHs in notebook 24 (see Step E).
