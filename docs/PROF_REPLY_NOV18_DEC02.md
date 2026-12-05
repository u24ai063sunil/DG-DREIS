# Reply to your critiques of 18 November and suggestions of 2 December

Dear Professor,

Thank you for both reviews. This note answers them point by point; the revised paper (8 pages, IEEE format) is attached.

Every new experiment followed the same discipline. Its decision rules and predictions were committed to version control
before the GPU runs, it used paired seeds (2000–2004 unless stated), and rules that failed are reported as failures,
including narrow misses. "Better" means a geometric-mean error ratio above 1.10 with at least 4 of 5 seeds (8/10,
12/15). The study now has **867 runs**. Section and table numbers refer to the attached PDF.

**Overview**

| Point | Status |
|---|---|
| 18 Nov #1: no win over DREIS on its tuned grid | Answered: the claim is now "no grid search", and it is measured |
| 18 Nov #2: gains only on Burgers and Schrödinger | Answered: two new problems; the gain is explained across all PDEs |
| 18 Nov #3: few seeds, narrow rules, no registration | Mostly answered: more seeds, Holm correction; rules are in git, not a public registry |
| 18 Nov #4: everything 1-D in space | Partly answered: one 2-D problem; a 2-D rescue test was attempted and could not be built |
| 18 Nov #5: inverse problem, no benefit after L-BFGS | Answered: accepted, and the claim is restricted |
| 18 Nov #6: reproduction of DREIS | Answered: every row of Table III is now on 5 seeds |
| 2 Dec #1: split by highest benefit | Tested: your diagnosis is right, but the new rule did not improve accuracy |
| 2 Dec #2: bonus for rarely probed cells | Tested: stale cells exist on fine grids, but the bonus did not change accuracy |
| 2 Dec #3: measure the "no grid search" win | Done: one run of ours ≈ a DREIS search over about 3 grids |
| 2 Dec #4: more baselines | Done: Hammersley, RAD, h-adaptive collocation |

---

# Part 1. Critiques of 18 November

## 1. DG-DREIS does not beat DREIS on its tuned grid (0.97); the benefit is only less tuning

Accepted, and the paper's claim is now exactly this. "Less tuning" is measured at equal GPU time (Part 2, §3): one run
of DG-DREIS from a coarse start matches a DREIS search over about 3 grids. The Introduction ("What DG-DREIS buys"), the
abstract and the Limitations state that it does not beat the tuned grid.

## 2. Gains only on Burgers and (slightly) Schrödinger

We added two problems, with rules fixed in advance (Section VI-C):
- **Sharper Burgers shock** (ν = 0.005/π): the rescue from the coarse grid holds (1.87×, 4/5).
- **2-D Poisson peak**: harmless (1.005), but a 6×6 grid is already enough there, so there is nothing to rescue.

Across the six original PDEs, the gain of DG-DREIS over the fixed coarse grid tracks how much the coarse grid costs
fixed DREIS (Fig. 4; log-scale slope 0.93, r = 0.94). KdV, Allen–Cahn and VCMS lose nothing on a coarse grid and gain
nothing: they act as negative controls. The method recovers what the grid loses, and nothing where it loses nothing.

## 3. Many results on 5 seeds; narrow and failed rules; no registration

- Both main claims are on more seeds: Burgers rescue 1.63× (15/15), Schrödinger 1.17× (10/10; 5/5 on fresh seeds
  added to test it).
- The eight headline comparisons survive a Holm correction (adjusted p ≤ 0.009).
- One early finding (1.19× over DREIS on its own grid, 4/5) shrank to 0.99 on fresh seeds and is not claimed.
- Narrow misses are reported as failed, with their numbers.

**Still open:** the rules are committed to our git history before each run, not to a public registry. The paper
(Section V, "Decision rules") says so.

## 4. Every problem is 1-D in space; the 2^d cost of a quadtree is untested

- One problem is 2-D in space (the Poisson peak). DG-DREIS does no harm there, but resolution does not matter on it, so
  it shows no rescue.
- The text notes that a direction-adaptive split adds one cell in any dimension, whereas a quadtree split adds 2^d − 1.
- **New attempt.** We tried to build a 2-D problem where the grid does matter: a Poisson problem with a sharp circular
  front, u = tanh((r − 0.5)/δ). Before the pilot we wrote down how to choose it: use it only if the paper-style 25×25
  grid beats a 6×6 grid by at least 1.3× (otherwise there is nothing to rescue). With δ = 0.02 the 6×6 grid was already
  better (error 0.093 vs. 0.135); with δ = 0.01 no method trained (0.64–0.76). So, as with the Poisson peak, no 2-D
  rescue test could be run.

**Partly answered.** An (x, y, t) problem with a k-d tree, the real 2^d test, was not built; the Limitations say so.

## 5. Inverse problem: no benefit after L-BFGS

Accepted. We claim the Adam-phase benefit only (1.37–1.44× from the coarse grid, 5/5). After L-BFGS every sampler
recovers ν to 0.35–0.63% (DREIS vs. uniform 0.89, CI 0.74–1.06). DREIS reaches 1% error in 36% fewer L-BFGS iterations,
but DG-DREIS and fixed DREIS do not differ there (Section VI-G, Fig. 7, Limitations).

## 6. Our reproduction does not match Yu et al.; publication status of DREIS

The paper compares methods only under one shared protocol. Yu et al. give ranges for the network and optimiser and
single values without seed counts, and our per-seed Burgers gain of DREIS over uniform sampling already ranges from
1.95× to 7.46×, so single values are fragile.

**New: every row of Table III is now on 5 seeds** (three rows were one seed). DREIS vs. uniform sampling on the paper's
grids:

| PDE | gain (ours, 5 seeds) | 95% CI | Yu et al. |
|---|---|---|---|
| Burgers | 3.11× (5/5) | 1.61–6.00 | 3.59× |
| Schrödinger | 1.81× (5/5) | 1.49–2.20 | 4.23× |
| KdV | 1.14× (3/5) | 0.77–1.67 | 1.01× |
| VCMS-FL | 0.95× (2/5) | 0.78–1.16 | 2.70× |
| VCMS-SD | 1.05× (4/5) | 0.99–1.12 | 4.18× |
| Allen–Cahn | 1.00× (2/5) | 0.88–1.15 | 2.16× |

- Burgers matches Yu et al.
- On KdV, Allen–Cahn and VCMS-FL (and VCMS-SD, where the CI includes 1), DREIS is within seed noise of uniform
  sampling. On the first three, our rule "DREIS better than uniform" fails. I had predicted it would hold on KdV; that
  was wrong, because the earlier single-seed 1.72× was seed noise.
- Yu et al.'s Allen–Cahn and VCMS-FL gains lie outside our intervals.
- DREIS is cited as an SSRN preprint; we found no journal version.

---

# Part 2. Suggestions of 2 December

## 1. Split the cell with the highest benefit, not the hottest

**Oracle on frozen networks.**
- The true benefit of splitting a cell is the drop in the variance of the loss estimate (MISER-style):
  B_c = A_c √mean_c f² − Σ_children A_ch √mean_ch f², with f = r².
- We computed it on the final network and grid of every coarse-start run (Burgers 15 seeds, Sharp Burgers 5,
  Schrödinger 10).
- **Hottest-first captures only 16–36% of the achievable benefit at the top 10%, close to random (12–14%).**
- **B estimated from the probes the sampler already collects captures 100%** (Spearman 0.99), with no extra residual
  evaluations.
- A mid-training check (one Burgers seed) shows that hottest-first is a good proxy while the grid is coarse (62–79%
  captured up to step 10k, when most splits happen) and decays afterwards.

**In training.** We tested a rule that splits by estimated benefit per added cell and chooses the direction (x, t or
both) by the same criterion, capped at the cell count of the current method.

| PDE | benefit rule vs. current (ratio, wins) | rule "better" (> 1.10, ≥ 4/5) |
|---|---|---|
| Burgers | 1.061 (4/5) | not met |
| Sharp Burgers | 0.983 (2/5) | not met |
| Schrödinger | 1.027 (5/5) | not met |

- It did no harm anywhere.
- It halves a cell in 99% of splits, more often along t than along x. We had predicted x, so that prediction was wrong.
- It is no more accurate than our direction-adaptive rule, which uses about half the cells (0.96–1.02).

**Answer.** Your diagnosis is correct: by the variance criterion, hottest-first ranks cells barely better than random
late in training, and the right ranking can be computed almost exactly. But it does not limit accuracy in our tests,
because most splits happen early, while hottest-first is still a good proxy. Section VI-F reports this as a tested
idea with a negative result.

## 2. Bonus for cells that are rarely probed

**Measured (no new runs).** Each step probes 200 cells.
- On our recommended coarse start (≈ 300 cells), every cell is probed about every 2 steps.
- On fine grids the energy of most cells comes from their neighbours:
  - 50×50: 83% of cells have a gap of more than 10 steps between probes;
  - 100×100: 98%, and 8% wait more than 100 steps.

So your concern applies to grids of a few thousand cells.

**In training.** Cells unprobed for at least 10 steps were probed first, oldest first, using up to a quarter of the
probes.
- The median time since a cell's last probe fell to 6–56 steps.
- Error changed by 0.96–1.03× on five grid–PDE pairs: fixed 50² and 100², and ours from 50².
- No rule was met and there was no harm.

**Answer.** Stale cells exist on fine grids, but they carry little sampling mass and refreshing them does not change
accuracy (Section VI-F). We also found a corner case: a cell allocated zero probes never resets its age. It occurred in
2 of 25 runs and does not affect the verdicts.

## 3. Measure the "no grid search" win

**Equal GPU time** (a reanalysis of existing runs, labelled as post hoc in the paper).
- Training takes the same time on every grid, so GPU time = number of runs.
- A DREIS user tries k fixed grids and keeps the run with the lowest held-out residual, since the reference solution is
  unknown; a DG-DREIS user does the same over its starting grids.
- For one run, ours is 1.18× more accurate on Burgers (CI 1.09–1.28, 9/10 seeds) and 1.05–1.07× on Schrödinger.
- One run of ours matches a DREIS search over about 3.4 grids (Burgers) and 3.3 grids (Schrödinger).
- The held-out residual picks the truly best fixed grid on only 6 of 10 Burgers seeds, even when all grids are tried.

**Error vs. time** (Fig. 2b). From 6×6, ours follows the error curve of the tuned 25×25 grid throughout training. To
reach 1.1× the tuned grid's final error, ours needs a median of 27k steps (9/15 seeds) and the tuned grid 34k (11/15);
fixed 6×6 reaches it on only 3/15 seeds. So the saving is the search, not faster training.

**Shifted and stretched grids** (Table IV). Eight starting grids on Burgers: 6², 12² and 25², the same three shifted by
half a cell, and 16×8 and 8×16.

| measure | result | rule |
|---|---|---|
| average (random grid) | **1.17×** better than DREIS (5/5, CI 1.15–1.18), never worse on any grid | held |
| search to match one run of ours | k = 3 grids | held |
| DREIS is grid-sensitive | spread 1.55× | held |
| worst grid | 1.09× (4/5, CI 0.94–1.26) | **failed** (needed > 1.20) |
| spread of ours vs. DREIS | 1.60× vs. 1.55× | **failed** (ours is not less sensitive) |

- Shifting the 6×6 grid made ours 34% worse on all five seeds, against our prediction of less than 10%.
- Post hoc: grid differences are only slightly larger than seed noise for either method (F = 1.9 and 1.6, p > 0.05).
  Ours gains least on the stretched grids, where it hits the cell cap.

**Changes to the claims.**
- "Scope of claims" became **"What DG-DREIS buys"**. It leads with "one run replaces a grid search" and gives the
  average, worst-grid and spread numbers, as you asked.
- We removed our earlier claim "within 1.11× of the best grid from every start", because the wider family contradicts
  it.
- The abstract, Discussion and Limitations now say that the error still depends on the starting grid as much as
  DREIS's does.

**Answer.** The equal-time saving holds and is now measured: one run instead of about three. "Insensitive to the grid"
does not hold, and the paper no longer claims it.

## 4. More baselines

All three are in Section VI-A ("Other samplers").

**Fixed quasi-random points (Hammersley).**
- On both Burgers problems they are 8–11× less accurate than uniform resampling (0/5 seeds each), the same direction as
  Wu et al. (2023).
- On Schrödinger they match DREIS and ours (ours 1.02×, 3/5), so our rule that ours would be better there failed.

**RAD (Wu et al. 2023).**
- **As published** (2,048 points redrawn every 2,000 steps): 6.4× worse than uniform on Burgers.
- **Matched to our samplers** (density every 100 steps, a fresh batch every step, probe cost close to DREIS's): still
  worse than uniform, by 2.0× on Burgers, 1.2× on Sharp Burgers and 1.5× on Schrödinger (1/15 seeds better).

**h-adaptive collocation (Trynda et al. 2025).** Implemented from the paper's listings: every adaptation rebuilds the
mesh from the same coarse start as ours (6×6), breaks each element 2×2 while its mean squared residual exceeds 10⁻³
(their 2-D tolerance), down to 48×48, and draws points with element probability proportional to the residual L2 norm,
without importance weights.
- **As published** (2,048 points held for 1,000 steps between adaptations): 7–9× worse than uniform on all three PDEs
  (0/15 seeds better).
- **Matched to our samplers** (adapted every 100 steps, a fresh batch every step): 2.4×, 2.7× and 6.5× worse than
  uniform on Burgers, Sharp Burgers and Schrödinger (0/15).

**What we conclude.** By a rule fixed before the runs, a baseline that loses to uniform sampling does not give a fair
comparison, so **the paper claims nothing against RAD or h-adaptive collocation**. The likely cause is protocol: Wu et
al. enforce the initial and boundary conditions exactly and train with L-BFGS, Trynda et al. use a stopping tolerance,
and our shared protocol uses soft constraints, Adam and a fixed budget. We also observe (not tested) that both train on
residual-proportional points without importance weights, while DREIS and ours reweight. Comparisons under their own
protocols are listed as open in the Limitations.

---

# What changed overall

The paper's central claim is now positive and measured: **DG-DREIS replaces a grid search with a single run at equal
accuracy.** The negative findings are stated next to it:
- it does not beat DREIS on its tuned grid;
- it does not narrow the spread over starting grids;
- the two published residual-driven baselines we added did not work in our protocol, so the paper makes no claim
  against them;
- neither of your two algorithmic refinements improved accuracy, although both diagnoses were confirmed;
- under our protocol DREIS beats uniform sampling clearly only on Burgers and Schrödinger.

**Still open, and stated in the paper:** a public registry of the rules, an (x, y, t) test of the quadtree's 2^d cost,
and comparisons with RAD and h-adaptive collocation under their own protocols.

All numbers are regenerated from the per-run logs by one script (code version 0.19.0, 138 automated tests).

Best regards,
