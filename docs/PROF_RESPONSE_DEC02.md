> **Superseded (not sent).** The reply actually sent to the professor is [`PROF_REPLY_NOV18_DEC02.md`](PROF_REPLY_NOV18_DEC02.md), which merges this draft with the 18 Nov critiques and the notebook 25 results.

# Reply to the professor's suggestions of 2 Dec 2026

Thank you for the four suggestions. We tested each with decision rules fixed and committed before the GPU runs
(`docs/RULE_REGISTRY.md`), on paired seeds 2000–2004, and we report the rules that failed as failures. Since your review
the study has grown from 620 to 849 runs (notebooks 21, 22, 22b, 23 and 24). The detailed log is
`docs/PROF_SUGGESTIONS_DEC02.md`.
Section 5 gives the status of your six critiques of 18 Nov, including the two that are only partly answered.

**Summary**

| # | Suggestion | What we did | Outcome | In the paper |
|---|---|---|---|---|
| 1 | Split by highest benefit, compare with the true best split | Oracle on frozen networks, then a benefit-ranked split rule in training (nb 23) | Hottest-first is a weak ranking late in training, but the benefit rule did not improve accuracy | §VI `sec:refine`, third paragraph |
| 2 | Bonus for unprobed cells on large grids | Measured staleness, then a staleness bonus in training (nb 23) | Fine grids do have stale cells; the bonus did not change accuracy | §VI `sec:refine`, third paragraph |
| 3 | Measure the "no grid search" win; make the claims less negative | Equal-GPU-time search, error vs. time, eight shifted/stretched grids (nb 21) | Equal-time win holds (one run ≈ a search over 3 grids); lower grid sensitivity does not | §VI-B, Fig. `fig:budget`, Table `tab:family`, abstract, Discussion |
| 4 | More baselines | Fixed Hammersley points, RAD and h-adaptive collocation (nb 22, 22b, 24) | Hammersley loses on shocks and ties on Schrödinger; RAD and h-adaptive did not beat uniform sampling in our protocol, so nothing is claimed against them | §VI-A "Other samplers", Limitations |

---

## 1. Split the cell with the highest benefit, not the hottest

**Oracle on frozen networks.**
- The true benefit of splitting a cell is the drop in the variance of the loss estimate (MISER-style):
  B_c = A_c √mean_c f² − Σ_children A_ch √mean_ch f², with f = r².
- We computed it on the final network and grid of every coarse-start run (Burgers 15 seeds, Sharp Burgers 5,
  Schrödinger 10).
- **Hottest-first captures only 16–36% of the achievable benefit at the top 10%, close to random (12–14%).**
- **B estimated from the probes the sampler already collects captures 100%** (Spearman 0.99), with no extra residual
  evaluations.
- A mid-training check (one Burgers seed) shows that hottest-first is a good proxy while the grid is coarse
  (62–79% captured up to step 10k, when most splits happen) and decays afterwards.

**In training (nb 23).** We tested a rule that splits by estimated benefit per added cell and chooses the direction
(x, t or both) by the same criterion. It was capped at the cell count of the current method.

| PDE | benefit rule vs. current (ratio, wins) | rule "better" (> 1.10, ≥ 4/5) |
|---|---|---|
| Burgers | 1.061 (4/5) | not met |
| Sharp Burgers | 0.983 (2/5) | not met |
| Schrödinger | 1.027 (5/5) | not met |

- It did no harm anywhere.
- It halves a cell in 99% of splits, more often along t than along x. We had predicted x, so that prediction was wrong.
- It is no more accurate than our direction-adaptive rule, which uses about half the cells (0.96–1.02).

**Answer.** Your diagnosis is correct: by the variance criterion, hottest-first ranks cells barely better than
random late in training, and the right ranking can be computed almost exactly. But it does not limit accuracy in
our tests, because most splits happen early, while hottest-first is still a good proxy. We report this as a tested
idea with a negative result.

## 2. Bonus for cells that are rarely probed

**Measured (no new runs).** Each step probes 200 cells.
- On our recommended coarse start (≈300 cells), every cell is probed about every 2 steps.
- On fine grids the energy of most cells comes from their neighbours:
  - 50×50: 83% of cells have a gap of more than 10 steps between probes;
  - 100×100: 98%, and 8% wait more than 100 steps.

So your concern applies to grids of a few thousand cells.

**In training (nb 23).** Cells unprobed for at least 10 steps were probed first, oldest first, using up to a quarter of
the probes.
- The median time since a cell's last probe fell to 6–56 steps.
- Error changed by 0.96–1.03× on five grid–PDE pairs: fixed 50² and 100², and ours from 50².
- No rule was met and there was no harm.

**Answer.** Stale cells exist on fine grids, but they carry little sampling mass and refreshing them does not change
accuracy. We also found a corner case: a cell allocated zero probes never resets its age. It occurred in 2 of 25 runs
and does not affect the verdicts. It is documented but not fixed.

## 3. Measure the "no grid search" win

**Equal GPU time (reanalysis of existing runs; labelled as post hoc in the paper).**
- Training takes the same time on every grid, so GPU time = number of runs.
- The two users compared:
  - a DREIS user tries k fixed grids and keeps the run with the lowest held-out residual, since the reference
    solution is unknown;
  - a DG-DREIS user does the same over its starting grids.
- Results:
  - for one run, ours is 1.18× more accurate on Burgers (CI 1.09–1.28, 9/10 seeds) and 1.05–1.07× on Schrödinger;
  - one run of ours matches a DREIS search over about 3.4 grids (Burgers) and 3.3 grids (Schrödinger);
  - the held-out residual picks the truly best fixed grid on only 6 of 10 Burgers seeds, even when all grids are tried.

**Error vs. time.**
- From 6×6, ours follows the error curve of the tuned 25×25 grid throughout training (Fig. `fig:budget`b).
- To reach 1.1× the tuned grid's final error, ours needs a median of 27k steps (9/15 seeds) and the tuned grid 34k
  (11/15). Fixed 6×6 reaches it on only 3/15 seeds.
- So the saving is the search, not faster training.

**Shifted and stretched grids (nb 21).** We ran eight starting grids on Burgers: 6², 12² and 25², the same three
shifted by half a cell, and 16×8 and 8×16.

| measure | result | rule |
|---|---|---|
| average (random grid) | **1.17×** better than DREIS (5/5, CI 1.15–1.18), never worse on any grid | held |
| search to match one run of ours | k = 3 grids | held |
| DREIS is grid-sensitive | spread 1.55× | held |
| worst grid | 1.09× (4/5, CI 0.94–1.26) | **failed** (needed > 1.20) |
| spread of ours vs. DREIS | 1.60× vs. 1.55× | **failed** (ours is not less sensitive) |

- Shifting the 6×6 grid made ours 34% worse on all five seeds, against our prediction of less than 10%.
- Post hoc: grid differences are only slightly larger than seed noise for either method (F = 1.9 and 1.6,
  p > 0.05). Ours gains least on the stretched grids, where it hits the cell cap.

**Changes to the claims.**
- "Scope of claims" became **"What DG-DREIS buys"**. It leads with "one run replaces a grid search" and gives the
  average, worst-grid and spread numbers, as you asked.
- We removed our earlier claim "within 1.11× of the best grid from every start", because the wider family
  contradicts it.
- The abstract, Discussion and Limitations now say that the error still depends on the starting grid as much as
  DREIS's does.

**Answer.** The equal-time saving holds and is now measured: one run instead of about three. "Insensitive to the
grid" does not hold, and the paper no longer claims it.

## 4. More baselines

**Fixed quasi-random points (Hammersley, nb 22).**
- On both Burgers problems they are 8–11× less accurate than uniform resampling (0/5 seeds each), the same direction
  as Wu et al. (2023).
- On Schrödinger they match DREIS and ours (ours 1.016×, 3/5), so our rule that ours would be better there failed.

**RAD (Wu et al. 2023; nb 22 and 22b).**
- **As published** (2,048 points redrawn every 2,000 steps): 6.4× worse than uniform on Burgers.
- **Matched to our samplers** (density every 100 steps, a fresh batch every step, probe cost close to DREIS's): still
  worse than uniform, by 2.0× on Burgers, 1.2× on Sharp Burgers and 1.5× on Schrödinger (1/15 seeds better).
- Our rule fixed before the run does not call a comparison fair when the baseline loses to uniform sampling, so
  **the paper claims nothing against RAD**.
- The likely cause is protocol. Wu et al. enforce the initial and boundary conditions exactly and train each point set
  with L-BFGS; our shared protocol uses soft constraints and Adam only.
- A comparison under RAD's own protocol is listed as open in Limitations.

**h-adaptive collocation (Trynda et al. 2025; nb 24).**
- Implemented from the paper's listings: every adaptation rebuilds the mesh from the same coarse start as ours (6×6),
  breaks each element 2×2 while its mean squared residual exceeds 10⁻³ (their 2-D tolerance), down to 48×48, and draws
  points with element probability proportional to the residual L2 norm, uniformly inside, without importance weights.
- Two variants, as for RAD:
  - **as published** (2,048 points held for 1,000 steps between adaptations): 7–9× worse than uniform on all three
    PDEs (0/15 seeds better);
  - **matched to our samplers** (adapted every 100 steps, a fresh batch every step): 2.4×, 2.7× and 6.5× worse than
    uniform on Burgers, Sharp Burgers and Schrödinger (0/15).
- We predicted the first failure; the second was marked uncertain. By the same rule as for RAD, fixed before the run,
  no comparison is called fair and **the paper claims nothing against it** (ours vs. it would read 8–28×, which we do
  not report as a result).
- Departures shared by all methods: initial and boundary points are uniform (the paper adapts those too), Adam only,
  and a fixed training budget instead of their stopping tolerance.
- Observation, not tested: RAD and h-adaptive both train on residual-proportional points without importance weights,
  while DREIS and ours reweight; both lost to uniform sampling in our protocol. Comparisons under their own protocols
  are listed as open in Limitations.

## 5. Status of your 18 Nov critiques

These were answered in the paper over notebooks 19 and 20 and the December work; this is the first written summary.

| # | Critique | What we did | Status | In the paper |
|---|---|---|---|---|
| 1 | Does not beat DREIS on its tuned grid (0.97); the benefit is only less tuning | Accepted, and the claim is now about this. "Less tuning" is measured: one run of ours matches a DREIS search over about 3 grids at equal GPU time (section 3 above) | **Answered** | Abstract, "What DG-DREIS buys", Limitations |
| 2 | Gains only on Burgers and (slightly) Schrödinger | Two new problems with rules fixed in advance (nb 19): the rescue holds on a sharper Burgers shock (1.87×, 4/5) and is harmless on a 2-D Poisson peak, where a 6×6 grid is already enough (1.005). Across the six original PDEs the gain tracks how much the coarse grid costs fixed DREIS (log-scale slope 0.93, r = 0.94), so KdV, Allen–Cahn and VCMS are negative controls | **Answered** | `sec:sharp`, Table `tab:coarse`, Fig. `fig:rescue`, Discussion |
| 3 | Many 5-seed results; narrow and failed rules; no registration | Both main claims are now on more seeds: Burgers rescue 1.63× (15/15), Schrödinger 1.17× (10/10; fresh seeds 5/5). The eight headline comparisons survive a Holm correction (adjusted p ≤ 0.009). Narrow misses are reported as failed, with their numbers. Rules are committed to git before each run | **Mostly answered.** Still open: the rules are in our git history, not a public registry; the paper says so | Protocol ("Decision rules") |
| 4 | Every problem is 1-D in space; the 2^d cost of a quadtree is untested | One problem that is 2-D in space (the Poisson peak): ours does no harm, but resolution does not matter there, so it shows no rescue. The text notes that a direction-adaptive split adds one cell in any dimension (a quadtree split adds 2^d − 1) | **Partly answered.** An (x, y, t) problem with a k-d tree, the real 2^d test, was not built | Limitations |
| 5 | Inverse problem: no benefit after L-BFGS | Accepted. We claim the Adam-phase benefit only (1.37–1.44× from the coarse grid, 5/5). After L-BFGS every sampler recovers ν to 0.35–0.63% (DREIS vs. uniform 0.89, CI 0.74–1.06). DREIS reaches 1% error in 36% fewer L-BFGS iterations, but ours and fixed DREIS do not differ there | **Answered** | Inverse section, Limitations |
| 6 | Our reproduction does not match Yu et al. (Schrödinger); publication status of DREIS | The paper compares methods only under one shared protocol. Yu et al. report ranges for the network and optimiser and single values without seed counts, and our per-seed Burgers gain of DREIS over uniform already ranges 1.95–7.46×. Burgers matches (3.11×, 5/5, vs. 3.59×). **Updated now:** Schrödinger on 5 seeds is 1.81× (5/5, CI 1.49–2.20; the earlier 1.63× was one seed) vs. their 4.23×. DREIS is cited as an SSRN preprint; we found no journal version | **Mostly answered.** Still open: KdV, Allen–Cahn and VCMS-FL are on one seed, as the table marks | Section "Reproducing DREIS", Table `tab:repro` |

Both remaining gaps (a public registry, a 3-D test of the quadtree cost) are listed in the paper rather than claimed.
The 5-seed reruns for the three single-seed reproduction rows (18 runs) would take about 13 GPU hours if you think they are
needed.

---

**What changed overall.** The paper's central claim is now positive and measured: DG-DREIS replaces a grid search
with a single run at equal accuracy. The negative findings are stated next to it:
- it does not beat DREIS on its tuned grid;
- it does not narrow the spread over starting grids;
- the two published residual-driven baselines we added (RAD, h-adaptive) did not work in our protocol, so the
  paper makes no claim against them;
- neither of your two algorithmic refinements improved accuracy, although both diagnoses were confirmed.

Code version 0.18.0, 134 automated tests; all numbers are regenerated by `paper_final/scripts/paper_stats.py`.
