# Response strategy to the six critiques (18 Nov 2026)

Single place for the team: what we **reframe in writing** vs what we **answer with experiments**.
Process hygiene: [`RULE_REGISTRY.md`](RULE_REGISTRY.md).
Experiment stubs: [`NEXT_STEPS_PLAN.md`](NEXT_STEPS_PLAN.md) (notebooks 18–19).

## Default story

Strengthen the **robustness / measure-consistency** paper. Do **not** chase beating hand-tuned DREIS or matching Yu’s absolute errors / Schrödinger 4.23×.

## Critique map

| # | Critique | Strategy | Phase |
|---|----------|----------|-------|
| 1 | Doesn’t beat tuned DREIS (~0.97); benefit is less tuning | **Reframe.** Primary claim = measure consistency + coarse-start rescue. Front-load: no free lunch on the tuned grid; fixed DREIS is grid-sensitive (e.g. Burgers 6×6 is 1.68× worse). | A (writing) |
| 2 | Gains mostly Burgers + small Schrödinger; others neutral | **Reframe + experiment.** Treat KdV / Allen–Cahn / VCMS as **negative controls** (harmless when resolution does not matter). Add sharp Burgers + 2D Poisson peak (nb 19). | A + B |
| 3 | Many 5-seed results; failed/narrow rules; no public registration | **Process + selective seeds.** Use “rules fixed in notebook REPORT before run”; archive future rules in `RULE_REGISTRY.md` / Zenodo. Do not convert 1.045 vs 1.05 into wins. Extend load-bearing CIs (e.g. Schrödinger rescue) in Phase C. | A + C |
| 4 | All 1-D in space; 2^d cost untested | **Experiment (light).** One spatial-2D case in nb 19; prefer direction-adaptive / binary splits in the narrative; report cells + wall time; no general d-dim claim. | B |
| 5 | Inverse: no benefit after L-BFGS | **Reframe.** Claim **Adam-phase** sampler benefit only (1.37–1.44× on coarse). L-BFGS washes out sampler → Limitations. Harder inverse optional, not required. | A (+ optional later) |
| 6 | Repro ≠ Yu (e.g. Schrödinger 1.63× vs 4.23×); DREIS pub status | **Citation / repro hygiene.** Shared-protocol relative comparisons only; absolute errors / Yu ratios unmatched because training details unreported. Cite DREIS as preprint / as reported (SSRN). | A |

## What we will not promise

- Beating DREIS on the hand-tuned grid.
- Matching Yu’s absolute errors or published gain ratios under a different protocol.
- A full higher-d scaling study.
- Turning failed thresholds into wins after seeing results.

## Success criteria (end-to-end “fixed enough”)

- Primary claim matches evidence and answers #1 head-on (“Scope of claims” in the draft).
- ≥1 additional sharp/localised success beyond Burgers/Schrödinger (#2) — **needs nb 19**.
- ≥1 spatial-2D result with cost notes (#4) — **needs nb 19**.
- Key bold claims on ≥10 seeds where feasible (#3) — **Phase C**.
- Inverse section claims only Adam (#5) — **writing done in Phase A**.
- DREIS cite + repro gap explicit (#6) — **writing done in Phase A**.

## Phase D status (paper sync)

Writing claim stack is synced in `first_draft/main.tex` and `paper_final/main.tex` (robustness / negative controls / Adam-only inverse / REPORT-before-run / Yu repro gap). Tables still reflect completed runs only.

**Notebooks 18–20** (better settings; sharp Burgers + 2D Poisson; Schrödinger seed hygiene + archived direction-adaptive rules) are scaffolded in `dreis_lab` / notebooks and registered in [`RULE_REGISTRY.md`](RULE_REGISTRY.md), but **full Kaggle GPU runs are not finished**. Do **not** update result tables or invent numbers until those runs land; then refresh abstract/run counts and any new result paragraphs.

---

## Evidence and fixes added 19 Nov 2026 (from the 620 existing runs; no new GPU time)

### Bug fixed before notebook 19 runs: sharp-Burgers reference was inaccurate

`solve_burgers_cole_hopf` used Gauss–Hermite quadrature. At ν/4 the integrand's maximum lies far outside the
Hermite nodes, so `data/burgers_sharp.npz` was wrong by up to **0.034 in u (0.39% relative L2)**, the same size as
the PINN errors we measure (Burgers L2RE ≈ 0.4%). Every notebook-19 Sharp-Burgers error and the B1–B5 verdicts would
have been contaminated.

* New solver: trapezoid rule in log-space over a window wide enough to contain the integrand's maximum.
  * It matches the public Raissi Burgers data (ν = 0.01/π) to **4×10⁻¹¹**.
  * It is converged at ν/4 (20k vs 200k nodes agree to 10⁻¹⁵).
* The test tolerance was 5% relative, which is why the error passed. It is now 10⁻⁸ against the tabulated data, plus a
  brute-force check at ν/4 and a check of the stored `.npz`.
* Code is now **0.15.1**. The notebooks require ≥ 0.15.1, so they refuse the old bundle. **Both `dreis-lab-code` and
  `dreis-lab-data` must be re-uploaded** before running notebook 19.

### Notebook 19 pilot: Sharp Burgers changed from ν/4 to ν/2 (before any run)

CPU pilot on seed 2000, 10k steps:

| PDE | method | L2RE at 5k | at 10k |
|---|---|---|---|
| Burgers ν/4 | fixed DREIS (E1) | 0.437 | 0.410 (initial condition not fitted) |
| Burgers ν/4 | DG-DREIS (C3q) | 0.442 | 0.398 |
| Burgers ν/2 | fixed DREIS (E1) | 0.391 | **0.061**, still falling |
| 2-D Poisson peak | fixed DREIS (E1) | 0.114 | **0.057** |
| (standard Burgers, for scale) | fixed DREIS (E1) | 0.069 | 0.021 |

At ν/4 the PINN itself does not train, so no sampler comparison is possible. Notebook 19 now uses **ν/2**
(amendment recorded in `RULE_REGISTRY.md`; rules B1–B5 unchanged). Poisson trains normally.

### Correction to the 18 Nov paper edit (direction-adaptive)

The 18 Nov edit said the 1.095× equal-cell gain "is reported as a miss". The full record is:
* notebook 12's "better" rule (> 1.10) missed on seeds 2000–2009 (1.094, 10/10);
* notebook 13 then fixed a confirmation rule (> 1.05, 4/5) before running fresh seeds 2010–2014, and it **passed**
  (1.098, 5/5);
* the 6×6-start confirmation missed (1.045).

The paper now states all three, and says that the 1.05 confirmation threshold was chosen after seeing notebook 12.
That is the honest answer to critique 3, rather than calling a passed rule a miss.

### New evidence per critique

| # | Critique | New evidence (existing runs) | In the paper |
|---|---|---|---|
| 1 | Only "less tuning" | Burgers, 10 common seeds: fixed DREIS over 5 grids is on average **1.28×** its best grid (worst **1.71×**). DG-DREIS from 4 starts averages **1.07×** (worst **1.105×**). Matching DG-DREIS with fixed DREIS needs a grid search over several full runs; DG-DREIS needs one. Schrödinger: 1.06× / 1.14× vs 1.01× / 1.06×. | Abstract; §VI-B |
| 2 | Gains on 2 of 6 PDEs | Across all six PDEs, the rescue tracks how much the grid matters: log-scale slope **0.93**, **r = 0.94** (new Fig. `fig:rescue`). The method recovers what the coarse grid loses and nothing where it loses nothing, so the neutral PDEs are negative controls, not failures. | Abstract; §VI-B; new figure |
| 3 | 5 seeds, flexible rules | All **8 headline comparisons survive Holm correction** (adjusted p ≤ 0.009): rescue Burgers (n = 15, p = 1e-9), Schrödinger (p = 4e-4), area-weighting ablation (0.002), direction-adaptive equal cells (n = 15, 4e-7), from 6×6 (0.001), inverse Adam u / ν (0.001), DREIS vs uniform (0.009). "Pre-registration" is renamed "decision rules", committed to git before each run. | §V |
| 4 | 1-D only, 2^d cost | No new data. Text: a direction-adaptive split adds one cell in any dimension (quadtree: 2^d − 1), and bookkeeping is O(L) per refresh. Still untested for d ≥ 3. | Limitations |
| 5 | Inverse: no benefit after L-BFGS | DREIS reaches 1% ν error in **36% fewer L-BFGS iterations** than uniform (5/5 seeds), but DG-DREIS vs fixed 6×6 shows no difference (2/5). The final estimate is unchanged. | §VI-F |
| 6 | Reproduction ≠ Yu; status | Yu et al. give only ranges (3–5 layers, width 64–256, lr 7e-4 to 2e-3) and single values with no seed count or variance. Our per-seed Burgers gain of DREIS over uniform ranges **1.95×–7.46×** over 5 seeds, so single-seed ratios cannot be matched closely. Publication status: SSRN abstract 7014098 (the local PDF says "Preprint submitted to Elsevier"); no journal version found on 19 Nov. | §VI-A |

Scripts: `paper_final/scripts/make_fig_rescue.py` (figure plus numbers). The Holm, regret and L-BFGS numbers are
reproduced by the snippets in the 19 Nov session; they come from `results/v2_all` (620 runs).

### What still needs GPU runs (recommended order)

| notebook | answers | runs | GPU (T4 ×2) | status |
|---|---|---|---|---|
| 19 sharp Burgers (ν/2) + 2-D Poisson peak | 1, 2 (more localised cases), 4 (first 2-D-in-space case) | 50 | ~4 h | ready (0.15.1; re-upload code + data; pilot passed) |
| 20 Schrödinger rescue → 10 seeds | 3 | 10 | ~2–2.5 h | ready |
| (proposed) 21 reproduction on 5 seeds: E0/E1 on Schrödinger, KdV, Allen–Cahn, VCMS-FL | 6, 3 | 22 | ~4 h | not built |
| (proposed) (x, y, t) problem with a k-d tree | 4 (the real 2^d test) | 15–25 | ~4 h | needs 2–3 days of code |
| 18 better settings | (absolute accuracy, not a critique) | 35 | ~3 h | ready, lowest priority |
