# Plan for the two optional next steps (written 21 Oct 2026; renumbered 2 Nov: notebook 17 is now the refinement-rules experiment)

Both steps are optional: every question from the professor's two reviews is already answered. Each step follows the
project's usual protocol:
* rules and predictions are fixed before any run and printed in the notebook's REPORT;
* comparisons are paired by seed;
* narrow misses stay misses;
* "better" results are never adopted without fresh seeds.

| Step | What it answers | New code | Runs | GPU time (T4 ×2) |
|---|---|---|---|---|
| **A. Notebook 18**: confirm the better training settings | Are the notebook-15 "BETTER" settings real, and do our main conclusions keep their size with them? | registry entries only (~1 h) | 35 | ~3 h |
| **B. Notebook 19**: new PDEs with sharp, localised features | Does our method help *more* where the difficulty is sharper and more concentrated? | 2 new PDE classes + references (~1 day) | 50 | ~4 h |

Suggested order: **A first** (cheap, no new physics; its result decides the training settings for B), then **B**.

---

## A. Notebook 18: confirm the better settings on fresh seeds

**Background.** Notebook 15 found four variants of C3q that were > 10% better on 4 of 5 seeds:
* batch 4096: 1.52, 5/5;
* β_E 0.95: 1.22;
* β_p 0.8: 1.13;
* κ 2: 1.13, probably noise.

All of them were measured on seeds 2010–2014, where the default happened to have two bad seeds.

**Seeds:** **2015–2019**, never used before for C3q or these variants.

**Part 1: is each setting really better? (20 runs)**

| run | change from C3q |
|---|---|
| C3q | none (the default on the fresh seeds) |
| H_B4096 | batch 4096 |
| H_bE0.95 | β_E 0.95 |
| H_bp0.8 | β_p 0.8 |

κ 2 is left out: κ changes cell probabilities by at most ~2%, and both κ variants looked "better", so it was noise.

**Part 2: do the main conclusions survive the better settings? (15 runs)**

An "improved" configuration (suffix `+`) combines **only the settings confirmed in part 1**. The notebook builds it
after part 1, so the combination is decided by a rule, not by us. Then:

| run | meaning |
|---|---|
| C1q+ | fixed DREIS on 6×6 with the improved settings |
| C3q+ | ours from 6×6 with the improved settings |
| D3q+ | ours, direction-adaptive, with the improved settings |

**Rules (to be fixed in the notebook before running):**
* **A1, setting confirmed:** variant vs C3q > 1.05 with ≥ 4/5 wins on seeds 2015–2019 → recommended setting.
* **A2, rescue kept:** C3q+ vs C1q+ > 1.10 with ≥ 4/5 wins.
* **A3, direction-adaptive not worse:** D3q+ vs C3q+ ≥ 1/1.10. Its size is reported; the earlier gain was ~1.05–1.10.
* **A4, size of the improvement:** C3q+ vs C3q (default), reported as the absolute gain from better settings.

**Predictions:**
* the batch setting is confirmed;
* the β_E / β_p effects shrink and may not pass;
* the rescue holds but is smaller than 1.6–1.7×, because more points per step reduce the benefit of placing them better;
* direction-adaptive stays non-inferior.

**Cost:** 35 runs of Burgers (40k steps); batch 4096 adds ~6% time. About 3 h on T4 ×2. It uses the existing
dreis-prior-results dataset (no new upload except the code).

**What it changes:** if A1 confirms a setting, the reports recommend it for future work. The registered defaults (and
all past comparisons) stay as they are, because changing them would invalidate the paired history.

---

## B. Notebook 19: new PDEs with sharp, localised features

**Why.** Our method helps where the grid resolution matters (Burgers 1.63×, Schrödinger 1.16×). It is neutral where the
difficulty is spread out (KdV, Allen–Cahn, VCMS). Its strongest case should therefore be a problem with a **sharper**
or **more localised** feature. Two problems test the two halves of that statement:

| PDE | why it is a good test | reference solution | new code |
|---|---|---|---|
| **Sharp Burgers**: viscosity ν/4 = 0.0025/π, same domain and initial condition | the same vertical shock, 4× thinner: tests "sharper feature → bigger benefit", and favours x-only splits (direction-adaptive) | exact **Cole–Hopf** formula evaluated by Gauss–Hermite quadrature on the reference grid | Cole–Hopf solver + a `burgers_sharp` setting (~3 h, with a test against the standard ν reference) |
| **2-D Poisson with a sharp peak**: −Δu = f on [−1, 1]², u = exp(−r²/ε) with ε = 0.005 | difficulty concentrated at one point in *both* directions (no time axis): tests localisation, and expects 2×2 splits rather than one direction | exact by construction | `Poisson2D` class: 4-sided Dirichlet boundary, no initial condition, residual u_xx + u_yy + f (~4 h with tests) |

**Runs:**

| run | Sharp Burgers | Poisson peak |
|---|---|---|
| E0 uniform | 5 | 5 |
| E1 fixed paper-size grid (25×25) | 5 | 5 |
| C1q fixed 4× coarser (6×6) | 5 | 5 |
| C3q ours from 6×6 | 5 | 5 |
| D3q ours, direction-adaptive | 5 | 5 |

That is 50 runs, seeds 2000–2004, about 4 h on T4 ×2. Iterations are 40k for Burgers and probably 20k for Poisson,
which is easier per step. The paper's settings are used where they apply (B_R, B_P, ξ, K). For the Poisson problem the
paper gives no grid, so 25×25 is our choice; this is stated.

**Rules (per PDE, to be fixed before running):**
* **B1, resolution matters:** E1 vs C1q > 1.10 with ≥ 4/5. If not, the problem is not a resolution test, and B2/B3
  become no-harm checks, as with KdV.
* **B2, rescue:** C3q vs C1q > 1.10 with ≥ 4/5.
* **B3, bigger than on standard Burgers** (Sharp Burgers only): the C3q vs C1q ratio exceeds the standard-Burgers 1.63×.
* **B4, direction:** D3q vs C3q > 1.05 with ≥ 4/5 on Sharp Burgers (axis-aligned shock). On Poisson it is only
  required to be non-inferior (≥ 1/1.10), because the peak is not axis-aligned.
* **B5, against the paper's method:** C3q vs E1, reported (the honest headline question).

**Predictions:**
* B1 and B2 hold on both problems;
* B3 holds (a sharper shock makes resolution matter more);
* B4 holds on Sharp Burgers;
* on Poisson the splits are mostly 2×2, so D3q ≈ C3q;
* B5 uncertain: the first chance for ours to beat the paper's grid outright, because 25×25 may now be too coarse.

**Risks:**
* At ν/4 the PINN itself may fail to train on every method (the shock is very thin). **Confirmed by the 19 Nov CPU pilot; notebook 19 now uses ν/2 (see `RULE_REGISTRY.md`).** A short CPU check of E1 for 5k
  steps comes before the GPU run.
* The Poisson class changes the IC/BC interface. All 85 existing tests must still pass, and the forward runs must stay
  bit-identical.

---

## After both

* Merge the runs into `results/v2_all`.
* Update the Q&A doc, `summary.md`, the paper draft (new §5.9–5.10), the explanation document and both Word reports.
* Push to GitHub, after fetching the collaborator's changes first.
