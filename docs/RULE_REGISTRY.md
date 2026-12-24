# Rule registry (process hygiene)

This document defines how decision rules and seeds are frozen for experiments.
It exists so future notebooks (18–20 and beyond) are not described as
“publicly pre-registered” unless an immutable archive (e.g. Zenodo DOI, signed
git tag of this file + notebook REPORT) was published **before** the first run.

## Language for the paper and reports

| Prefer | Avoid (unless archived) |
|--------|-------------------------|
| “rules fixed in the notebook REPORT before the run” | “publicly pre-registered” |
| “decision rules written before each experiment” | “OSF / clinical-style pre-registration” |
| “narrow miss stays a miss” | silently moving a threshold after seeing the outcome |

Historical notebooks 02–17 followed the project protocol (rules printed in the
REPORT cell before training). That is **internal** discipline, not a public
registry. Cite them that way in the manuscript.

## Protocol for every new notebook

Before any GPU/CPU training loop:

1. Write the full REPORT block: hypotheses, comparisons, seeds, thresholds,
   win criteria, and what happens on a narrow miss.
2. Commit or snapshot that REPORT (and any update to this file) so the timestamp
   is later auditable.
3. Only then launch runs. Do not edit thresholds after looking at results;
   report failures and near-misses as such.
4. Promising effects still need a **fresh-seed** confirmation cohort before
   changing defaults or claiming a win in the paper.

Optional: when claiming “pre-registered” in a submission, deposit a Zenodo (or
equivalent) snapshot of this file + the notebook REPORT and cite the DOI.

## Seed cohorts (historical)

| Cohort | Seeds | Typical use |
|--------|-------|-------------|
| Main | 2000–2009 | Primary multi-seed studies (Burgers rescue often extended to 15 seeds by reusing / extending this range) |
| Ablation / confirm | 2010–2014 | Ablation (nb 11), sensitivity (nb 15), several confirmations |
| nb 18 | 2015–2019 | Fresh seeds never used for C3q / BETTER variants |
| nb 19 | 2000–2004 | Sharp Burgers + 2D Poisson peak (new PDE settings; paired reuse OK) |
| nb 20 | 2005–2009 | Schrödinger C1q/C3q extension (pooled with 2000–2004 → 10 seeds) |

Paired design: every method comparison shares pool, initialisation, batches, and
probes for a given seed. Geometric-mean error ratios and seed-win counts are the
default statistics (“better” historically: ratio > 1.10 with ≥ 4/5, 8/10, or 12/15 wins).

## Pointers to notebooks

| Notebook | Role |
|----------|------|
| `02`–`05`, `07`–`08`, `10`, `10b`, `13b` | Baselines, multi-seed, coarse-start rescue, grid sensitivity |
| `11` | Ablation (measure consistency / components) |
| `12`, `13`, `13b` | Direction-adaptive + merge |
| `14`, `14b` | Inverse Burgers (Adam phase; L-BFGS finish) |
| `15` | Sensitivity / candidate “BETTER” settings |
| `16` | Cross-hardware check |
| `17`, `17b`, `17c` | Heterogeneity gate, churn fix, gradient-norm energy |
| **18** | Confirm BETTER settings on fresh seeds; rescue under improved training |
| **19** | Sharp Burgers (ν/2; amended from ν/4) + 2D Poisson peak |
| **20** | Seed hygiene: Schrödinger rescue → 10 seeds; archived direction-adaptive rules |

Canonical rule text is also embedded in `dreis_lab/analysis.py`
(`better_settings_rules`, `sharp_pde_rules`, `seed_hygiene_rules`) and printed
by each notebook **before** training.

---

## Notebook 18 — better training settings (frozen 2026-11-18)

**Seeds:** 2015–2019.

**Part 1 (setting confirmation).** Variants vs default C3q: batch 4096; β_E 0.95; β_p 0.8.
(κ = 2 is **not** re-tested; prior effect treated as noise.)

| ID | Rule (freeze before run) |
|----|--------------------------|
| A1 | Setting confirmed if variant vs C3q > 1.05 with ≥ 4/5 wins → recommended for future work only |
| A2 | Rescue kept: C3q+ vs C1q+ > 1.10 with ≥ 4/5 (suffix `+` = only settings that passed A1) |
| A3 | Direction-adaptive not worse: D3q+ vs C3q+ ≥ 1/1.10 |
| A4 | Report C3q+ vs C3q (size of improvement from better settings) |

**Predictions (also freeze):** batch likely confirms; β effects may shrink; rescue holds but smaller than ~1.6–1.7×; direction-adaptive stays non-inferior.

**Hygiene:** past defaults stay unchanged even if A1 passes (do not rewrite paired history).
Implementation: `register_improved(confirmed)` in `dreis_lab/experiments.py`.

**Outcome (run 2026-11-18, Kaggle T4, code 0.15.0, 35 runs; recorded here on 2026-12-24):** A1 not confirmed for any setting
(batch 4096 1.167, 3/5; β_E 0.95 1.153, 3/5; β_p 0.8 0.851, 2/5), so C3q+ is the default C3q. A2 holds: 1.746 (5/5).
A3 non-inferior: 1.019 (3/5). A4: 1.000. These runs were not merged, and other documents wrongly call the notebook "not run".

---

## Notebook 19 — sharp / localised PDEs (frozen 2026-11-18)

**PDEs:** Sharp Burgers (ν/4 = 0.0025/π); 2D Poisson peak (−Δu = f, u = exp(−r²/ε), ε = 0.005).

**Amendment 2026-11-19, before any notebook-19 run:** Sharp Burgers uses **ν/2 = 0.005/π**. Reason: a CPU pilot
(E1 and C3q, seed 2000, 10k steps) showed the PINN does not train at ν/4 under our protocol (L2RE 0.41 and 0.40, initial
condition not fitted); at ν/2, E1 reached 0.061 and was still falling. The pilot checked trainability only (no
method comparison). Rules B1–B5 and the seeds are unchanged; B3 still compares with standard Burgers' 1.63×. The
ν/4 reference was also inaccurate (Gauss–Hermite quadrature, 0.39% L2) and has been replaced (code 0.15.1).

**Correction 2026-12-24:** "before any notebook-19 run" is wrong. All 50 runs had already been done at ν/4 on 18 Nov (code 0.15.0)
and were not merged. Sharp Burgers at ν/4: E1 vs C1q 1.139 (3/5), C3q vs C1q **0.728 (1/5, harms)**, D3q vs C3q 0.855 (1/5),
C3q vs E1 0.640 (2/5). Poisson gave the same ratios as the later run. The article now reports this.

**Seeds:** 2000–2004. **Runs per PDE:** E0, E1 (25×25), C1q (6×6), C3q, D3q (5 seeds each).
**2D narrative:** prefer direction-adaptive (D3q) so children stay binary when one axis dominates;
isotropic peak may still yield 2×2 (then D3q ≈ C3q).

| ID | Rule (freeze before run) |
|----|--------------------------|
| B1 | Resolution matters: E1 vs C1q > 1.10 with ≥ 4/5; else B2/B3 become no-harm checks |
| B2 | Rescue: C3q vs C1q > 1.10 with ≥ 4/5 |
| B3 | Sharp Burgers only: C3q/C1q ratio exceeds standard-Burgers 1.63× |
| B4 | Direction: D3q vs C3q > 1.05 with ≥ 4/5 on Sharp Burgers; on Poisson only non-inferior (≥ 1/1.10) |
| B5 | C3q vs E1 reported (the honest “vs paper-size grid”); not silently spun as a win if below threshold |

**Predictions (freeze):** B1–B2 hold on both; B3 and B4 (Sharp Burgers) hold; Poisson mostly 2×2 so D3q ≈ C3q; B5 uncertain.

**Outcome (run 21 Nov 2026, 50 runs, code 0.15.1, T4; verdicts re-computed locally from `final.json`, identical):**

| ID | Sharp Burgers (ν/2) | 2-D Poisson peak |
|----|---------------------|------------------|
| B1 | E1 vs C1q **1.789 (4/5) → resolution matters** | 0.851 (2/5) → does **not** matter (coarse 6×6 is better) |
| B2 | C3q vs C1q **1.865 (4/5) → rescue** (95% CI 1.03–3.38) | no-harm 1.005 (3/5) → **no harm** |
| B3 | 1.865 > 1.63 → **bigger** (point estimate; CI includes 1.63) | n/a |
| B4 | D3q vs C3q 1.029 (3/5) → **not confirmed** (prediction wrong) | 1.011 (3/5) → non-inferior |
| B5 | C3q vs E1 1.042 (2/5), reported: equal to the paper grid with 404 vs 625 cells | 1.180 (4/5), reported (E1 is the worse grid here) |

Predictions: B1 wrong on Poisson; B4 wrong on Sharp Burgers; the rest held.
Not registered, observed: D3q matches C3q with 227 vs 404 cells on Sharp Burgers; on Poisson uniform sampling (E0)
missed the peak on 2/5 seeds (L2RE 2.16, 1.00) while every regional sampler found it on 5/5.

---

## Notebook 21 — many starting grids on Burgers (frozen 2026-12-02; approved before any run)

Professor's suggestion 3 (2 Dec): measure "no grid search needed" on grids beyond coarser/finer. Code 0.16.0.
**Seeds:** 2000–2004 (standard grids already run on these seeds; the new grids are new configurations).
**Grid family (8):** 6×6, 12×12, 25×25 (existing) + the same three shifted by half a cell in x and t (shock inside a
cell on 6×6 / 12×12, on an edge on 25×25; fixed DREIS uses area weights there because of the half-width edge cells)
+ stretched 16×8 and 8×16. Fixed DREIS (`_1`) and ours (`_3`) on each; our caps/depths follow the nearest existing start.

| ID | Rule (freeze before run) |
|----|--------------------------|
| GF1 | Fixed DREIS grid-sensitive: worst/best geo-mean over the 8 grids ≥ 1.30 |
| GF2 | Ours more robust: fixed spread / ours spread ≥ 1.15 |
| GF3 | Random grid (per seed, mean log error over the 8 grids): ours vs fixed > 1.10 with ≥ 4/5 |
| GF4 | Worst grid (per seed): ours vs fixed > 1.20 with ≥ 4/5 |
| GF5 | Grid search (held-out residual selection): a DREIS search first matches one run of ours at k ≥ 2; k reported |

Reported without a rule: shift effect per size for both methods; fixed 16×8 vs 8×16; cells.
**Predictions:** GF1–GF4 hold; GF5 k ≈ 3; shifting changes fixed DREIS at 6×6 by > 10% and ours by < 10%; fixed DREIS
better on 16×8 than on 8×16.
Implementation: `NB21_GRIDS` / `NB21_FAMILY` in `dreis_lab/experiments.py`, `grid_family_report` in `dreis_lab/analysis.py`.

### Outcome (run 2026-12-03, Kaggle T4, code 0.16.1; 80 runs, 50 new; verdicts recomputed locally and identical)

| grid | fixed DREIS | ours | ours vs fixed (wins) | cells fixed / ours |
|------|-------------|------|----------------------|--------------------|
| 6×6 | 5.448e-3 | 3.061e-3 | 1.780 (5/5) | 36 / 329 |
| 12×12 | 5.017e-3 | 3.882e-3 | 1.292 (5/5) | 144 / 454 |
| 25×25 | 3.644e-3 | 3.649e-3 | 0.999 (2/5) | 625 / 1561 |
| 6×6 shifted | 4.771e-3 | 4.105e-3 | 1.162 (5/5) | 49 / 430 |
| 12×12 shifted | 3.521e-3 | 3.236e-3 | 1.088 (5/5) | 169 / 476 |
| 25×25 shifted | 4.332e-3 | 3.785e-3 | 1.145 (5/5) | 676 / 1659 |
| 16×8 | 4.339e-3 | 4.344e-3 | 0.999 (2/5) | 128 / 620 |
| 8×16 | 5.016e-3 | 4.891e-3 | 1.026 (3/5) | 128 / 620 |

* **GF1 HOLDS:** fixed spread 1.547.
* **GF2 NOT met:** fixed spread / ours spread = 1.547 / 1.598 = 0.968. Ours is not less grid-sensitive.
* **GF3 HOLDS:** random grid 1.166 (5/5; CI 1.147–1.184).
* **GF4 NOT met:** worst grid 1.089 (4/5; CI 0.94–1.26), below 1.20.
* **GF5 HOLDS:** a DREIS search first matches one run of ours at k = 3 (k=1 4.46e-3 … k=8 3.30e-3; ours 3.83e-3).
* Reported: shift effect (unshifted/shifted error) 6×6 fixed 1.142 (3/5), ours 0.746 (0/5); 12×12 fixed 1.425 (5/5),
  ours 1.200 (5/5); 25×25 fixed 0.841 (2/5), ours 0.964 (2/5). Fixed 16×8 vs 8×16 1.156 (3/5).
* Predictions: GF1, GF3, GF5 (k ≈ 3), "shift changes fixed 6×6 by > 10%" and "16×8 better than 8×16" right;
  GF2, GF4 and "shift changes ours by < 10%" wrong (shifting raised ours' 6×6 error by 34% on 5/5 seeds).
* Post hoc (no rule): ours hit the cell cap only on the stretched grids (620 of 622), where it gained least. Two-way
  ANOVA on log error (8 grids × 5 seeds): grid effect vs grid×seed noise F = 1.93 (fixed), 1.59 (ours), both p > 0.05
  (F crit 2.36), so the spread statistic is mostly noise for both methods. Ours ≥ fixed on all 8 grids (min 0.999).
  Wall clock per run ours/fixed 0.87–1.14.
* **Paper:** abstract and "What DG-DREIS buys" no longer say that ours stays within 1.11× of the best grid from every
  start; new paragraph + Table `tab:family` in the robustness section; Discussion and Limitations updated.

---

## Notebook 22 — baselines beyond DREIS (frozen 2026-12-02; approved before any run)

Professor's suggestion 4. Code 0.16.1. Seeds 2000–2004. PDEs: Burgers, Sharp Burgers (ν/2), Schrödinger.
**New:** BQ = Hammersley points fixed for the whole run (2,048 = batch; Wu et al. 2023 §2.2.1); BR = RAD
(p ∝ |r|/mean|r| + 1, 2,048 points redrawn every 2,000 steps from the pool; Wu et al. 2023 Eq. 2, their Burgers
setting). Plain mean loss for both. **Existing:** E0, E1, C1q, C3q. h-adaptive collocation (Trynda et al. 2025) will be
added as BH once its exact algorithm is read from the PDF (not available to automated download).

| ID | Rule |
|----|------|
| BL1 | Ours vs fixed quasi-random points: C3q vs BQ > 1.10 with ≥ 4/5, on each PDE |
| BL2 | Ours vs RAD non-inferior: C3q vs BR ≥ 1/1.10 on each PDE (ratio and wins reported either way) |

Reported: every method vs uniform; fixed DREIS vs RAD; BQ vs E0.
**Predictions:** BL1 holds on all three PDEs; BL2 uncertain (RAD also needs no grid; best sampler on Burgers in Wu et al.).

### Outcome (run 2026-12-03, Kaggle T4, code 0.16.1; 90 runs, 34 new; merged into v2_all -> 764)

| PDE | E0 uniform | BQ Hammersley fixed | BR RAD (held set) | E1 DREIS paper grid | C1q DREIS 6×6 | C3q ours |
|-----|-----------|---------------------|-------------------|---------------------|---------------|----------|
| Burgers | 1.134e-2 | 9.335e-2 | 7.246e-2 | 3.644e-3 | 5.448e-3 | 3.061e-3 |
| Sharp Burgers | 5.481e-2 | 5.983e-1 | 2.972e-1 | 1.942e-2 | 3.474e-2 | 1.863e-2 |
| Schrödinger | 4.179e-2 | 2.300e-2 | 4.146e-2 | 2.308e-2 | 2.633e-2 | 2.263e-2 |

* **BL1:** Burgers 30.5 (5/5) HOLDS; Sharp Burgers 32.1 (5/5) HOLDS; Schrödinger 1.016 (3/5) **NOT met**
  (fixed Hammersley points are as good as DREIS there: 1.82× better than uniform).
* **BL2:** non-inferior on all three (23.7, 16.0, 1.83; all 5/5).
* Predictions: BL1 on all three PDEs wrong (Schrödinger). BL2 "uncertain" — met, but see below.
* **The BR baseline did not work** (diagnosed after the run): on Burgers it is 6.4× worse than uniform (0/5) and on
  Sharp Burgers 5.4× (0/5); on seed 2000 it ends at 28% error with the IC loss 17× above uniform's. RAD's density
  and code follow Wu et al. Eq. 2 / Algorithm 2 (k = c = 1, 2,048 points replaced every 2,000 steps), but their
  training differs in two verified ways (arXiv 2207.10289 v1, §2.1 and §3.3): boundary/initial conditions are
  enforced exactly (loss = PDE residual only), and each resampled set is trained with 1,000 Adam + 1,000 L-BFGS
  steps; they also find Random-R insensitive to the period only below 100 steps and report RAD 0.02% vs Random-R
  1.69% on Burgers (Table 2). Our protocol is Adam-only with soft IC/BC and resamples every step for all other
  methods. BR also used ~62 residual evaluations per step against DREIS's 1,500.
  **The BL2 ratios (24×, 16×) are therefore not evidence that ours beats RAD and are not claimed.**
* Fixed Hammersley (BQ) is 8–11× worse than uniform on both Burgers problems, the same direction as Wu et al.
  (Hammersley 3.0% vs Random-R 1.7%), larger because there is no L-BFGS; it is a faithful literal baseline.
* Follow-up: notebook 22b (protocol-matched RAD, BRs), rules below, awaiting approval.

---

## Notebook 22b — RAD matched to our protocol (frozen 2026-12-03; approved before any run)

BRs: RAD density (k = c = 1) recomputed on the 131k pool every 100 steps (~1,300 residual evaluations per step),
fresh batch of 2,048 drawn from it every step (with replacement), plain mean. Code 0.16.2. Seeds 2000–2004.
Existing: E0, E1, C1q, C3q, BR.

| ID | Rule |
|----|------|
| RB0 | The baseline works: BRs vs E0 > 1.10 with ≥ 4/5 per PDE (else that PDE's RAD comparison is reported, not called fair) |
| RB1 | Ours vs RAD non-inferior: C3q vs BRs ≥ 1/1.10 on each PDE |
| RB2 | Ours vs RAD superior: C3q vs BRs > 1.10 with ≥ 4/5 on each PDE |

Reported: E1 vs BRs; BRs vs BR; probe evaluations per step; wall clock.
**Predictions:** RB0 holds on Burgers and Sharp Burgers, uncertain on Schrödinger; RB1 holds on Schrödinger,
uncertain on both Burgers problems; RB2 holds on none.
Implementation: `RADSampler(rad_stream=True)`, `EXPERIMENTS["BRs"]`, `rad_stream_report` in `dreis_lab/analysis.py`.

### Outcome (run 2026-12-03, Kaggle T4, code 0.16.2; 90 runs, 15 new; verdicts recomputed locally and identical; v2_all -> 779)

| PDE | E0 | BR | BRs | C3q | BRs vs E0 | C3q vs BRs |
|-----|----|----|-----|-----|-----------|------------|
| Burgers | 1.134e-2 | 7.246e-2 | 2.288e-2 | 3.061e-3 | 0.496 (0/5) | 7.47 (5/5) |
| Sharp Burgers | 5.481e-2 | 2.972e-1 | 6.419e-2 | 1.863e-2 | 0.854 (1/5) | 3.45 (5/5) |
| Schrödinger | 4.179e-2 | 4.146e-2 | 6.303e-2 | 2.263e-2 | 0.663 (0/5) | 2.79 (5/5) |

* **RB0 NOT met on all three PDEs:** the protocol-matched RAD is still worse than uniform sampling. By the rule, no RAD
  comparison is called fair; RB1/RB2 "hold" mechanically and are **not claimed**.
* Predictions: RB0 on Burgers/Sharp wrong; RB2 "holds on none" wrong as stated (mechanically met, but void by RB0).
* BRs vs BR: 3.17 (Burgers), 4.63 (Sharp) better; 0.66 on Schrödinger (fresh batch worse than held set there).
* Post hoc diagnosis (seed 2000, final networks): the RAD density is mild (max ε/mean 20 on Burgers, 10 on
  Schrödinger; ESS 75–88% of the pool; 99% unique points per batch), so it is not a sampling degeneracy. BRs lags
  early (Burgers error 0.69 / 0.38 at 2.5k / 7.5k steps vs 0.31 / 0.07 uniform; IC loss 3–5× higher) and catches up
  only partly. Untested hypothesis: unweighted residual resampling changes the objective relative to soft IC/BC terms;
  DREIS's importance weights do not.
* **Decision:** no third RAD variant. Paper: "Other samplers" paragraph (end of Reproducing DREIS) says RAD did not
  work in our protocol and nothing is claimed against it; Limitations names the open comparison under RAD's own
  protocol (exact constraints, L-BFGS).

---

## Archived: direction-adaptive confirmation (do not move goalposts)

**Source:** notebook 13, rules fixed 2026-10-14, Burgers fresh seeds 2010–2014.
Printed again by notebook 20 before any seed-extension run.

| ID | Archived rule |
|----|---------------|
| C1 | D3q vs C3q > **1.05** with ≥ 4/5 wins on seeds 2010–2014 |
| C2 | D3 vs E3 > **1.05** with ≥ 4/5 wins (equal cell budget) |
| C3 | D3q vs E1 > 1.10 with `_need(n)` wins over seeds 2000–2014 (stretch) |

**Historical outcome:** C1 narrowly missed (~**1.045** vs 1.05) on the confirmation cohort.
That stays a **MISS**. Do not re-label it as a win after the fact.
C2 **passed** (D3 vs E3 1.098, 5/5 on 2010–2014; 1.095, 15/15 pooled): this is the "9.5% at equal cell count,
confirmed on fresh seeds" in the paper. C3 failed (D3q vs E1 1.045, 8/15). Re-checked 22 Nov from `results/v2_all`.

**If adding a new primary metric** (e.g. equal-error cell efficiency, wall-time-normalised
accuracy): register it as a **new rule ID** with justification in this file **before** any
re-run. Do not replace or soften C1’s 1.05 threshold.

---

## Notebook 20 — Schrödinger rescue → 10 seeds (frozen 2026-11-18)

Existing claim: C3q vs C1q on Schrödinger ≈ 1.16× on seeds 2000–2004 (5/5).
Extension: run C1q and C3q on Schrödinger seeds **2005–2009**.

| ID | Rule (freeze before run) |
|----|--------------------------|
| S1 | On pooled seeds 2000–2009 (10), C3q vs C1q > 1.10 with ≥ **8/10** wins |
| S2 | On fresh block 2005–2009 alone, C3q vs C1q > 1.10 with ≥ 4/5 wins (replication) |

Narrow misses stay misses. Do not drop seeds post hoc.

---

## Failed / narrow rules (do not convert to wins)

Examples already in the draft that stay **misses**:

- Direction-adaptive fresh-seed gain **1.045** vs confirmation threshold **1.05** (archived above).
- Grid-sensitivity “within 10% of best fixed grid from every start” missed at 12×12 (0.905 vs 0.909).
- Early “1.19× over DREIS on its own grid” collapsed to ~0.99 on fresh seeds — not claimed.

When a new primary metric is needed, register it **before** the run with justification;
do not re-label old failed thresholds after the fact.

**Notebook 20 outcome (run 22 Nov 2026; 10 new runs, Schrödinger C1q/C3q seeds 2005–2009, code 0.15.1, T4):**
S1 pooled 2000–2009: C3q vs C1q **1.170 (10/10)**, 95% CI 1.152–1.187 → **HOLDS**.
S2 fresh 2005–2009: **1.176 (5/5)**, CI 1.143–1.211 → **HOLDS** (replication).
Verdicts re-computed locally from `final.json` (identical). The prior runs bundled in the zip are byte-identical to
`results/v2_all`.

---

## Notebook 23 — benefit-ranked splitting and the probe-staleness bonus (frozen 2026-12-03; approved before any run)

Professor's suggestions 1 and 2 (2 Dec). Code 0.17.0. Seeds 2000–2004. New runs: 40.

**Part 1 (C3b):** C3q, but each grid event adds as many cells as the hot rule would (3 per hot, persistent leaf with
depth left, capped by L_max) and fills that budget greedily with the leaves and shapes (x half, t half, 2×2) of
largest estimated benefit per added cell, B = A√mean f² − Σ_children A_ch√mean_ch f², f = r², from the probes since the
last grid event (per-quadrant sums; ≥ 16 probes per quadrant; per-axis depth limit D_max as D3q). **Cell cap =
C3q's mean final cell count on seeds 2000–2004** (Burgers 329, Sharp Burgers 404, Schrödinger 352): a CPU pilot
(Burgers seed 2000, 12k steps) without it grew to 420 cells by step 10k against C3q's 282 and was still growing,
because halvings add 1 cell each and leave depth on the other axis. PDEs: Burgers, Sharp Burgers, Schrödinger.

| ID | Rule |
|----|------|
| BB1 | Better: C3b vs C3q > 1.10 with ≥ 4/5, per PDE |
| BB2 | No harm: C3b vs C3q ≥ 1/1.10, per PDE |

Reported: C3b vs D3q, C3b vs E1, cells, split shapes.

**Part 2 (Xs):** leaves unprobed for ≥ 10 steps (1/(1 − β_E)) are probed first, oldest first, up to 25% of B_R = 200.
Pairs: Burgers E4, F1, F3; Schrödinger E4, F3.

| ID | Rule |
|----|------|
| ST1 | Better: Xs vs X > 1.10 with ≥ 4/5, per pair |
| ST2 | No harm: Xs vs X ≥ 1/1.10, per pair |

Reported: Xs vs E1; probe gaps (median / max, share > 10 steps) for the bonus runs.
**Predictions:** BB1 fails on all three PDEs; BB2 holds on all three; C3b splits mostly by halving, x more than t on the
two Burgers problems. ST1 fails on all five pairs; ST2 holds on all five; the bonus lowers the longest probe gap.
Implementation: `split_rank="benefit"`, `stale_age`, `stale_frac` in `RunConfig`; `RegionalSampler.split_benefits`,
`_benefit_choice`, `select_regions`; `nb23_report` in `dreis_lab/analysis.py`; tests `tests/test_notebook23.py`.

### Outcome (run 2026-12-04, Kaggle T4, code 0.17.0; 110 runs, 40 new; verdicts recomputed locally and identical; v2_all -> 819)

| PDE | C3q | C3b | C3b vs C3q | C3b vs D3q | cells C3q / C3b / D3q | C3b shapes x / t / 2×2 |
|-----|-----|-----|------------|------------|-----------------------|------------------------|
| Burgers | 3.061e-3 | 2.886e-3 | 1.061 (4/5; CI 1.00–1.12) | 0.981 (3/5) | 329 / 329 / 176 | 119 / 164 / 3 |
| Sharp Burgers | 1.863e-2 | 1.895e-2 | 0.983 (2/5) | 0.955 (3/5) | 404 / 404 / 227 | 147 / 210 / 3 |
| Schrödinger | 2.263e-2 | 2.204e-2 | 1.027 (5/5; CI 1.01–1.04) | 1.017 (3/5) | 352 / 352 / 209 | 135 / 173 / 4 |

| pair | X | Xs | Xs vs X | Xs median / max probe gap, share > 10 steps |
|------|---|----|---------|---------------------------------------------|
| E4 Burgers | 3.713e-3 | 3.602e-3 | 1.031 (2/5) | 8.0 / 25, 0.39 |
| F1 Burgers | 3.873e-3 | 3.934e-3 | 0.985 (3/5) | 39.8 / 5291, 0.83 |
| F3 Burgers | 3.591e-3 | 3.532e-3 | 1.017 (3/5) | 10.6 / 60, 0.51 |
| E4 Schrödinger | 2.410e-2 | 2.524e-2 | 0.955 (2/5) | 6.0 / 19, 0.28 |
| F3 Schrödinger | 2.373e-2 | 2.438e-2 | 0.973 (3/5) | 9.4 / 30, 0.46 |

* **BB1 NOT met** on all three PDEs; **BB2 no harm** on all three. **ST1 NOT met** on all five pairs; **ST2 no harm**
  on all five.
* Predictions: BB1/BB2/ST1/ST2 right; "mostly halvings" right (99%); "x more than t on Burgers" **wrong** (t 58%).
  "The bonus lowers the longest gap": not testable exactly, the runs without the bonus do not log probe ages.
* **Defect found after the run (does not change the verdicts):** the probe allocation has no per-leaf minimum
  (`min_probe = 0`, as in DREIS), so a selected leaf with tiny p can get 0 probe points; its age then never resets and
  it keeps one of the 50 bonus slots. Seen in 2 of 25 bonus runs (F1s seed 2001: max gap 26,015 steps; F3s seed 2000:
  165); the other 23 runs had max gaps of 19–124 steps. E4s, with no stuck leaf, is also not better (1.031, 2/5).
  A fix would reset the age only for leaves that received probes and skip zero-allocation leaves in the bonus.
* **Paper:** third paragraph of §"Refining the split rule and the sampling signal" (oracle numbers + both tests).

## Notebook 24 — h-adaptive collocation baseline (frozen 2026-12-04; approved before any run)

Transcribed from Trynda et al. 2025 (J. Comput. Sci. 91, 102684; Listings 1–3, Sec. 4.2, 8): mesh rebuilt from the
coarse mesh at every adaptation, elements broken 2×2 while mean r² > 10⁻³ (2-D tolerance) down to depth 3; element
probability ∝ residual L2 norm; uniform inside; no weights. BH: population of 2,048 held for 1,000 steps (as
published). BHs: adapted every 100 steps, fresh batch every step. Both from the C3q coarse start. Code 0.18.0.
Seeds 2000–2004. Existing: E0, E1, C1q, C3q, BR, BRs.

| ID | Rule |
|----|------|
| BH0 | The baseline works: BH or BHs vs E0 > 1.10 with ≥ 4/5 per PDE (else that PDE's comparison is reported, not called fair) |
| BH1 | Ours non-inferior: C3q vs the more accurate working variant ≥ 1/1.10 on each PDE where BH0 holds |
| BH2 | Ours superior: C3q vs the more accurate working variant > 1.10 with ≥ 4/5 on those PDEs |

Reported: E1 vs BH/BHs; BHs vs BH; C3q vs each; cells; probe evaluations per step; wall clock.
Pilot before the rules (CPU, Burgers seed 2000, 6k of 40k steps; nothing changed after it): ~1,500 of 2,304 cells
refined; error at 6k BH 0.49, BHs 0.19, uniform 0.10, C3q 0.12.
**Predictions:** BH0 fails for BH on all PDEs; uncertain for BHs on all; where a variant works, BH1 holds and BH2
holds on both Burgers problems, uncertain on Schrödinger.
Implementation: `HAdaptiveSampler`, `EXPERIMENTS["BH"/"BHs"]`, `nb24_report` in `dreis_lab/analysis.py`;
tests `tests/test_notebook24.py`.

### Result (run 4 Dec on Kaggle T4, code 0.18.0; 30 new runs; recomputed locally from `results/results_nb24.zip`)

| PDE | E0 | BH | BHs | BH vs E0 | BHs vs E0 | C3q vs BH | C3q vs BHs | BHs vs BH | mean cells BH / BHs |
|-----|----|----|-----|----------|-----------|-----------|------------|-----------|---------------------|
| Burgers | 1.134e-2 | 8.425e-2 | 2.718e-2 | 0.135 (0/5) | 0.417 (0/5; CI 0.34–0.52) | 27.5 (5/5) | 8.88 (5/5) | 3.10 (5/5) | 406 / 62 |
| Sharp Burgers | 5.481e-2 | 4.660e-1 | 1.464e-1 | 0.118 (0/5) | 0.374 (0/5; CI 0.26–0.54) | 25.0 (5/5) | 7.86 (5/5) | 3.18 (5/5) | 1353 / 369 |
| Schrödinger | 4.179e-2 | 3.733e-1 | 2.727e-1 | 0.112 (0/5) | 0.153 (0/5; CI 0.11–0.21) | 16.5 (5/5) | 12.0 (5/5) | 1.37 (4/5) | 275 / 164 |

* **BH0 NOT met** for either variant on any PDE (0/30 seeds better than uniform). By the rule, the h-adaptive
  comparison is reported but not called fair; **BH1 and BH2 are not evaluated.**
* Predictions: "BH0 fails for BH" right on all three; BHs was "uncertain" and failed on all three. BH1/BH2
  predictions untestable.
* Reported: fixed DREIS E1 vs BH 23.1 / 24.0 / 16.2×, vs BHs 7.5 / 7.5 / 11.8× (all 5/5).
* Post hoc diagnostics (not ruled): with the absolute tolerance 10⁻³, the BHs mesh on Burgers shrank back to the
  coarse 36 cells by the end on 2 of 5 seeds (no element above tolerance); on the other PDEs the final meshes keep
  100–1,500 cells refined to depth 3. Like RAD (nb 22/22b), both variants resample without importance weights and
  lose to uniform sampling under our soft-constraint, Adam-only protocol; which difference causes this is untested.
* **Paper:** §VI-A "Other samplers" (RAD and h-adaptive in one sentence pair), Limitations, Table `tab:related` (merge
  column: "rebuild"), run count 849.

## Notebook 25 — reproduction on 5 seeds (written 2026-12-05; approved by the user 2026-12-05, committed before any run)

Professor's critique 6 of 18 Nov: the KdV, Allen–Cahn and VCMS-FL rows of Table `tab:repro` were one seed. New runs:
E0 (uniform) seeds 2001–2004 and E1 (DREIS, paper grid) seeds 2003–2004 on the three PDEs (18 runs); existing E0
seed 2000, E1 seeds 2000–2002 (`kaggle/results_prior_nb25.zip`). Code 0.19.0. One-seed gains so far: KdV 1.72,
Allen–Cahn 0.87, VCMS-FL 1.14 (Yu et al.: 1.01, 2.16, 2.70).

| ID | Rule |
|----|------|
| RA1 | Per PDE, DREIS beats uniform: E1 vs E0 > 1.10 with ≥ 4/5 |

Reported: 5-seed ratio with 95% CI next to Yu et al.'s value (inside / outside the CI). Table `tab:repro` takes the
5-seed values whatever the outcome.
**Predictions:** RA1 holds on KdV, fails on Allen–Cahn and VCMS-FL; Yu et al.'s ratio outside our CI on all three.

**Dropped before the rules (critique 4, 2-D rescue):** `PoissonRing`, u = tanh((r − 0.5)/δ) on [−1, 1]², CPU pilot
seed 2000, 10k of 20k steps, selection rule written before any result (δ = 0.02 if 25×25 beats 6×6 by ≥ 1.3× with
L2RE < 0.1, else δ = 0.01 under the same test, else no test). δ = 0.02: 25×25 0.135, 6×6 0.093, ours 0.092 (69 cells);
δ = 0.01: no method trained (0.64–0.76). Neither passed, so no 2-D rescue test is run; critique 4 stays partly answered.
Implementation: `NB25_REPRO_*` in `experiments.py`, `nb25_report` in `analysis.py`, `tests/test_notebook25.py`.

**Result (5 Dec 2026, 18 new runs merged, `results/v2_all` 849 → 867):**

| PDE | E0 geo-mean | E1 geo-mean | E1 vs E0 (wins) [95% CI] | Yu et al. | RA1 |
|---|---|---|---|---|---|
| KdV | 2.536e-2 | 2.234e-2 | 1.135 (3/5) [0.77, 1.67] | 1.01 (inside CI) | not met |
| Allen–Cahn | 8.969e-3 | 8.929e-3 | 1.004 (2/5) [0.88, 1.15] | 2.16 (outside) | not met |
| VCMS-FL | 1.773e-3 | 1.863e-3 | 0.951 (2/5) [0.78, 1.16] | 2.70 (outside) | not met |

Predictions: RA1 failing on Allen–Cahn and VCMS-FL was right; RA1 holding on KdV was **wrong** (the one-seed 1.72 was
seed noise; 3/5, CI includes 1). Yu et al. outside our CI: right on Allen–Cahn and VCMS-FL, **wrong** on KdV (1.01 is
inside). Table `tab:repro` now has five seeds on every row; "Reproducing DREIS" adds that DREIS is within seed noise of
uniform sampling on these three problems. Critique 6 is answered.

---

## Notebook 26 — Sharp Burgers rescue on 10 fresh seeds (written 2026-12-06; committed and pushed in e4b91bc before any run)

Professor's review of 6 Dec: "only five seeds for many experiments; pre-registration and threshold failures raise
concerns". The weakest headline result is the Sharp Burgers rescue (nb 19: C3q vs C1q 1.865, 4/5, CI 1.03–3.38).
New runs: E1 (25×25), C1q (6×6), C3q (ours from 6×6) on `burgers_sharp`, seeds **2015–2024** (never used before),
30 runs, code 0.20.0, same configurations as nb 19. Verdicts use the fresh seeds only; nb 19 verdicts stay as recorded.

| ID | Rule |
|----|------|
| RC1 | Resolution matters: E1 vs C1q > 1.10 with ≥ 8/10 |
| RC2 | Rescue confirmed (primary): C3q vs C1q > 1.10 with ≥ 8/10 |
| RC3 | Ours matches the paper grid: C3q vs E1 ≥ 1/1.10 |

Reported: fresh-seed and pooled 15-seed ratios with 95% CIs; C3q cells.
**Predictions:** RC1, RC2 hold; RC3 holds (uncertain); fresh rescue ratio below 1.865 but CI excludes 1.
Public registration: not done (the user decided against OSF on 2026-12-07). The rules were committed and pushed in e4b91bc (2026-12-06 12:23 IST); the earliest result files are stamped 12:06 UTC (nb27) and 15:50 UTC (nb26), i.e. 17:36 and 21:20 IST, assuming Kaggle's UTC clock. The printed report headers of both notebooks said "registered publicly"; that wording was changed in the code after the runs because no OSF registration was made. Implementation: `NB26_*` in `experiments.py`, `nb26_report`
in `analysis.py`, `tests/test_notebook26.py`.

---

### Outcome (run 2026-12-06, Kaggle T4, code 0.21.0 bundle; 30 new runs; recomputed locally, identical; v2_all 898 → 928)

The Kaggle report could not see seeds 2000–2004 (not in the notebook's input), so its "original" and "pooled" columns
were empty / fresh-only; the local recomputation below includes them. Verdicts use the fresh seeds only, as registered.

| Rule | Fresh 2015–2024 | Original 2000–2004 | All 15 | Verdict |
|------|-----------------|--------------------|--------|---------|
| RC1 E1 vs C1q | 1.857 (9/10) [1.52, 2.26] | 1.789 (4/5) | 1.834 (13/15) [1.46, 2.30] | **HOLDS** |
| RC2 C3q vs C1q | 1.180 (8/10) [0.80, 1.75] | 1.865 (4/5) | 1.374 (12/15) [1.01, 1.87] | **HOLDS** (primary) |
| RC3 C3q vs E1 | 0.635 (1/10) [0.41, 0.98] | 1.042 (2/5) | 0.749 (3/15) [0.54, 1.03] | **NOT met** |

C3q mean cells 400 (fresh). Per-seed C1q/C3q (fresh): 1.11, 1.67, 1.42, 0.37, 1.12, 1.37, 1.82, 1.42, 0.58, 2.34
(seeds 2018 and 2023: ours 2.7x and 1.7x worse than the fixed coarse grid).
Predictions: RC1 right; RC2 right by the rule, but "CI excludes 1" **wrong** (0.80–1.75); the ratio did fall below 1.865
(regression to the mean, right); RC3 **wrong**. Paper: Table tab:coarse sharp row now 15 seeds (1.83 / 1.37 / 0.75);
abstract says the hand-tuned grid is matched on Burgers and Schrödinger only; the sharp rescue is called partial and
unstable across seeds. fig:rescue regenerated (sharp point 1.37 vs 1.74 predicted by the line, below it; fit slope
0.94, r 0.95 after the nb25 KdV seeds; KdV row of tab:coarse 1.09 [0.82, 1.43] on 5 seeds).

## Notebook 27 — (x, y, t): octree vs direction-adaptive splitting (written 2026-12-06; committed and pushed in e4b91bc before any run)

Professor's review of 6 Dec: "All benchmarks are 1-D; higher-dimensional scalability is untested." New code (0.21.0):
`GridND` (d-dimensional regions, face-contact adjacency; in 2-D it reproduces `Grid` exactly, tested),
`RegionalSamplerND`, `pdes_nd` (2-D Burgers with exact front, moving-peak heat equation), `trainer_nd`.
Methods: T0 uniform, T1 fixed fine 12³, T1c fixed coarse 3³, T3o ours octree from 3³, T3k ours direction-adaptive
from 3³ (cap 1,728 cells, depth ≤ 3 per axis). Candidates burgers2d_R400, burgers2d_R1000, heatpeak_s0.05 (the
candidate list was set before registration after a CPU smoke run showed R = 100 gives a front as wide as a coarse cell;
no method comparison was made in that smoke run).

Step 1 (seed 1999): T1 and T1c per candidate; pass = T1 beats T1c by ≥ 1.3× with T1 L2RE < 0.1; largest ratio wins;
otherwise the trained candidate with the largest ratio, with H2–H3 as no-harm checks; none trained → no step 2.
Step 2 (seeds 2000–2004, 25 runs):

| ID | Rule |
|----|------|
| H1 | T1 vs T1c > 1.10 with ≥ 4/5 (else H2–H3 become no-harm checks) |
| H2 | Rescue, octree: T3o vs T1c > 1.10 with ≥ 4/5 |
| H3 | Rescue, direction-adaptive: T3k vs T1c > 1.10 with ≥ 4/5 |
| H4 | 2^d cost: T3k cells ≤ 0.75 × T3o cells and T3k vs T3o ≥ 1/1.10 |
| H5 | T3o vs T1 ≥ 1/1.10; T3k vs T1 ≥ 1/1.10 (separately) |

**Predictions:** a Burgers candidate is selected; H1–H4 hold; H5 holds for T3k, uncertain for T3o; ours < 15% more
time per run than fixed DREIS. Implementation: `NB27_*` in `experiments.py`, `nb27_select`/`nb27_report` in
`analysis.py`, `tests/test_notebook27.py`.

### Outcome (run 2026-12-06, Kaggle T4, code 0.21.0; 31 new runs; report recomputed locally and identical; v2_all 867 → 898)

Step 1 (seed 1999): no candidate passed. T1c/T1 = 0.992 (burgers2d_R400), 1.000 (burgers2d_R1000), 0.984
(heatpeak_s0.05); T1 L2RE 4.0e-4, 4.9e-4, 5.4e-2. Selected **burgers2d_R1000 in no-harm mode** (largest ratio among
trained candidates). Step 2 (seeds 2000–2004), geo-mean L2RE: T0 5.12e-4, T1 5.10e-4, T1c 5.23e-4, T3o 5.38e-4,
T3k 5.27e-4. Mean cells T3o 1,207, T3k 639. Mean train time (min): T0 10.7, T1 15.1, T1c 15.0, T3o 15.2, T3k 14.3.

| Rule | Result | Verdict |
|------|--------|---------|
| H1 T1 vs T1c | 1.026 (4/5) [0.99, 1.06] | **NOT met** (so H2–H3 are no-harm checks) |
| H2 T3o vs T1c | 0.973 (0/5) [0.95, 1.00] | no harm (≥ 1/1.10) |
| H3 T3k vs T1c | 0.992 (2/5) [0.97, 1.01] | no harm |
| H4 cells T3k/T3o 0.529; T3k vs T3o 1.019 (4/5) | | **HOLDS** |
| H5 T3o vs T1 | 0.949 (0/5) [0.93, 0.97] | holds (non-inferior), but lower on every seed |
| H5 T3k vs T1 | 0.967 (1/5) [0.94, 1.00] | holds (non-inferior) |
| (no rule) T1 vs T0 | 1.004 (2/5) [0.95, 1.06] | DREIS = uniform here |

Predictions: "a Burgers candidate is selected" — yes, but no candidate was grid-sensitive (wrong in substance);
H1–H3 rescue predictions **wrong** (nothing to rescue: every sampler reaches ~5e-4); H4 right, but its stated reason was
wrong: over the 5 T3k runs 633 splits halved 1 axis, 235 halved 2 and 246 halved 3 (the front moves in t as well, all
axes reach depth 3); H5 right for both; time prediction right (ours ≤ fixed DREIS; fixed DREIS +41% over uniform).
Paper claim: the d-dimensional method runs and does no harm at no extra cost; rescue in 3-D is **untested** (no
grid-sensitive 3-D problem found). T3o's consistent 5% deficit vs T1 is reported, not hidden by the margin.


## Notebook 28 — a 3-D problem where the grid limits accuracy (written 2026-12-07; registered publicly on Zenodo and committed before any run)

Professor's review of 7 Dec. New code (0.22.0): `GridND._adjacency_fast` (sort-based face adjacency, identical to the
all-pairs version, tested; 4-D 8,776 cells 0.075 s vs 18.9 s, 52,786 cells 0.67 s; `paper_final/scripts/nd_cost_benchmark.json`),
`pdes_nd.Shock3D` (Burgers shock forming inside (x, y, t), exact Cole-Hopf reference), configurations V0/V1/V1c/V3o/V3k,
`nb28_select`/`nb28_report`, `tests/test_notebook28.py`. Pool sizing measured in `scripts/nd_pool_points.py`
(notebook 27: smallest cells held ~19 points; every run had cells at the n_child = 8 floor).
Public registration: Zenodo, DOI 10.5281/zenodo.24948177 (https://doi.org/10.5281/zenodo.24948177), published 2026-12-07 18:36 UTC; files identical to `docs/osf/nb28_registration.md` and `nb29_registration.md` (checked byte for byte). OSF project creation was not accessible to the user, so Zenodo was used as the public registry.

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

### Outcome (run 2026-12-08, Kaggle T4, code 0.22.0; 12 new runs, pilot only; v2_all 928 → 940)

| candidate | seed 1998 V1 / V1c / ratio | seed 1999 V1 / V1c / ratio | geo-mean | pilot |
|-----------|----------------------------|----------------------------|----------|-------|
| shock3d_x | 4.52e-3 / 5.05e-3 / 1.117 | 4.39e-3 / 6.10e-3 / 1.390 | 1.246 | **does not pass** |
| shock3d_diag | 4.76e-3 / 4.80e-3 / 1.009 | 5.15e-3 / 4.11e-3 / 0.798 | 0.897 | **does not pass** |
| shock3d_diag_sharp | 1.38e-2 / 1.78e-2 / 1.294 | 1.30e-2 / 1.55e-2 / 1.193 | 1.242 | **does not pass** |

Ratios recomputed locally from results/v2_all (robust L2RE) and identical to the Kaggle report. V1 < 0.1 everywhere;
no candidate beat V1c by ≥ 1.3× on both seeds. **SELECTED: none; step 2 (H1–H5, 50 runs) not run**, as registered.
Predictions: "at least one candidate passes" **wrong**; H1–H5 and the time prediction **untested**.
Paper claim: two pre-specified searches (notebook 27, git; notebook 28, Zenodo) found no grid-limited 3-D problem among six
candidates; whether ours rescues a coarse grid in 3-D remains **untested**. shock3d_x and diag_sharp (≈1.25×, each
missing on one seed) are misses and are not followed up under these rules; any new 3-D test needs new rules, registered
before it runs.

## Notebook 29 — abstract claims to 10–15 seeds (written 2026-12-07; registered publicly on Zenodo and committed before any run)

Existing configurations only. The earlier runs the report pairs with are shipped as `kaggle/results_prior_nb29.zip`
(`scripts/make_prior_zip.py`, 140 runs) so the Kaggle report is complete (notebook 26's was not).
Public registration: Zenodo, DOI 10.5281/zenodo.24948177 (https://doi.org/10.5281/zenodo.24948177), published 2026-12-07 18:36 UTC; files identical to `docs/osf/nb28_registration.md` and `nb29_registration.md` (checked byte for byte). OSF project creation was not accessible to the user, so Zenodo was used as the public registry.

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

### Outcome (run 2026-12-08, Kaggle T4, code 0.22.0; 65 new runs; report recomputed locally and identical; v2_all 940 → 1,005)

| Rule | New seeds | Earlier | Pooled | Verdict |
|------|-----------|---------|--------|---------|
| Q1a C3q vs A_lit (Burgers) | 2.773 (10/10) [2.30, 3.35], 2000–2009 | 2.139 (5/5), 2010–2014 | 2.543 (15/15) [2.19, 2.95] | **HOLDS** |
| Q1b C1q vs A_lit (Burgers) | 1.636 (10/10) [1.41, 1.90] | 1.426 (5/5) | 1.563 (15/15) [1.39, 1.76] | **HOLDS** |
| Q2 C3q vs E1 (Schrödinger) | 1.181 (4/5) [0.87, 1.61], 2005–2009 | 1.019 (3/5) | 1.097 (7/10) [0.96, 1.26] | **HOLDS** (non-inferior; CI wide) |
| Q3a GF3 random grid | 1.164 (5/5) [1.10, 1.23], 2005–2009 | 1.166 (5/5) | 1.165 (10/10) [1.14, 1.19] | **HOLDS** |
| Q3b never worse, 8 grids, 10 seeds | — | — | lowest 25x25 0.942 (4/10) [0.86, 1.03] | **HOLDS** (inside the margin) |

Reported, not new rules (new seeds / 10 seeds): GF1 spread 1.960 / 1.711 (holds); GF2 1.209 / 1.093 (holds on the new
seeds only); GF4 1.136 (4/5) / 1.113 (8/10) [0.99, 1.25] NOT met; GF5 k = 2 / k = 3 (holds). Shift 6x6: ours shifted vs
unshifted 0.768 (1/10) over ten seeds (+30% error).
Labels: Q1a, Q1b, Q2 confirmatory (unseen seeds); Q3a, Q3b exploratory (3 of 8 grids had the new seeds before the rule).
Predictions: Q1a, Q1b, Q2, Q3a (ratio lower than 1.17: 1.164, right) and Q3b right; "GF2 fails again" **wrong on the new
seeds** (1.209), right over ten (1.093).
Post hoc (no rule): with E1 on 2005–2009, the Schrödinger 6x5 grid costs fixed DREIS 1.004 on those seeds (C1q vs E1
0.877 on 2000–2004 → 0.938 over 10, CI 0.81–1.08); the rescue fit (Fig. rescue) moves from slope 0.94, r = 0.95 to 0.92,
r = 0.93. Paper: abstract and family section now on 10 seeds; "never worse" → "never more than 10% worse (lowest 0.94)".
