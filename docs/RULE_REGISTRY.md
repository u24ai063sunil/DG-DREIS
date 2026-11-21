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

---

## Notebook 19 — sharp / localised PDEs (frozen 2026-11-18)

**PDEs:** Sharp Burgers (ν/4 = 0.0025/π); 2D Poisson peak (−Δu = f, u = exp(−r²/ε), ε = 0.005).

**Amendment 2026-11-19, before any notebook-19 run:** Sharp Burgers uses **ν/2 = 0.005/π**. Reason: a CPU pilot
(E1 and C3q, seed 2000, 10k steps) showed the PINN does not train at ν/4 under our protocol (L2RE 0.41 and 0.40, initial
condition not fitted); at ν/2, E1 reached 0.061 and was still falling. The pilot checked trainability only (no
method comparison). Rules B1–B5 and the seeds are unchanged; B3 still compares with standard Burgers' 1.63×. The
ν/4 reference was also inaccurate (Gauss–Hermite quadrature, 0.39% L2) and has been replaced (code 0.15.1).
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
