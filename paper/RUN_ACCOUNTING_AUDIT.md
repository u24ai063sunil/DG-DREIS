# Master Run-Accounting and Execution Ledger Audit

## 1. Executive Summary & Verification Status
The supplementary material catalogs **570 controlled experimental runs** conducted under standardized Protocol v2 (564 executed on NVIDIA Tesla T4 GPUs and 6 executed on CPU for hardware invariance).

We audited these runs directly against the repository's master metric database (`report_build/metrics.json`), the complete test suite in `tests/`, and the 19 research notebooks (`notebooks/00_setup.ipynb` through `notebooks/16_hardware_check.ipynb`).

- **Master Ledger Totals in `report_build/metrics.json`:**
  - `n_v2`: **570** (Exact match with manuscript)
  - `n_cpu`: **6** (Exact match with manuscript)
  - `n_runs`: **602** (Includes 32 exploratory preliminary/Protocol-v1 runs)
  - Total cumulative compute: **262.66 GPU/CPU wall-clock hours**

---

## 2. Notebook-by-Notebook Production Run Accounting

The 570 Protocol-v2 production runs are partitioned across the research notebooks as follows:

| Notebook ID | Benchmark PDE(s) | Sampler Configurations / Evaluated Variants | Seed Population | Physical Runs | Execution Hardware | Scope & Notes |
|:---|:---|:---|:---:|:---:|:---:|:---|
| `nb04` | All 6 PDEs | Tuned grids ($L_0$), samplers E0, E1, E12a | 2000 | 18 | Tesla T4 | Baseline reproduction & protocol verification |
| `nb05` | Burgers, VCMS-SD | Tuned grids, samplers E0, E1, E3, E4, E5 | 2000–2004 | 48 | Tesla T4 | Multi-seed variance & baseline stability |
| `nb06` | Burgers, VCMS-SD | $2\times$ coarser start (C1, C3, E1, E3, E5, E6) | 2000–2004 | 30 | Tesla T4 | Coarse-start exploratory rescue |
| `nb07` | AC, NLS, VCMS-FL, KdV | $2\times$ and $4\times$ coarser initial starts | 2000–2002 / 2004 | 43 | Tesla T4 | Cross-PDE coarse-grid exploration |
| `nb08` | Burgers, NLS | $6\times 6$ start (C1q, C3q, E4, E1, M1) | 2005–2009 | 30 | Tesla T4 | Fresh-seed confirmation & probe coverage |
| `nb09` | Burgers | Full probe coverage, probe reuse, initial merge | 2000–2004 | 45 | Tesla T4 | Mechanism analysis & negative findings |
| `nb10` | Burgers | Resolutions $6\times 6$ to $100\times 100$ (10 configs) | 2000–2009 | 50 | Tesla T4 | Full grid sensitivity & decision boundaries |
| `nb10b` | Schrödinger | Resolutions $5\times 4$ to $50\times 40$ (5 configs) | 2000–2004 | 25 | Tesla T4 | Schrödinger grid sensitivity |
| `nb11` | Burgers | 17 systematic ablation variants | 2010–2014 | 85 | Tesla T4 | Area weighting & component ablations |
| `nb12` | Burgers, Schrödinger | Anisotropic variants (D3q, D3, E3, C3q) | 2000–2009 / 2004 | 30 | Tesla T4 | Direction-adaptive refinement evaluation |
| `nb13` | Burgers | D3q, D3, F3, F3m, D3m confirmation | 2010–2014 | 25 | Tesla T4 | Direction & merge fresh-seed confirmation |
| `nb13b` | KdV | $9\times 7$ start (C1q, C3q, D3q) | 2000–2004 | 15 | Tesla T4 | Neutral boundary characterization |
| `nb14` | Burgers (Inverse) | Unknown $\nu$ under Adam (I0, I1, I1q, I3q, ID3q) | 2000–2004 | 25 | Tesla T4 | Inverse problem stochastic acceleration |
| `nb14b` | Burgers (Inverse) | L-BFGS second-order polishing on 10k points | 2000–2004 | 25 | Tesla T4 | Inverse post-training convergence parity |
| `nb15` | Burgers | 12 parameter perturbations (batch, EMA, Gibbs) | 2010–2014 | 60 | Tesla T4 | Hyperparameter robustness sweep |
| `nb16` | Burgers | Tesla T4 bit-identity rerun (10) + CPU check (6) | 2000–2004 / 2002 | 16 | Tesla T4 (10) / CPU (6) | Hardware & environmental invariance |
| **Total** | — | — | — | **570** | **564 GPU + 6 CPU** | **Protocol-v2 Controlled Ensemble** |

---

## 3. Dedicated Verification of Specific Sub-Ensembles

### A. Fresh Sensitivity Runs vs. Reused Baselines (Notebook 15)
- **Claim:** 60 fresh sensitivity runs and 5 reused baseline runs.
- **Verification:**
  - 12 parameter perturbations: $\kappa \in \{0.5, 2.0\}$, $\beta_E \in \{0.8, 0.95\}$, $\beta_p \in \{0.8, 0.95\}$, $\eta \in \{0.02, 0.1\}$, $B \in \{1024, 4096\}$, $\tau \in \{0.5, 2.0\}$.
  - 5 fresh seeds per perturbation ($2010, 2011, 2012, 2013, 2014$) $= 12 \times 5 = \mathbf{60}$ fresh executions on Tesla T4.
  - The baseline unperturbed configuration `C3q` was loaded from `nb09` (seeds 2000–2004) and is **not** counted as fresh executions, avoiding double-counting.

### B. Hardware Invariance & Bit-Level Reproducibility (Notebook 16)
- **Claim:** 10 Tesla T4 reruns (`HWT4_*`) and 6 CPU checks.
- **Verification:**
  - `metrics.json['nb16']['rows']`:
    - 5 seeds ($2000, 2001, 2002, 2003, 2004$) for `C1q` (Fixed $6\times 6$) on Tesla T4.
    - 5 seeds ($2000, 2001, 2002, 2003, 2004$) for `C3q` (DG-DREIS $6\times 6$) on Tesla T4.
    - Result: $5 + 5 = \mathbf{10}$ physical reruns. Bit-level identity confirmed (`same: True`, `same_log: True`, L2 errors match to 16 decimal digits).
  - `metrics.json['nb16cpu']['rows']`:
    - 3 seeds ($2000, 2001, 2002$) for `C1q` on CPU.
    - 3 seeds ($2000, 2001, 2002$) for `C3q` on CPU.
    - Result: $3 + 3 = \mathbf{6}$ physical executions on CPU. Wall-clock time confirms $\sim 10\times$ slowdown on CPU ($\sim 9,300$–$12,100$s per run vs $\sim 770$–$1,180$s on T4 GPU).

---

## 4. Run-Level Traceability Audit
1. **Physical Executions vs Reused Baselines:** Reused baselines (e.g. unperturbed `C3q` in `nb11` and `nb15`) are explicitly loaded from prior run records rather than re-executed. They are correctly excluded from the fresh run tally, guaranteeing no double-counting.
2. **Determinism:** Bit-level reproducibility was verified across an 18-day interval on NVIDIA Tesla T4 with PyTorch deterministic flags enabled.
3. **Audit Conclusion:** The 570-run total (564 GPU + 6 CPU) is fully substantiated by the structured records in `metrics.json`, the corresponding Jupyter notebooks in `notebooks/`, and the reproducible test harness.
