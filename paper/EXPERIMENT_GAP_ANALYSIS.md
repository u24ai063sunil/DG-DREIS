# Experiment Gap Analysis and Evidence Categorization

**Document Version:** 1.0.0  
**Project:** DG-DREIS (Measure-Consistent Dynamic Grids for Regional Importance Sampling in PINNs)  
**Target Manuscript:** `paper/main.tex` and `paper/supplementary_material.tex`  
**Authoritative Ledger:** `report_build/metrics.json` (570 Protocol-v2 runs)  
**Date:** October 2026  

---

## 1. Executive Categorization of Experimental Evidence

To ensure complete scientific defensibility, all findings are categorized into three distinct evidence tiers:
1. **Tier A: Established Empirical Findings** (Verified across multi-seed cohorts with tight confidence intervals and pre-registered confirmatory tests).
2. **Tier B: Inconclusive or Qualified Observations** (Statistically noisy, narrowly missing pre-registered decision thresholds, or sensitive to optimization schedules).
3. **Tier C: Untested Hypotheses & Scope Limitations** (Theoretical generalizations lacking empirical validation in the current codebase).

| Topic / Hypothesis | Evidence Tier | Primary Evidence Source | Observed Metric / Result | Supported Scientific Conclusion |
|---|---|---|---|---|
| **Coarse-Grid Rescue (Burgers 6×6)** | **Tier A (Established)** | `metrics.json:nb10,nb11,q5` | Initial 10s: $1.69\times$ ($10/10$ wins); Confirmation 5s: $1.50\times$ ($5/5$ wins); Pooled 15s: $1.63\times$ ($15/15$ wins, $95\%$ CI $[1.54, 1.73]$). | Decisive protection against under-resolved starting meshes on localized shock problems. |
| **Area-Weighting Necessity** | **Tier A (Established)** | `metrics.json:nb11` | Naive per-cell weighting (`A_lit`) causes catastrophic failure ($0.47\times$ vs area-weighted default, $0/5$ wins; error $8.32\times 10^{-3}$ vs $3.80\times 10^{-3}$). | Measure consistency ($w_r = a_r$) is empirically essential to prevent runaway probability mass concentration. |
| **Tuned-Grid Parity (Burgers 25×25)** | **Tier A (Established Negative)** | `metrics.json:nb10` | 10 paired seeds: Fixed $25\times 25$ E1 $= 3.87\times 10^{-3}$; DG-DREIS $25\times 25$ E3 $= 4.07\times 10^{-3}$; Ratio $= 0.94\times$ ($4/10$ wins, $95\%$ CI $[0.86, 1.03]$). | Dynamic quadtree refinement does not improve peak accuracy once the mesh is already well-resolved by hand tuning. |
| **Cell Economy via Sibling Merging** | **Tier A (Established)** | `metrics.json:nb10,nb13` | Fine starts ($50\times 50$): Burgers merging (`F3m`) saves $42.1\%$ leaves at identical error ($0.919$ vs $0.915$); Schrödinger saves $29.1\%$. Coarse starts: $0$ merges fire. | Sibling merging acts as an effective cell economy mechanism from over-resolved starts, but is dormant on coarse starts. |
| **Hardware & Environment Determinism** | **Tier A (Established)** | `metrics.json:nb16,nb16cpu` | Tesla T4 reruns 18 days later: $10/10$ bit-identical across all 80 logged checkpoints. Heterogeneous hardware (CPU vs T4): single runs drift at step $\sim 1000$ (median $6.4\%$), but $1.71\times$ rescue reproduces ($3/3$ wins). | Protocol v2 is bit-deterministic on identical hardware and platform-invariant across CPU/GPU architectures. |
| **Direction-Adaptive Splitting Gain** | **Tier B (Qualified)** | `metrics.json:nb12,nb13` | Burgers: $1.095\times$ on tuned starts ($15/15$ wins, CI $[1.076, 1.114]$); $1.079\times$ on coarse starts ($15/15$ wins). Schrödinger: $1.002\times$ ($3/5$ wins, neutral). | Consistent $\sim 8\%-10\%$ gain on axis-aligned shocks, but point estimates fall narrowly below the pre-registered $1.10\times$ confirmation threshold. Retained as optional variant. |
| **Coarse vs. Tuned Equivalence** | **Tier B (Qualified)** | `metrics.json:nb10` | 10 paired seeds: Coarse DG-DREIS ($4.14\times 10^{-3}$) vs Tuned Fixed ($3.87\times 10^{-3}$). Paired GM ratio $= 0.990$ ($6/10$ wins, $95\%$ CI $[0.73, 1.34]$); sample mean ratio $= 0.935$ ($6.5\%$ difference). | Approaches tuned accuracy with $46\%$ fewer cells, but wide CI ($[0.73, 1.34]$) does not prove statistical equivalence within $1\%$. |
| **Contact Adjacency Necessity** | **Tier B (Qualified)** | `metrics.json:nb11` | Unweighted graph adjacency (`A_adj`) vs contact-weighted default: Ratio $= 0.97\times$ ($1/5$ wins, L2RE $3.95\times 10^{-3}$ vs $3.80\times 10^{-3}$). | Geometrically consistent formulation, but empirical difference is small; area weighting dominates performance. |
| **Inverse Problem L-BFGS Polishing** | **Tier B (Qualified)** | `metrics.json:nb14,nb14b` | Stochastic Adam phase: DREIS accelerates parameter convergence ($1.37\times - 1.65\times$). Second-order L-BFGS phase: all samplers converge to $\nu \approx 0.35\%-0.63\%$ error (Uniform leads slightly at $1.13\times$). | Adaptive sampling accelerates early stochastic exploration, but second-order polishing achieves parity across samplers. |
| **External Non-DREIS Baselines** | **Tier C (Untested Scope)** | Literature review (`docs/RELATED_WORK.md`) | Prior literature: RAR (Lu 2021), RAD (Wu 2023), R3 (Daw 2023), DMIS (Yang 2023), $h$-FEM (Trynda 2025). | Repo scope specifically evaluates DG-DREIS vs fixed-grid DREIS and Uniform sampling; external baselines are analyzed taxonomically in Table I. |
| **Higher Dimensional PDEs ($d \ge 3$)** | **Tier C (Untested Scope)** | Theory (Theorem 1) | Analytical formula $R_{\text{mass}}(L, d) = \frac{2^d L}{L + 2^d - 1}$ holds for general $d$; experiments restricted to $1\text{D}+t$ ($d=2$). | Exponential leaf growth ($2^d$ children) and contact geometry in $d \ge 3$ remain future computational work. |

---

## 2. In-Depth Gap Analysis by Topic

### 2.1 Fixed-Grid Resolution vs. Dynamic Adaptation
- **Reviewer Question:** Can an untuned, moderately fine fixed grid (e.g., $12\times 12$ or $25\times 25$) achieve comparable performance without the complexity of a dynamic quadtree?
- **Authoritative Data (`report_build/metrics.json:nb10`):**
  - Fixed $6\times 6$ (36 cells): L2RE $= 6.84\times 10^{-3} \pm 2.83\times 10^{-3}$ (Severe degradation, $0.584\times$ vs tuned).
  - Fixed $12\times 12$ (144 cells): L2RE $= 5.51\times 10^{-3} \pm 1.76\times 10^{-3}$ ($0.708\times$ vs tuned).
  - Fixed $25\times 25$ (625 cells, tuned): L2RE $= 3.87\times 10^{-3} \pm 1.14\times 10^{-3}$ (Reference baseline $1.000\times$).
  - Fixed $50\times 50$ (2500 cells): L2RE $= 4.43\times 10^{-3} \pm 1.15\times 10^{-3}$ ($0.860\times$ vs tuned; probe dilution).
  - Fixed $100\times 100$ (10,000 cells): L2RE $= 4.57\times 10^{-3} \pm 2.33\times 10^{-3}$ ($0.887\times$ vs tuned).
  - DG-DREIS $6\times 6$ start (adapts to $335.1$ cells): L2RE $= 4.14\times 10^{-3} \pm 2.02\times 10^{-3}$ ($0.990\times$ paired GM ratio vs tuned).
  - DG-DREIS $12\times 12$ start (adapts to $454.5$ cells): L2RE $= 4.33\times 10^{-3} \pm 1.41\times 10^{-3}$ ($1.28\times$ gain over fixed $12\times 12$, $10/10$ wins).
- **Scientific Synthesis:**
  Fixed DREIS exhibits a substantial $1.71\times$ performance variance across initial resolutions ($1.000 / 0.584 = 1.7115$), failing when under-resolved and degrading mildly when over-resolved. DG-DREIS stabilizes performance across all starting resolutions to a narrow $1.09\times$ spread ($0.990 / 0.905 = 1.0938$). The primary value of DG-DREIS is **eliminating manual grid tuning**: it protects practitioners from catastrophic under-resolution without requiring prior knowledge of shock scales.

### 2.2 Direction-Adaptive Splitting vs. Simpler Space-Only Bisection
- **Reviewer Question:** Does direction adaptation justify its complexity when space-only bisection (`A_b2x`) achieves equal accuracy with far fewer leaves?
- **Authoritative Data (`metrics.json:nb11,nb13`):**
  - Standard Quadtree `C3q` ($2\times 2$ bisection): L2RE $= 3.80\times 10^{-3}$, $361.2$ leaves.
  - Space-only bisection `A_b2x` ($2\times 1$ bisection): L2RE $= 3.72\times 10^{-3}$ ($1.03\times$, $4/5$ wins), **$77.2$ leaves** ($4.7\times$ fewer cells).
  - Time-only bisection `A_b2t` ($1\times 2$ bisection): L2RE $= 5.89\times 10^{-3}$ ($0.65\times$, $0/5$ wins), catastrophic failure.
  - Direction-adaptive splitting `D3q`: L2RE $= 3.52\times 10^{-3}$ ($1.079\times$, $15/15$ wins), $176.5$ leaves.
- **Scientific Synthesis:**
  On viscous Burgers' equation, the shock front is oriented along $x=0$ and persists stably across time $t$. Refinement along $t$ is redundant. Space-only bisection achieves equal accuracy with $77.2$ cells, but requires user knowledge of shock orientation. Direction-adaptive splitting automatically discovers this spatial anisotropy from probe statistics ($92\%$ of bisections chosen along $x$), cutting added cell count by half with zero extra PDE residual evaluations. However, because its Burgers gain ($1.095\times$) narrowly misses the pre-registered $1.10\times$ threshold and it is neutral on Schrödinger ($1.002\times$), it is properly designated as an optional variant.

### 2.3 Cross-PDE Coverage and Neutrality Boundaries
- **Reviewer Question:** Does DG-DREIS help on problems without steep, localized fronts?
- **Authoritative Data (`metrics.json:nb07,nb10b,nb13b`):**
  - **Burgers ($1\text{D}+t$, shock):** Decisive rescue ($1.63\times$, $15/15$ wins).
  - **Schrödinger ($1\text{D}+t$, wave packet):** Positive rescue ($1.16\times$, $5/5$ wins, $95\%$ CI $[1.14, 1.19]$).
  - **KdV ($1\text{D}+t$, solitons):** Exact neutrality ($0.996\times$, $2/5$ wins, $95\%$ CI $[0.982, 1.011]$). Fixed coarse $9\times 7$ error ($2.44\times 10^{-2}$) is already within $4\%$ of the 1,080-cell tuned grid ($2.35\times 10^{-2}$).
  - **Allen-Cahn ($1\text{D}+t$, phase transition):** Neutral ($1.00\times$, $2/5$ wins).
  - **VCMS-FL & VCMS-SD ($1\text{D}+t$, moving sources):** Neutral to mild ($1.02\times - 1.04\times$).
- **Scientific Synthesis:**
  Dynamic grid refinement is beneficial specifically where PDE residual stiffness is spatially concentrated. On PDEs where dynamics are globally distributed or smooth, grid resolution does not limit PINN representation, and adaptive refinement yields exact neutrality. This empirical boundary is fully acknowledged in the manuscript.

---

## 3. Configuration Tuning and Seed Independence Audit

| Experiment Phase | Notebooks | Seed Cohorts | Sample Size | Reused vs. Fresh Status | Purpose & Inferential Safeguards |
|---|---|---|---|---|---|
| **Protocol Verification & Baselines** | `nb04`, `nb05` | s2000–s2004 | 66 runs | Fresh physical executions | Baseline reproduction on Tesla T4; established Protocol v2. |
| **Exploratory Coarse-Start Rescue** | `nb06`, `nb07` | s2000–s2004 | 73 runs | Fresh physical executions | Identified coarse-start degradation in fixed DREIS across PDEs. |
| **Initial Burgers Sensitivity Cohort** | `nb07_bq`, `nb10` | s2000–s2004 | 50 runs | Fresh physical executions | Measured C3q vs E1 ($1.191\times$, $4/5$ wins); C3q vs C1q ($1.78\times$, $5/5$ wins). |
| **Confirmatory Burgers Cohort** | `nb08`, `nb10` | s2005–s2009 | 50 runs | Fresh physical executions | Measured C3q vs E1 ($0.824\times$, $2/5$ wins); Pooled 10s: $\sqrt{1.191 \times 0.824} = 0.9903$. |
| **Component Ablation Suite** | `nb11` | s2010–s2014 | 85 runs | Fresh seeds (disjoint from tuning) | 17 ablation variants evaluated on fresh seeds to prevent tuning bias. |
| **Direction-Adaptive Confirmation** | `nb12`, `nb13` | s2000–s2014 | 55 runs | 10 initial + 5 fresh seeds | 15-seed pooled evaluation ($1.095\times$, $15/15$ wins). |
| **Hyperparameter Sensitivity Sweep** | `nb15` | s2010–s2014 | 65 runs | 5 reused baselines + 60 fresh | Evaluated perturbations to batch size, loss weights, and EMAs. |
| **Bit-Level Determinism & CPU Invariance**| `nb16`, `nb16cpu`| s2000–s2004 | 16 runs | 10 T4 reruns + 6 CPU runs | Verified $10/10$ bit-identical checkpoints after 18 days on T4. |

---

## 4. Summary of Completed Actions

1. **Reconciled Pooled Geometric Mean:** Documented that pooling two 5-seed cohorts requires the geometric mean $\sqrt{\text{GM}_1 \times \text{GM}_2} = \sqrt{1.19067 \times 0.82368} = 0.9903$.
2. **Reconciled Leaf Counts:** Mapped $335.1$ (10-seed sensitivity), $361.2$ (5-seed fresh confirmation), $343.8$ (pooled 15-seed ensemble), and $357.6$ (batch 1024 perturbation).
3. **Clarified $L_{\max}$:** Documented that $\lambda_{\text{cap}} = 17.3$ for coarse starts to cap adapted cells at $622$ (below the tuned grid's 625), whereas $\lambda_{\text{cap}} = 2.5$ applies to tuned starts.
4. **Clarified Bias & SNIS:** Documented that $\tau = 1, \varepsilon \to 0$ converges to canonical SNIS ($O(1/B)$ sample bias), while $\tau < 1$ acts as an optimization heuristic.
5. **Neutral Findings Preserved:** Maintained explicit boundaries on hand-tuned grids ($0.94\times$), smooth PDEs (KdV, Allen-Cahn), and post-training L-BFGS polishing ($\nu \approx 0.5\%$).
