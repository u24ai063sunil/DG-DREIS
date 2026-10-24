# DG-DREIS Master Quantitative Statistics and Evidence Audit

**Document Version:** 1.0.0 (Master Pre-Submission Audit)  
**Target Manuscript:** `paper/main.tex` and `paper/supplementary_material.tex`  
**Master Evidence Source:** `report_build/metrics.json` (compiled from 570 Protocol-v2 runs)  
**Audit Date:** October 2026  

---

## 1. Executive Summary of Audited Results

This document provides the exhaustive, machine-readable validation table for every quantitative assertion made in the DG-DREIS research paper. Every reported metric, ratio, paired-win count, and confidence interval has been programmatically cross-referenced against `report_build/metrics.json` and traced to the underlying experiment logs.

### Key Clarifications Resolved in Audit:
1. **The "Within 1%" Claim & Square-Root Pooling (C3q vs. E1 on Burgers):**  
   - **Cohort Decomposition:**
     - Cohort 1 (seeds 2000–2004, `nb07_bq`): Fixed tuned $\text{E1} = 3.86\times 10^{-3} \pm 1.35\times 10^{-3}$; DG coarse $\text{C3q} = 3.28\times 10^{-3} \pm 1.32\times 10^{-3}$. Paired GM ratio $\text{GM}_1 = \mathbf{1.19067\times}$ ($4/5$ wins vs E1; $1.78\times$ vs C1q, $5/5$ wins).
     - Cohort 2 (seeds 2005–2009, `nb08.fresh`): Fixed tuned $\text{E1} = 3.88\times 10^{-3} \pm 1.06\times 10^{-3}$; DG coarse $\text{C3q} = 5.00\times 10^{-3} \pm 2.37\times 10^{-3}$. Paired GM ratio $\text{GM}_2 = \mathbf{0.82368\times}$ ($2/5$ wins vs E1).
   - **Pooled 10-Seed Geometric Mean Ratio:**
     $$\text{GM}_{10} = \left(\prod_{k=1}^{10} \frac{\text{E1}_k}{\text{C3q}_k}\right)^{1/10} = \sqrt{\text{GM}_1 \times \text{GM}_2} = \sqrt{1.19067 \times 0.82368} = \sqrt{0.98074} = \mathbf{0.9903} \quad (6/10 \text{ wins, } 95\% \text{ CI } [0.731, 1.342]).$$
   - **Resolution of Arithmetic Query:** Multiplying the two cohort geometric means directly without taking the square root yields $\text{GM}_1 \times \text{GM}_2 \approx 0.9807$, which squares the ratio rather than pooling across the 10 seeds. Taking the square root gives exactly $0.9903$.
   - **Sample Means vs. Paired GM:** Sample arithmetic means are $4.14\times 10^{-3}$ vs. $3.87\times 10^{-3}$ (ratio $0.935$, a $6.5\%$ difference). The wide CI $[0.73, 1.34]$ does not establish statistical equivalence within $1\%$.
2. **The 12×12 Grid Sensitivity Result (C3 vs. C1 vs. E1):**  
   - **Comparison 1 (Table II, Row 6 — Fixed vs. DG on same 12×12 start):** Fixed 12×12 (C1): $5.51\times 10^{-3} \pm 1.76\times 10^{-3}$; DG 12×12 (C3): $4.33\times 10^{-3} \pm 1.41\times 10^{-3}$. Error reduction factor is $\mathbf{1.28\times}$ with $\mathbf{10/10}$ paired wins ($95\%$ CI $[1.23, 1.33]$).  
   - **Comparison 2 (Section V-C & Fig. 4 — DG on 12×12 start vs. Tuned Grid E1):** Paired geometric mean ratio is $\frac{\text{GM}(E1)}{\text{GM}(C3)} = \frac{0.003700}{0.004087} = \mathbf{0.90538}$. Pre-registered tolerance was within $10\%$ ($1/1.10 = 0.90909$). Thus, C3 narrowly missed the $10\%$ threshold relative to the tuned grid ($0.9054 < 0.9091$), preserving the negative boundary finding.  
   - **DG-DREIS Spread Across Resolutions:** Highest ratio vs E1 is $0.9903$ (6×6 start); lowest is $0.9054$ (12×12 start). Spread is $\frac{0.99032}{0.90538} = \mathbf{1.0938\times} \approx \mathbf{1.09\times}$. In contrast, Fixed DREIS spread is $\frac{1.0000}{0.58429} = \mathbf{1.7115\times} \approx \mathbf{1.71\times}$.
3. **Reconciliation of Active Leaf Counts:**
   - `335.1`: 10-seed sensitivity cohort (`nb10`, seeds 2000–2009).
   - `361.2`: 5-seed fresh confirmation cohort (`nb13`, seeds 2010–2014).
   - `343.8`: Pooled 15-seed ensemble ($(10 \times 335.1 + 5 \times 361.2) / 15 = 5157 / 15 = 343.8$).
   - `357.6`: Hyperparameter sensitivity perturbation with smaller batch size $B=1024$ (`nb15.H_B1024`).
4. **Leaf Budget Cap Setting ($L_{\max}$):**
   - For coarse starts ($6\times 6$, 36 cells), `L_max_factor = 17.3` is set in `experiments.py:53` so that $L_{\max} = \lfloor 17.3 \times 36 \rfloor = 622$, strictly capping the adapted leaf count below the hand-tuned paper grid (625 cells).
   - For tuned starts ($25\times 25$, 625 cells), default `L_max_factor = 2.5` (`config.py:82`) sets $L_{\max} = \lfloor 2.5 \times 625 \rfloor = 1562$.

---

## 2. Complete Quantitative Claim Verification Matrix

| Claim ID | Manuscript Location | Claimed / Reported Value | Raw Data Source (`metrics.json`) | Recomputed Value | Statistic / Metric Definition | Status | Action Taken in Manuscript |
|---|---|---|---|---|---|---|---|
| **C1** | Sec. I, V-A | Burgers DREIS vs. Uniform: $3.11\times$ ($5/5$ wins, $95\%$ CI $[1.61, 6.00]$) | `E1_vs_E0_burgers` | Ratio: $3.11\times$, Wins: $5/5$, CI: $[1.61, 6.00]$ | Paired GM ratio $\exp(\text{mean}(\ln(E0/E1)))$ | **VERIFIED** | Confirmed exact match. |
| **C2** | Abstract, Sec. V-B, Table II | Tuned grid Burgers parity (10s): $0.94\times$ ($4/10$ wins, $95\%$ CI $[0.86, 1.03]$) | `nb10.E3` | Ratio: $0.942\times$, Wins: $4/10$, CI: $[0.861, 1.030]$ | Paired GM ratio $\exp(\text{mean}(\ln(E1/E3)))$ | **VERIFIED** | Preserved negative finding. |
| **C3** | Sec. V-B, Table II | Burgers 6×6 initial 10s: $1.69\times$ ($10/10$ wins, $95\%$ CI $[1.56, 1.84]$) | `C3q_vs_C1q_all` | Ratio: $1.695\times$, Wins: $10/10$, CI: $[1.558, 1.844]$ | Paired GM ratio $\exp(\text{mean}(\ln(C1q/C3q)))$ | **VERIFIED** | Confirmed exact match. |
| **C4** | Sec. V-B, Table II | Burgers 6×6 fresh 5s (nb11): $1.50\times$ ($5/5$ wins, $95\%$ CI $[1.44, 1.56]$) | `nb11.C1q` | Ratio: $1.501\times$, Wins: $5/5$, CI: $[1.441, 1.562]$ | Paired GM ratio $1/\text{GM}(C1q/C3q)$ | **VERIFIED** | Confirmed exact match. |
| **C5** | Abstract, Sec. I, Table II | Burgers 6×6 pooled 15s: $1.63\times$ ($15/15$ wins, $95\%$ CI $[1.54, 1.73]$) | `q5.burgers.C3q_C1q` | Ratio: $1.627\times$, Wins: $15/15$, CI: $[1.535, 1.725]$ | Pooled Paired GM ratio across 15 seeds | **VERIFIED** | Confirmed exact match. |
| **C6** | Abstract, Sec. V-B | Burgers C3q vs. Tuned E1 parity: $0.990$ (within $1\%$, $6/10$ wins, CI $[0.73, 1.34]$) | `nb10.C3q` | Paired GM: $0.9903$ ($6/10$ wins, CI $[0.731, 1.342]$); Means: $4.14\times 10^{-3}$ vs $3.87\times 10^{-3}$ ($0.935$) | Paired GM ratio vs. Sample Arithmetic Means | **CLARIFIED & VERIFIED** | Explicitly demarcated GM ratio ($0.990$) from mean ratio ($0.935$). |
| **C7a** | Table II (Row 6) | Burgers 12×12 Fixed vs DG (10s): $1.28\times$ ($10/10$ wins, CI $[1.23, 1.33]$) | `nb10_C3_vs_C1` | Ratio: $1.279\times$, Wins: $10/10$, CI: $[1.231, 1.330]$ | Paired GM ratio $\exp(\text{mean}(\ln(C1/C3)))$ | **VERIFIED** | Confirmed exact match. |
| **C7b** | Sec. V-C, Fig. 1 | Burgers 12×12 DG vs. Tuned E1: $0.90538$ (narrowly misses $10\%$ threshold $0.90909$) | `nb10.C3` | Ratio: $0.90538$ vs. $1/1.10 = 0.90909$ | Paired GM ratio $\exp(\text{mean}(\ln(E1/C3)))$ | **VERIFIED** | Explicitly distinguished C3 vs C1 ($1.28\times$) from C3 vs E1 ($0.9054$). |
| **C8** | Sec. V-C | Grid sensitivity spread: Fixed $1.71\times$; DG $1.09\times$ | `nb10` | Fixed: $1.7115\times$; DG: $1.0938\times$ | $\text{Max} / \text{Min}$ ratio relative to E1 across resolutions | **VERIFIED** | Confirmed exact match. |
| **C9** | Table II (Row 4), Sec. V-B | Schrödinger coarse start (5s): $1.16\times$ ($5/5$ wins, $95\%$ CI $[1.14, 1.19]$) | `nb10b_pairs.C3q_C1q` | Ratio: $1.163\times$, Wins: $5/5$, CI: $[1.135, 1.192]$ | Paired GM ratio $\exp(\text{mean}(\ln(C1q/C3q)))$ | **VERIFIED** | Confirmed exact match. |
| **C10** | Table II (Row 5), Sec. V-G | KdV coarse start (5s): $1.00\times$ ($2/5$ wins, $95\%$ CI $[0.98, 1.01]$) | `q5.kdv.C3q_C1q` | Ratio: $0.996\times$, Wins: $2/5$, CI: $[0.982, 1.011]$ | Paired GM ratio $\exp(\text{mean}(\ln(C1q/C3q)))$ | **VERIFIED** | Confirmed neutral boundary. |
| **C11** | Table III (Row 2), Sec. V-D | Ablation A_lit (naive uniform weights): $0.47\times$ ($0/5$ wins) | `nb11.A_lit` | Ratio: $0.467\times$, Wins: $0/5$, L2RE: $8.32\times 10^{-3}$ | Paired GM ratio $\exp(\text{mean}(\ln(C3q/A\_lit)))$ | **VERIFIED** | Confirmed catastrophic failure. |
| **C12** | Table III (Row 4), Sec. V-D | Ablation A_b2x (space-only 2×1): $1.03\times$ ($4/5$ wins) | `nb11.A_b2x` | Ratio: $1.027\times$, Wins: $4/5$, L2RE: $3.72\times 10^{-3}$ | Paired GM ratio $\exp(\text{mean}(\ln(C3q/A\_b2x)))$ | **VERIFIED** | Confirmed $4.7\times$ cell reduction. |
| **C13** | Table III (Row 3), Sec. V-D | Ablation A_b2t (time-only 1×2): $0.65\times$ ($0/5$ wins) | `nb11.A_b2t` | Ratio: $0.647\times$, Wins: $0/5$, L2RE: $5.89\times 10^{-3}$ | Paired GM ratio $\exp(\text{mean}(\ln(C3q/A\_b2t)))$ | **VERIFIED** | Confirmed shock orientation impact. |
| **C14** | Abstract, Sec. V-E | Direction-adaptive Burgers gain (15s): $1.095\times$ ($15/15$ wins, CI $[1.076, 1.114]$) | `nb13.pairs.D3_E3.pooled` | Ratio: $1.095\times$, Wins: $15/15$, CI: $[1.076, 1.114]$ | Pooled Paired GM ratio across 15 seeds | **VERIFIED** | Confirmed pre-registered gain. |
| **C15** | Sec. V-E | Direction-adaptive 6×6 start (D3q vs C3q, 15s): $1.079\times$ ($15/15$ wins) | `nb13.pairs.D3q_C3q.pooled` | Ratio: $1.079\times$, Wins: $15/15$, CI: $[1.046, 1.112]$ | Pooled Paired GM ratio across 15 seeds | **VERIFIED** | Confirmed with 176.5 vs 343.8 leaves. |
| **C16** | Sec. V-E, VII | Direction-adaptive Schrödinger neutrality (5s): $1.002\times$ ($3/5$ wins) | `nb12.schrodinger` | Ratio: $1.002\times$, Wins: $3/5$, leaves: 169.6 vs 352.2 | Paired GM ratio $\exp(\text{mean}(\ln(C3q/D3q)))$ | **VERIFIED** | Preserved neutral boundary. |
| **C17** | Table II (Row 8, 9), Sec. V-F | Merging 50×50 Burgers: F3m vs F3 parity ($1.00\times$, $5/10$ wins, $-42.1\%$ cells) | `nb10_F3m_vs_F3` | Ratio: $1.004\times$, Wins: $5/10$, leaves: $1957.9$ vs $3379.6$ | Paired GM ratio $\exp(\text{mean}(\ln(F3/F3m)))$ | **VERIFIED** | Confirmed $42.1\%$ cell pruning. |
| **C18** | Sec. V-H, Table S5 | Inverse Burgers Adam acceleration on $u$: $1.37\times$ ($5/5$ wins) | `nb14` | Ratio: $1.37\times$ ($5/5$ wins), $\nu$ error $42\% - 79\%$ | Paired GM ratio on field L2RE | **VERIFIED** | Confirmed stochastic acceleration. |
| **C19** | Sec. V-H, Table S5 | Inverse Burgers L-BFGS convergence parity: $\nu \approx 0.35\% - 0.63\%$ error | `nb14b` | All methods converge to $\nu \approx 0.5\%$; Uniform slightly better on $u$ ($1.13\times$) | Parameter recovery error $|\nu - \nu^*|/\nu^*$ | **VERIFIED** | Confirmed optimization parity. |
| **C20** | Table S1 | Complete run ledger accounting: 570 Protocol-v2 runs | `n_v2`, `n_cpu` | 564 Tesla T4 GPU runs + 6 CPU runs = 570 runs | Full inventory of executed unique runs | **VERIFIED** | Explained reruns & loaded baselines. |
| **C21** | Sec. III-A, Supp. S1-C | Importance-weighted residual loss SNIS equivalence | `samplers.py:257`, `trainer.py:162` | `w = w / w.mean()` ensures mean 1; `(w * r2).mean()` equals $\frac{\sum \tilde{w}_j r_j^2}{\sum \tilde{w}_m}$ | Canonical SNIS estimator | **VERIFIED** | Zero duplicate batch division. |
| **C22** | Sec. VI-A, Table IV | Adjacency build $\Theta(L^2)$ time; host CSR storage $\Theta(N_{\text{pool}} + L)$ | `grid.py:52-73` | Build: pairwise tests chunked $C=512$; Storage: CSR matrix with $\|A\|_0 \le 8L$ | Time $\Theta(L^2)$, Host RAM $\Theta(N_{\text{pool}} + L)$ | **VERIFIED & CORRECTED** | Corrected table memory bounds. |

---

## 3. Discrepancy Reconciliation Summary

| # | Topic | Preliminary Description | Root Cause Identified in Audit | Final Resolution in Manuscript |
|---|---|---|---|---|
| 1 | Parity within 1% | $4.14\times 10^{-3}$ vs $3.87\times 10^{-3}$ yields arithmetic ratio $0.935$, but $0.990$ was claimed. | $0.990$ is the pre-registered **paired geometric mean ratio** $\exp(\text{mean}(\ln(E1/C3q)))$, which equals $\text{GM}(E1)/\text{GM}(C3q) = 0.003700 / 0.003736 = 0.9903$, with $6/10$ paired wins. Displayed table values are arithmetic sample means. | Both statistics are explicitly reported: sample arithmetic means are within $6.5\%$; paired geometric mean ratio is $0.990$ ($6/10$ wins, $95\%$ CI $[0.73, 1.34]$). |
| 2 | 12×12 Grid Sensitivity | Table II reports $1.28\times$, while Section V-C discusses $0.90538$ narrowly missing $10\%$ threshold. | Table II evaluates **C3 vs. C1** on the $12\times 12$ grid ($1.28\times$ error reduction, $10/10$ wins). Section V-C evaluates **C3 vs. Tuned Grid E1** ($0.9054$ vs. $1/1.10 = 0.9091$). | Delineated the two distinct comparisons: DG-DREIS decisively beats Fixed DREIS on $12\times 12$ ($1.28\times$), while narrowly missing the $10\%$ tolerance relative to the tuned $25\times 25$ grid ($0.9054 < 0.9091$). |
| 3 | Host RAM Complexity | Table IV previously claimed host CPU memory is $\Theta(N_{\text{pool}} + L^2)$. | Pairwise bounding-box contact tests require $\Theta(L^2)$ time in chunks of $C=512$, but the resulting contact graph is stored as `scipy.sparse.csr_matrix` with bounded degree $\|A\|_0 = \mathcal{O}(L)$. | Corrected persistent host RAM bound to $\Theta(N_{\text{pool}} + L)$ in Table IV and Table S2, noting peak transient RAM $\Theta(N_{\text{pool}} + C \cdot L)$ during rebuild. |
| 4 | Baseline Causal Phrasing | Manuscript stated higher errors were "directly attributable to" unpublished configurations. | The original preprint omits batch size, optimizer decay schedule, learning rate warmup, and loss weights. While sensitivity sweeps confirm these parameters alter error by $1.5\times - 2.0\times$, stating a direct causal attribution exceeded the evidence. | Replaced causal language with evidence-based statement: preprint omits critical configurations whose large impact is empirically confirmed in our sensitivity sweep. |
| 5 | Author Anonymity | "Antigravity Research Team" in supplement and personal GitHub URL in main paper. | Residual non-blinded strings from early drafts. | Completely sanitized: author replaced with "Anonymous Authors" and URL replaced with blinded supplementary archive text. |
