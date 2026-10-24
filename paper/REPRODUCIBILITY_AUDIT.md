# Reproducibility and Evidence Traceability Audit for DG-DREIS

**Document Version:** 1.0.0  
**Target Manuscript:** `paper/main.tex` & `paper/supplementary_material.tex`  
**Repository Version:** `dreis_lab` v0.12.0  
**Date:** October 2026  

---

## 1. Master Mathematical Equation-to-Code Mapping

Every equation in the revised manuscript is mapped to its exact implementation in the `dreis_lab` package.

| Manuscript Equation | Mathematical Description | Source File and Line Numbers | Exact Implementation Code / Notes |
|---|---|---|---|
| **Eq. (1)** | Composite PINN loss $\mathcal{L}(\theta) = \mathcal{L}_r + \lambda_0 \mathcal{L}_0 + \lambda_b \mathcal{L}_b$ | `dreis_lab/trainer.py:162-167` | `loss = loss_pde + cfg.w_ic * ic + cfg.w_bc * bc` |
| **Eq. (2)** | Self-normalized importance-weighted residual loss $\mathcal{L}_r(\theta) = \frac{1}{B} \sum w_j \|\mathcal{N}\|^2$ | `dreis_lab/trainer.py:161-162`, `dreis_lab/samplers.py:257-258` | `w = w / w.mean()` ensures $\frac{1}{B} \sum w_j = 1$. Then `loss_pde = (torch.tensor(w, device=dev) * r2).mean()` computes $\frac{1}{B} \sum w_j r_j^2 = \frac{\sum \tilde{w}_j r_j^2}{\sum \tilde{w}_m}$, realizing the canonical SNIS estimator with zero duplicate batch division. |
| **Eq. (3)** | Gumbel-top-$k$ exploration mixture $\boldsymbol{\sigma} = (1-\xi)\mathbf{p} + \xi \mathbf{a}$ | `dreis_lab/samplers.py:82-85` | `sigma = (1 - c.xi) * self.p + c.xi * self.mass_w()`; `keys = np.log(max(sigma, 1e-300)) + Gumbel`. |
| **Eq. (4)** | Raw probe regional energy $\hat{E}_r = \frac{1}{m_r} \sum \log(1 + \rho^2)$ | `dreis_lab/samplers.py:107-111` | `score = np.log1p(rho2)`; `Ehat = np.bincount(pos, weights=score) / m`. |
| **Eq. (5)** | Contact-weighted neighbor energy fallback $E_r^{\text{tgt}}$ | `dreis_lab/samplers.py:125-128` | `nbr = np.where(deg > 0, (A @ self.E) / deg, self.E)`; unprobed cells inherit `nbr`. |
| **Eq. (6)** | Regional Energy EMA $E_r \leftarrow \beta_E E_r + (1-\beta_E) E_r^{\text{tgt}}$ | `dreis_lab/samplers.py:129` | `self.E = c.beta_E * self.E + (1 - c.beta_E) * tgt`. |
| **Eq. (7)** | Measure-consistent base tempered probability $\mathbf{p}^{\text{base}} \propto \mathbf{a} \odot (\mathbf{E} + \varepsilon)^\alpha$ | `dreis_lab/samplers.py:130-132` | `pt = w * (self.E + c.eps) ** c.alpha; pt /= pt.sum()`, with $w = a_r$. Exact mass conservation holds at split/merge and static base distribution. |
| **Eq. (8)** | Graph-smoothed probability density $\bar{\mathbf{p}} \propto \mathbf{a} \odot \frac{M(g \odot \text{dens})}{M g}$ | `dreis_lab/samplers.py:133-138` | `M = A + sp.identity(L); pb = w * (M @ (g * dens)) / (M @ g)`. |
| **Eq. (9)** | Distribution EMA and exploration floor blending | `dreis_lab/samplers.py:139-140` | `p = (1-eta)*(beta_p*p + (1-beta_p)*((1-gamma)*pt + gamma*pb)) + eta*w`. Floor $\eta \mathbf{a}$ ensures uniform floor density $\eta/|\Omega|$. |
| **Eq. (10)** | Point probability mass $q_j = p_r / n_r$ and weights $w_j = \frac{\tilde{w}_j}{\text{mean}(\tilde{w})}$ | `dreis_lab/samplers.py:256-258` | `q = self.p[r] / self.grid.n[r]`; `w = (self.N * q + eps)**(-tau); w = w / w.mean()`. |
| **Eq. (11)** | Normalized quadtree leaf area $a_r$ | `dreis_lab/grid.py:44` | `self.area = (self.x1 - self.x0) * (self.t1 - self.t0) / ((hi[0]-lo[0])*(hi[1]-lo[1]))`. |
| **Eq. (12)** | Asymmetric face-normalized contact adjacency $A_{rs}$ | `dreis_lab/grid.py:58-66` | `w[edge_x] = to / (T1[r] - T0[r]); w[edge_t] = xo / (X1[r] - X0[r])`. |
| **Eq. (13)** | Relative energy score $S_r = E_r / (\sum a_s E_s + \varepsilon)$ | `dreis_lab/samplers.py:151` | `S = self.E / ((w * self.E).sum() + c.eps)`. |
| **Eq. (14)** | Directional strip variance $V_d = \frac{1}{n} \sum n_b (s_b / n_b - \mu)^2$ | `dreis_lab/samplers.py:223-224` | `mu = s[0].sum() / tot; V = (n * (s / max(n, 1) - mu)**2).sum(1) / tot`. |
| **Eq. (15)** | Direction selection rule $V_d \ge \rho_{\text{dir}} \max(V_x, V_t)$ | `dreis_lab/samplers.py:225-226` | `use = V >= c.dir_rho * V.max()`, with $\rho_{\text{dir}} = 0.25$. |

---

## 2. Table-to-Data Evidence Mapping

| Table in Main Paper | Table Title / Scope | Authoritative Source File | Extraction Command / Raw Data Key |
|---|---|---|---|
| **Table I** | Comparative Taxonomy of Adaptive Collocation | `docs/RELATED_WORK.md` | Primary literature audit (Trynda 2025, DMIS 2023, VW-PINNs 2024, DREIS 2024). |
| **Table II** | Coarse-Grid Recovery and Grid Sensitivity | `report_build/metrics.json` | Rows 1, 6, 7, 8, 9: `nb10`; Row 2: `nb11.C1q`; Row 3: `q5.burgers.C3q_C1q`; Row 4: `nb10b_pairs`; Row 5: `nb13b`. |
| **Table III** | Systematic Ablation Analysis (Burgers, 5 Seeds) | `report_build/metrics.json` (`nb11`) | Seeds 2010–2014; extracted across 17 ablation configurations. |
| **Table IV** | Asymptotic Complexity Comparison | `docs/COMPLEXITY_ANALYSIS.md` (§11) | Audited against `grid.py`, `samplers.py`, and `trainer.py`. Persistent host RAM $\Theta(N_{\text{pool}} + L)$ via sparse CSR storage. |

---

## 3. Figure-to-Script Evidence Mapping

| Figure | Subject Matter | Generating Script | Numerical Data / Checkpoint Input |
|---|---|---|---|
| **Fig. 1** (`gridsens.png`) | Burgers L2RE vs. Initial Grid Resolution | `report_build/figs.py:180-220` | `report_build/metrics.json` (`gridsens`, `nb10`) |
| **Fig. 2** (`area.png`) | Measure-Consistency Schematic (4 Cells) | `report_build/concept_figs.py:35-85` | Analytical derivation ($25\% \to 57.1\%$ under $1/L$ vs $25\%$ under area weighting). |
| **Fig. 3** (`splits.png`) | Quadtree vs. Direction-Adaptive Bisection | `report_build/concept_figs.py:90-140` | Grid snapshot from `results/v2_all/D3q/burgers/seed2000/grid_step40000.npz`. |
| **Fig. 4** (`propagation.png`) | Contact-Weighted Adjacency Geometry | `report_build/concept_figs.py:145-195` | `dreis_lab/grid.py:_adjacency`. |
| **Fig. 5** (`ablation.png`) | Ablation Component Error Bar Comparison | `report_build/figs.py:225-275` | `report_build/metrics.json` (`nb11`). |
| **Fig. 6** (`direction.png`) | Strip Variance Shock Alignment (Burgers) | `report_build/figs.py:280-330` | `report_build/metrics.json` (`nb12`, `nb13`). |
| **Fig. 7** (`merge.png`) | Coarsening & Active Leaf Trajectory | `report_build/figs.py:335-385` | `report_build/metrics.json` (`nb10`, `nb10_merge`). |
| **Fig. 8** (`inverse.png`) | Viscosity $\nu$ Recovery Trajectories | `report_build/figs.py:390-440` | `report_build/metrics.json` (`nb14`, `nb14b`). |

---

## 4. Hardware and Environmental Audit

1. **Hardware Reproducibility (NVIDIA Tesla T4):**
   - 10 runs re-executed after 18 days with code updates (`nb16`).
   - Bit-identical match ($10/10$ runs) across all 80 evaluation checkpoints (`report_build/metrics.json:nb16:rows`).
2. **Cross-Architecture Divergence (Apple Silicon CPU vs. Tesla T4):**
   - Single runs diverge at step $\sim 1000$ due to parallel floating-point non-associativity in CUDA vs CPU BLAS (median run-level difference $6.4\%$).
   - Multi-seed statistical conclusions reproduce faithfully: $1.71\times$ coarse rescue on CPU vs $1.77\times$ on T4 (`report_build/metrics.json:nb16cpu`).
3. **Execution Runtime Profile:**
   - Host sampling: $<0.5\text{ ms}$ per step ($<2\%$ of per-step wall-clock time).
   - Second-order autograd forward/backward passes: $15 - 30\text{ ms}$ per step ($>98\%$ of wall-clock time).
   - Intermittent quadtree rebuilds: $\approx 7.5 - 15\text{ ms}$ every $500$ steps ($\approx 0.22\text{ s}$ total over $40{,}000$ steps, $<0.02\%$ cumulative time).
   - Memory bounds: Peak transient rebuild memory $\Theta(N_{\text{pool}} + C \cdot L)$ ($C=512$); persistent host RAM $\Theta(N_{\text{pool}} + L)$ via sparse CSR storage ($\|A\|_0 = \mathcal{O}(L)$).

---

## 5. Run Ledger Reconciliation (570 Protocol-v2 Runs)

- **Total Protocol-v2 Runs:** 570 runs in `report_build/metrics.json` (`results/v2_all`).
- **Hardware Breakdown:** 564 runs executed on NVIDIA Tesla T4 GPU accelerators; 6 runs executed on Apple Silicon CPU (nb16).
- **Unique Execution Guarantee:** Each of the 570 runs represents a distinct, physical execution that generated complete training trajectory logs and parameter checkpoints.
- **Hardware Reruns:** The 10 runs in nb16 (`HWT4_*`) were dedicated re-executions on Tesla T4 over an 18-day interval to verify bit-level determinism; they are properly counted as distinct physical executions.
- **Reused Baselines:** When benchmarking new methods against baselines (e.g. ablation variants in nb11 or sensitivity perturbations in nb15 against unperturbed `C3q`), baseline records were loaded directly from disk from the master ledger rather than re-executed, avoiding artificial run duplication.
