# DG-DREIS: A Measure-Consistent Dynamic Grid for DREIS-PINN

### Final project presentation — reproduction, method, results, and answers to the review questions

*Project: reproduction and extension of "DREIS-PINN: Dynamic Regional Energy-Based Importance Sampling for
Physics-Informed Neural Networks" (Yu, Hou, He, Zhou, Feng, Lv). Date: 22 October 2026. Code and documents:
github.com/u24ai063sunil/DG-DREIS (private). All numbers come from 570 training runs in `results/v2_all`: 564 on
Tesla T4 GPUs and 6 on a laptop CPU.*

---

## Contents

1. Summary in one page
2. The problem: PINNs and where to put the training points
3. DREIS: the mathematics of the paper
4. Reproducing DREIS
5. Our solution, DG-DREIS: the mathematics
6. How we tested (protocol)
7. Results
8. Answers to the professor's questions, with proof
9. Related work and novelty
10. Limitations, what did not work, and what we do not claim
11. Conclusions and next steps
Appendix A. Experiment names. Appendix B. Every setting and its source. Appendix C. Where everything is.
Appendix D. Project timeline. Appendix E. Likely questions in the evaluation, with short answers.

---

## 1. Summary in one page

**What DREIS does.** A PINN learns the solution $u(x,t)$ of a PDE by penalising the PDE residual at training
("collocation") points. DREIS chooses those points adaptively:
* the space-time domain is cut into a **fixed, hand-tuned grid of rectangles**;
* each rectangle keeps an "energy" (how wrong the network currently is there);
* more points are drawn from high-energy rectangles, with importance weights that keep the loss unbiased.

**What we did.**
1. Re-implemented DREIS from the paper and reproduced it on all six benchmark PDEs.
2. Built **DG-DREIS**, which replaces the fixed grid with a **dynamic grid**: cells split where the problem stays hard,
   and can merge back where it is easy. The paper itself names this as future work (p. 11: "an adaptive grid that
   refines high-energy regions").
3. Found and fixed the mathematical condition that makes this work: **area weighting** (measure consistency).
4. Tested everything with **pass/fail rules written before each run**, paired seeds, and fresh-seed confirmation:
   570 runs.

**Main results.**

| Claim | Evidence | Status |
|---|---|---|
| Robust to a badly chosen (too coarse) grid | Burgers from 6×6: ours **1.63×** more accurate than fixed DREIS on the same grid (15/15 seeds); Schrödinger 1.16× (5/5) | confirmed |
| Area weighting is necessary | Without it the dynamic grid is **0.47×**, worse than not adapting at all | confirmed (ablation) |
| Choosing the split direction helps | Direction-adaptive splitting: **~10% more accurate at the same number of cells** on Burgers (15/15, confirmed on fresh seeds); neutral on Schrödinger | confirmed on Burgers |
| Merging saves cells | 29–42% fewer cells at equal accuracy from a too-fine start | confirmed |
| Works for inverse problems | Faster Adam phase (DREIS 1.65× better than uniform; ours rescues the coarse grid 1.37×); after L-BFGS every sampler recovers ν to ~0.5% | confirmed, with that limit |
| Helps on every PDE | Only where the grid resolution matters (Burgers, Schrödinger); neutral on KdV, Allen–Cahn, VCMS | neutral elsewhere, never clearly worse |
| Beats DREIS on its own tuned grid | No (0.97–0.99× with the standard split) | **not claimed** |
| Reproducible | Same hardware: bit-identical, 18 days and 8 code versions apart. Different hardware (CPU vs GPU): single runs differ like seeds (median 6%), conclusions unchanged | confirmed |

**One sentence.** DG-DREIS makes DREIS robust to the choice of grid. Area weighting is a necessary condition for any
dynamic grid inside DREIS. Direction-adaptive splitting is a confirmed improvement for axis-aligned features such as
shocks.

---

## 2. The problem: PINNs and where to put the training points

### 2.1 Physics-informed neural networks

A PDE on a space-time domain $\Omega \ni z=(x,t)$ is written as $\mathcal{N}[u](z) = 0$, with initial and boundary
conditions. A PINN approximates $u$ by a neural network $u_\theta(x,t)$. Because the network is differentiable,
$u_t, u_x, u_{xx}, \dots$ are computed exactly by automatic differentiation. The **residual**
$$\rho(z;\theta) = \mathcal{N}[u_\theta](z)$$
is zero everywhere for an exact solution. Training minimises (DREIS Eq. 1)
$$\mathcal{L}(\theta) = \underbrace{\mathbb{E}_{z\sim\mu}\big[\rho(z;\theta)^2\big]}_{\mathcal{L}_{\mathrm{PDE}}}
\;+\; w_{ic}\,\mathcal{L}_{\mathrm{IC}} \;+\; w_{bc}\,\mathcal{L}_{\mathrm{BC}},$$
where $\mu$ is the uniform measure on $\Omega$. In practice the expectation is an average over a **batch** of points
drawn from a finite **candidate pool** $\mathcal{P}=\{z_j\}_{j=1}^N$ that is drawn once before training.

**Our main example: Burgers.** $u_t + u u_x - \nu u_{xx} = 0$ on $x\in[-1,1]$, $t\in[0,1]$, with
$\nu = 0.01/\pi$ and $u(x,0) = -\sin(\pi x)$. Within a short time a **shock** forms at $x=0$: $u$ jumps from about
$+1$ to $-1$ over a very thin layer, and the shock then stays there. Almost all of the difficulty sits in a tiny,
vertical strip of the $(x,t)$ domain.

### 2.2 Why the choice of points matters

* **Uniform sampling** spends most points where the solution is smooth and already learned.
* **Adaptive sampling** puts more points where the residual is large. On Burgers, DREIS is **3.1× more accurate than
  uniform sampling** in our runs (5/5 seeds) with exactly the same number of points.
* Sampling non-uniformly biases the loss, so each point needs an **importance weight** $\propto 1/\text{probability}$
  to keep the loss estimate fair.

---

## 3. DREIS: the mathematics of the paper

DREIS has four parts: a regional representation, an energy field from local probing, a regional sampling distribution
with neighbour smoothing, and an importance-weighted loss. The equation numbers below are the paper's.

### 3.1 Regional representation (Eq. 2)

The domain is partitioned into $R$ axis-aligned rectangles $\{\Omega_r\}_{r=1}^R$ with $R \ll N$. Burgers uses a
$25\times25$ grid, so $R=625$. Each region has $n_r$ candidate points. A **regional distribution** $p\in\Delta^R$
induces a pointwise distribution that is uniform inside each region:
$$q_j = \frac{p_{r(j)}}{n_{r(j)}}, \qquad n_r = |\{j: z_j\in\Omega_r\}|. \tag{2}$$
This reduces the sampler from $N$ (131,072 in our runs) probabilities to $R$.

Regions have neighbours $\mathcal{N}(r)$ (4- or 8-connectivity, set per PDE) and a closed neighbourhood
$\mathcal{N}^+(r) = \{r\}\cup\mathcal{N}(r)$.

### 3.2 Energy field by local probing (Eqs. 3–4)

Each region keeps a scalar **energy** $E_r^{(k)}$, its current difficulty, initialised to 1 and refreshed every $K$
steps (the paper uses $K=1$). Checking the residual at all $N$ pool points would cost $O(N)$. DREIS instead probes:

1. **Select regions:** choose $B_R=200$ regions with probability
   $\sigma_r \propto (1-\xi)\,p_r + \xi/|\mathcal{R}|$, with exploration share $\xi=0.3$, so easy-looking regions are
   still checked sometimes.
2. **Allocate probes:** split $B_P=1500$ probe points over the chosen regions in proportion to $p_r\sqrt{n_r}$.
3. **Observe:** for the probe set $\mathcal{S}_r$ of each chosen region,
   $$\hat E_r^{(k)} = \frac{1}{|\mathcal{S}_r|}\sum_{j\in\mathcal{S}_r}\log\!\big(1+\rho(z_j;\theta^{(k)})^2\big)
   \;\big[+\,\lambda_c\log(1+|\partial_{xx}u_\theta|^2)\big] \tag{3}$$
   The logarithm limits the influence of outliers; the curvature term is used only for some PDEs ($\lambda_c$ per
   PDE).
4. **Update with memory and neighbour fallback:**
   $$E_r^{(k+1)} = \beta_E\,E_r^{(k)} + (1-\beta_E)\,E_r^{\mathrm{tgt},(k)},\qquad
   E_r^{\mathrm{tgt}} = \begin{cases}\hat E_r & r \text{ probed}\\[2pt]
   \frac{1}{|\mathcal{N}(r)|}\sum_{r'\in\mathcal{N}(r)}E_{r'} & \text{otherwise}\end{cases} \tag{4}$$
   with $\beta_E=0.9$. The **neighbour fallback** is what lets difficulty spread over the grid even where it was not
   probed.

The cost per update is $O(B_P)$ residual evaluations, independent of $N$.

### 3.3 Sampling distribution (Eq. 5, Algorithm 1)

Two intermediate distributions are built:
* **Tempered:** $\tilde p_r \propto (E_r+\varepsilon)^\alpha$. $\alpha$ sets how strongly points concentrate.
* **Neighbour-smoothed** (Algorithm 1, line 10):
  $$\bar p_r \propto \sum_{r'\in\mathcal{N}^+(r)}
  \frac{\exp\!\big(\kappa(E_r-E_{r'})\big)}{\sum_{s\in\mathcal{N}^+(r)}\exp\!\big(\kappa(E_r-E_s)\big)}\;\tilde p_{r'}.$$

These are combined with the previous distribution and a uniform floor:
$$p_r^{(k+1)} = (1-\eta)\Big[\beta_p\,p_r^{(k)} + (1-\beta_p)\big((1-\gamma)\,\tilde p_r^{(k+1)} + \gamma\,\bar p_r^{(k+1)}\big)\Big] + \frac{\eta}{R}. \tag{5}$$
* $\gamma$ (per PDE; 0.3 for Burgers) balances concentration against smoothing.
* $\beta_p$ damps changes between updates.
* $\eta$ keeps a floor of uniform exploration.

### 3.4 Importance-weighted loss (Eq. 6)

A batch of $B$ points $z_{j_b}$ is drawn from $q$: pick a region by $p$, then a pool point uniformly inside it. The PDE
loss is
$$\hat{\mathcal{L}}_{\mathrm{PDE}} = \frac{1}{B}\sum_{b=1}^B \bar w_{j_b}\,\rho(z_{j_b};\theta)^2,\qquad
w_j = (N q_j + \varepsilon)^{-\tau_k}, \tag{6}$$
with $\bar w$ normalised to batch mean 1:
* $\tau_k = 1$ gives full inverse-probability weighting (unbiased);
* $\tau_k = 0$ gives no correction;
* the paper ramps $\tau$ up during training.

**The paper's settings** (Table 1): $B_R=200$, $B_P=1500$, $\xi=0.3$, $K=1$, and per PDE:

| PDE | grid $(n_x,n_t)$ | neighbourhood | $\gamma$ | $\lambda_c$ |
|---|---|---|---|---|
| Allen–Cahn | 40 × 40 | 4 | 0.10 | 0.23 |
| Burgers | 25 × 25 | 4 | 0.30 | 0 |
| KdV | 36 × 30 | 4 | 0.15 | 0.025 |
| Schrödinger | 25 × 20 | 8 | 0.40 | 0.025 |
| VCMS-FL | 26 × 24 | 8 | 0.05 | 0 |
| VCMS-SD | 36 × 28 | 4 | 0.12 | 0 |

**The weakness we address:** the grid is fixed and chosen by hand for each PDE. Too coarse, and a cell is much wider
than the shock, so points cannot be concentrated on it. Too fine, and the probe budget is spread thin. A new problem
has no tuned grid.

---

## 4. Reproducing DREIS

### 4.1 Implementation

We wrote everything from the paper, as a Python package `dreis_lab` (version 0.12.0) with 85 automated tests. It
contains:
* six PDEs with reference solutions;
* uniform, DREIS and dynamic-grid samplers;
* a trainer with exact checkpoint/resume;
* inverse problems and L-BFGS polishing;
* an experiment registry, and analysis code that prints each notebook's pre-registered verdicts.

Experiments ran on Kaggle (2× Tesla T4, 4 runs in parallel) through 19 notebooks.

**Training protocol** (identical for every method):
* tanh MLP with 4 layers × 128 neurons, Adam with learning rate $10^{-3}$ decaying smoothly to 1%;
* 40k steps (Burgers), 60k (Allen–Cahn, Schrödinger, VCMS), 100k (KdV);
* residual batch 2048, plus 512 initial and 512 boundary points;
* pool $N=2^{17}=131{,}072$ uniform random points.

The paper gives only ranges for the network (3–5 layers, width 64–256, 40k–100k iterations, learning rate 7e-4 to 2e-3);
our values sit inside them.

### 4.2 Problems found and fixed during reproduction

1. **Step learning-rate decay** made the error swing by up to **13×** in the last 20% of training. We switched to smooth
   exponential decay: swings ≤ 1.4× on all six PDEs.
2. **Single end-of-training values were unreliable.** Our metric is the **median relative $L^2$ error over the last
   20% of training** (`l2re_med`).
3. **$\alpha$ and $\tau$ are not given.** We tuned them once on a held-out seed (1999), using the PDE residual on
   held-out points, **never the reference solution**. $\alpha=1,\tau=1$ came out clearly best on that criterion;
   $\tau=0.5$ was 2–3× worse.

### 4.3 Reproduction results (uniform vs DREIS on the paper's grid)

| PDE | ours: uniform → DREIS | ours: gain | paper: uniform → DREIS | paper: gain |
|---|---|---|---|---|
| Burgers | 1.13e-2 → 3.58e-3 | **3.11× (5/5 seeds)** | 4.44e-3 → 1.24e-3 | 3.59× |
| Schrödinger | 4.81e-2 → 2.31e-2 | 1.63× (1 seed) | 2.39e-2 → 5.65e-3 | 4.23× |
| KdV | 3.07e-2 → 2.31e-2 | 1.72× (1 seed) | 8.22e-2 → 8.11e-2 | 1.01× |
| VCMS-FL | 1.90e-3 → 1.73e-3 | 1.14× (1 seed) | 2.51e-3 → 9.29e-4 | 2.70× |
| VCMS-SD | 1.39e-3 → 1.32e-3 | 1.05× (4/5) | 1.18e-3 → 2.82e-4 | 4.18× |
| Allen–Cahn | 9.44e-3 → 9.19e-3 | 0.87×* (1 seed) | 1.93e-3 → 8.91e-4 | 2.16× |

*The paired ratio on the common seed; the multi-seed DREIS mean is shown in the arrow column.*

**Reading:**
* The main effect (DREIS ≫ uniform on Burgers) reproduces closely: 3.1× vs 3.6×.
* On KdV our absolute error is **3.5× lower than the paper's** (2.3e-2 vs 8.1e-2).
* The other gains are smaller than the paper's.
* Absolute errors are not directly comparable: the paper does not publish all training details, and the two VCMS
  problems use our own reconstructed reference solver.

We use the paper's method (E1) as the baseline for every comparison.

---

## 5. Our solution, DG-DREIS: the mathematics

DG-DREIS keeps every DREIS equation and adds a **dynamic partition**: the set of regions (leaves) changes during
training. To keep this correct, three things are changed or added.

### 5.1 Measure consistency: area-weighted regional mass

Let $a_r$ be the area of leaf $r$, normalised so that $\sum_r a_r = 1$. The paper's Eq. 5 gives every region the same
base weight: the floor $\eta/R$, the exploration $\xi/|\mathcal{R}|$, and the implicit "one region = one unit" in
$\tilde p_r \propto (E_r+\varepsilon)^\alpha$. On a fixed uniform grid this is the same as weighting by area, since
every $a_r = 1/R$. **On a refined grid it is not.**

**Why the literal formula breaks.** Take a cell $r$ with probability $p_r$ and split it into 4 children, each with the
parent's energy. Under "one region = one unit", each child gets the same tempered mass as the parent had. So the split
region's total mass becomes about $4\,p_r$, renormalised against everything else. Example with four equal cells, one
split:
* before: each holds 25%;
* after, by the paper's formula: 7 equal regions, so the split area holds $4/7 = 57\%$ of all points;
* after, by area: it keeps its 25%, now spread over four children.

Each further split multiplies again: after three levels, a refined cell can be oversampled by up to $\sim4^3$.

**Our formulas** (DG-DREIS, measure-consistent). With $w_r = a_r$:
$$\tilde p_r \propto a_r\,(E_r+\varepsilon)^\alpha,\qquad
\sigma_r \propto (1-\xi)\,p_r + \xi\,a_r,\qquad
p_r \leftarrow (1-\eta)\big[\cdots\big] + \eta\,a_r,$$
and the neighbour smoothing acts on the **density** $\tilde p_r/a_r$, multiplied back by $a_r$:
$$\bar p_r \propto a_r\,\frac{\sum_{r'\in\mathcal{N}^+(r)} c_{rr'}\,e^{-\kappa E_{r'}}\,(\tilde p_{r'}/a_{r'})}
{\sum_{r'\in\mathcal{N}^+(r)} c_{rr'}\,e^{-\kappa E_{r'}}}.$$
The $e^{\kappa E_r}$ factor of the paper's softmax cancels between numerator and denominator, so this is the paper's
smoothing with contact weights $c_{rr'}$ (section 5.2).

**Children at a split:** $p_c = p_r\,a_c/a_r$ ($= p_r/4$ for a 2×2 split) and $E_c = E_r$. Probability mass is
conserved exactly.

**Importance weights are unchanged:** $q_j = p_{r(j)}/n_{r(j)}$ and $w_j = (Nq_j+\varepsilon)^{-\tau}$, as in Eq. 6.
Because pool points are uniform, $n_r \approx N a_r$. So $N q_j \approx p_r/a_r$, the sampling density relative to
uniform, which is exactly what an unbiased estimator needs.

**Exact reduction (proved by test T1):** on a uniform grid with splitting off, every $a_r = 1/R$, so all formulas
reduce to the paper's. DG-DREIS without splitting **is** DREIS, bit for bit. The paper's method is a special case of
ours.

### 5.2 Contact-weighted neighbours

After refinement a large leaf can touch several small leaves along one edge. With plain neighbour averaging, four small
neighbours would together get four votes where one equal-size neighbour had one. We weight each neighbour pair by the
**length of the shared edge**, $c_{rr'}$, in the neighbour fallback of Eq. 4 and in the smoothing of Eq. 5:
$$E_r^{\mathrm{tgt}} = \frac{\sum_{r'\in\mathcal{N}(r)} c_{rr'}E_{r'}}{\sum_{r'\in\mathcal{N}(r)} c_{rr'}}\quad(\text{unprobed } r).$$
On a uniform grid all $c_{rr'}$ are equal, so this again reduces to the paper.

### 5.3 The split rule

Every $K_G = 500$ steps after a warm-up of $k_{\mathrm{warm}} = 5000$ steps, a **grid event** happens. The relative
difficulty of a leaf is
$$S_r = \frac{E_r}{\sum_s a_s E_s}\qquad(S_r=1 \text{ is an average leaf}).$$
A leaf is split when all of these hold:
1. $S_r > \theta_{\mathrm{split}} = 2$ for $P_{\mathrm{split}} = 2$ consecutive grid events (persistence, against
   noise);
2. its depth is below $D_{\max}$ (2 from the paper grid, 3 from a 4× coarser start);
3. every child would keep at least $n_{\mathrm{child}} = 8$ pool points;
4. the total number of leaves stays within $L_{\max}$. From the 4× coarser start this cap is **below the paper grid's
   cell count** (622 < 625 on Burgers), so ours never uses more cells than the paper.

Leaves are split hottest-first. The default split is 2×2 (a quadtree).

### 5.4 The merge rule

A complete family of siblings is merged back into its parent if **every** sibling has
$S < \theta_{\mathrm{merge}} = 0.5$ for $P_{\mathrm{merge}} = 3$ consecutive grid events. The parent gets the sum of
the children's probabilities.
* The gap between 2 and 0.5 is **hysteresis**: a cell cannot flip back and forth.
* Merging can only undo splits. For a too-fine start we therefore begin from the paper grid split once everywhere
  ($25\times25 \to 50\times50$ leaves), so easy regions can return to 25×25.

### 5.5 Direction-adaptive splitting (variant)

Our ablation (section 7.3) showed that the **direction** of a cut matters more than the number of children. In the
direction-adaptive variant each hot leaf chooses its cut:
1. Between grid events, every probe score $s_j = \log(1+\rho_j^2)$ that falls inside leaf $r$ is accumulated in
   $m = 4$ strips along $x$ and 4 strips along $t$. No extra residual evaluations are needed.
2. For each axis $d\in\{x,t\}$ compute the variance of the strip means (weighted by counts):
   $$V_d = \sum_{i=1}^{m} \frac{n_{d,i}}{n}\big(\bar s_{d,i} - \bar s\big)^2.$$
3. Cut along every axis with $V_d \ge \rho_{\mathrm{dir}}\cdot\max(V_x,V_t)$, where $\rho_{\mathrm{dir}} = 0.25$:
   * one axis if it clearly dominates (2 children);
   * both if they are similar (2×2).
4. With fewer than 64 probe points in the leaf there is no evidence, so it falls back to 2×2.
5. Depth is counted per axis, so the smallest possible cell equals the quadtree's.

This is the idea of the MISER integrator ("split the axis that reduces the variance most") inside DREIS.

### 5.6 Cost

* **Probing:** unchanged, $O(B_P)$ residuals per refresh.
* **Grid event:** every 500 steps, $O(L)$ work plus rebuilding the neighbour structure.
* **Measured overhead:** none worth noting. Wall-clock differences between methods (a few %) are smaller than the
  differences between Kaggle sessions. Direction-adaptive splitting reuses the probes and costs nothing extra
  (801 s vs 816 s in a CPU timing check).

### 5.7 The complete algorithm (one training step of DG-DREIS)

```
Input: pool P = {z_j} (N points, drawn once), leaves {Ω_r} with areas a_r (Σ a_r = 1),
       energies E_r, probabilities p_r, step k

 1. if k mod K == 0:                                  # energy refresh (paper Eqs. 3-5)
 2.     choose ≤ B_R leaves with σ_r ∝ (1-ξ) p_r + ξ a_r        # area-weighted exploration
 3.     split B_P probes over them ∝ p_r · sqrt(n_r); draw probes uniformly inside each leaf
 4.     Ê_r = mean over probes of log(1 + ρ²)  [+ λ_c log(1 + u_xx²)]
 5.     E_r ← β_E E_r + (1-β_E) · (Ê_r if probed else contact-weighted neighbour mean of E)
 6.     p̃_r ∝ a_r (E_r + ε)^α                                    # area-weighted tempering
 7.     p̄_r ∝ a_r · Σ_{r'∈N⁺(r)} c_rr' e^{-κE_r'} (p̃_r'/a_r') / Σ_{r'∈N⁺(r)} c_rr' e^{-κE_r'}
 8.     p_r ← (1-η)[β_p p_r + (1-β_p)((1-γ) p̃_r + γ p̄_r)] + η a_r ; normalise
 9.     (direction-adaptive only) add each probe score to its leaf's x-strip and t-strip sums
10. if dynamic and k ≥ k_warm and k mod K_G == 0:     # grid event (ours)
11.     S_r = E_r / Σ_s a_s E_s ;  persistence counters π_r ← π_r + 1 if S_r > θ_split else 0
12.     for hot leaves (π_r ≥ P_split, depth < D_max, hottest first, while L ≤ L_max):
13.         shape = 2×2  (or, direction-adaptive: axes with V_d ≥ ρ_dir · max V)
14.         split; each child c gets E_c = E_r, p_c = p_r · a_c / a_r   # mass conserved
15.     (merge) families with every S < θ_merge for P_merge events → parent, p = Σ p_children
16.     rebuild contact weights c_rr' and the point index of each leaf
17. draw B points: leaf r ~ Cat(p), then z_j uniform among the pool points of leaf r
18. q_j = p_r / n_r ;  w_j = (N q_j + ε)^(-τ_k), normalised to batch mean 1
19. loss = (1/B) Σ w_j ρ(z_j)² + w_ic L_IC + w_bc L_BC  [+ w_obs L_data for inverse problems]
20. one Adam step on θ (and on log ν in the inverse problem)
```

With dynamic = false and a uniform grid ($a_r = 1/R$, all $c_{rr'}$ equal), lines 2 and 5–8 are exactly the paper's
Algorithm 1.

---

## 6. How we tested (protocol)

**Metric.** Relative $L^2$ error $\|u_\theta - u_{\mathrm{ref}}\|_2 / \|u_{\mathrm{ref}}\|_2$ on the reference grid,
reported as the median over the last 20% of training.

**Paired comparisons.** Two methods A and B run with the same seeds. The seed fixes the pool, the network
initialisation, the batches and the probes, each from its own independent stream. For every common seed $s$ we take
$r_s = e_B(s)/e_A(s)$, and report
$$\text{ratio} = \exp\Big(\frac1n\sum_s \ln r_s\Big)\quad(\text{geometric mean}),\qquad
\text{wins} = \#\{s: r_s>1\}.$$
A ratio above 1 means the first-named method A is better. This matters because the seed alone moves the error by up to
**2.8×** on Burgers.

**Pre-registration.** Every notebook prints its rules and predictions, fixed before the run. Typical rules:
* **better:** ratio > 1.10 with ≥ 4/5 (or ≥ 8/10, or 12/15) wins;
* **not worse:** ratio ≥ 1/1.10.

**Honesty rules:**
* thresholds are never moved after the fact; narrow misses stay misses (two examples in sections 7.2 and 7.4);
* promising results are re-tested on **fresh seeds** never used for that method;
* wrong predictions are reported as wrong.

**Seeds:** 1999 for tuning; 2000–2009 for the main studies; 2010–2014 for the ablation and the sensitivity sweep;
2010–2014 as fresh seeds for the direction-adaptive confirmation.

---

## 7. Results

### 7.1 Main result: rescue from a too-coarse grid

Starting from a grid 4× coarser than the paper's (Burgers 6×6 = 36 cells instead of 625):

| PDE | fixed DREIS, coarse grid | ours from the coarse grid | ours vs fixed | ours vs paper grid (E1) |
|---|---|---|---|---|
| Burgers (15 seeds) | 6.02e-3 (36 cells) | 3.70e-3 (~344 cells) | **1.63× (15/15)** | 0.97 (8/15), with ~half the cells |
| Schrödinger (5 seeds) | 2.63e-2 (30 cells) | 2.26e-2 (~352 cells) | **1.16× (5/5)** | 1.02 (3/5) |

**What it shows:** from a bad grid our method recovers the paper's tuned-grid accuracy, without any tuning, using
about half the paper's cells. This is the project's most robust result. It was first seen as 1.78× (5/5), confirmed
as 1.69× (10/10), and holds at 1.63× over 15 seeds. It also holds on a different machine (1.71× on a CPU, section 7.9).

**A false positive we caught:** on the first 5 seeds, ours from 6×6 even beat the paper's grid (1.19×, 4/5). On 5
fresh seeds it was 0.82×. Pooled over 10 seeds it is 0.99. **We do not claim to beat DREIS on its own grid.**

### 7.2 Grid sensitivity: from 4× coarser to 4× finer

Burgers, pooled seeds. The paired ratio is against the best fixed grid (the paper's 25×25):

| grid / start | fixed DREIS: error (cells) | vs best | ours from this start: error (cells) | vs best |
|---|---|---|---|---|
| 6×6 | 6.02e-3 (36) | 0.60 | 3.70e-3 (344) | 0.97 |
| 12×12 | 5.23e-3 (144) | 0.71 | 4.09e-3 (454) | 0.91 |
| 25×25 (paper) | 3.58e-3 (625) | – | 3.71e-3 (1,561) | 0.96 |
| 50×50 | 4.30e-3 (2,500) | 0.86 | 4.04e-3 (3,380) | 0.92 |
| 50×50 + merging | – | – | 4.03e-3 (**1,958**) | 0.92 |
| 100×100 | 4.17e-3 (10,000) | 0.89 | – | – |

**Reading:**
* **Fixed DREIS is grid-sensitive:** its worst grid is 1.68× worse than its best (pooled; 1.71× in the registered
  10-seed test, rule S1 passed).
* **Ours stays within about 10% of the best fixed grid from every start** (errors 3–10.5% higher). The registered rule
  (ours at most 10% worse from every start, ratio ≥ 0.909) missed narrowly at the 12×12 start (0.905, i.e. 10.5% worse)
  and is recorded as failed. From the other starts it held.
* **Too-fine fixed grids hurt only mildly** (0.86–0.89×).
* **On Schrödinger even fixed DREIS is barely grid-sensitive** (worst/best 1.14×), and ours is within about 5% of the best
  from every start.

### 7.3 Ablation: which parts of the method matter

Our configuration from 6×6 (C3q) on Burgers, 5 fresh seeds, changing one thing at a time. Ratio > 1 means the variant
is better:

| change | ratio (wins) | meaning |
|---|---|---|
| paper's literal formula instead of area weighting | **0.47 (0/5)** | essential; worse than fixed 6×6 (0.70): 92% of points end up on 24% of the domain, and the error away from the shock grows 2.5× |
| split only along t | **0.65 (0/5)** | wrong direction loses the entire benefit |
| split only along x | 1.03 (4/5) | same accuracy with **4.7× fewer cells** (76 vs 361) |
| 3×3 split | 0.99 | no gain from more children |
| less or later refinement (depth 2, θ = 3, K_G = 2000) | 0.91–0.92 (0/5) | ~80% of the benefit kept |
| child mass by point count, plain neighbours, no persistence, no warm-up, θ = 1.5, K_G = 100, κ sign flipped | 0.97–1.04 | no measurable effect |

All four registered predictions held: A_lit hurts, t-only hurts, x-only is about equal, 3×3 gives no gain.

### 7.4 Direction-adaptive splitting

| comparison (Burgers) | seeds 2000–2009 | fresh seeds 2010–2014 | pooled 15 seeds | cells |
|---|---|---|---|---|
| D3 vs E3 (paper-grid start, **same cell count**) | 1.094 (10/10) | **1.098 (5/5)**, every seed 1.06–1.13 | **1.095 (15/15)** | 1,529 vs 1,561 |
| D3q vs C3q (6×6 start) | 1.096 (10/10) | 1.045 (5/5) | 1.079 (15/15) | 173 vs 361 |
| D3q vs fixed 6×6 | 1.86 (10/10) | 1.57 (5/5) | 1.76 (15/15) | – |

* **Confirmed on fresh seeds:** at the same number of cells, about 10% more accurate on Burgers. This is our first
  fresh-seed-confirmed accuracy gain over the 2×2 quadtree.
* **From the coarse start** the gain was smaller on the fresh seeds (1.045, just under the 1.05 bar, recorded as not
  confirmed), with **about half the added cells**.
* **On Schrödinger: neutral** (1.01). Its sharp peak is localised in both x and t, so there is no single good
  direction.
* **How it behaves:** cells cut along x first (70% of splits in the first 10k steps) until x reaches its finest level,
  then continue along t in the same shock cells.
* **Not made the default:** the notebook-12 adoption rule failed. That failure was a flaw in the rule: both methods
  hit the same cell cap, so "fewer cells" could not be measured. We kept the verdict anyway.

### 7.5 Merging

| | Burgers (10 seeds) | Schrödinger (5 seeds) |
|---|---|---|
| cells without / with merging | 3,380 → **1,958 (−42%)** | 3,173 → **2,252 (−29%)** |
| accuracy, with vs without | 1.00 (same) | 1.00 (same) |

* **Merging is a one-time clean-up:** 83–96% of merges happen right after the warm-up. The hard region does not move,
  so after the first coarsening there is nothing more to merge.
* **From a coarse start it never fires:** no sibling family was ever all-easy, because refined cells stay hard (the
  hottest child in a typical family was 5–15× the average).
* **With direction-adaptive splitting** (D3m): **9.5% more accurate (5/5) with 10% fewer cells**. The cells saved
  per split went into twice as many splits.

### 7.6 Other PDEs

| PDE | does the grid matter? (fixed coarse vs paper grid) | ours vs fixed coarse (4× coarser start; 2× for Allen–Cahn and VCMS) | verdict |
|---|---|---|---|
| Burgers | yes (1.68×) | **1.63× (15/15)** | helps |
| Schrödinger | mildly (1.14×) | **1.16× (5/5)** | helps |
| KdV (4× coarser, 63 cells) | **no**: 1.12 (2/3), within seed noise | 1.00 (2/5) | neutral |
| Allen–Cahn | no | 1.00 | neutral |
| VCMS-FL / VCMS-SD | no | 0.94 (2/3) / 1.01 | neutral |

**Pattern:** ours helps exactly where grid resolution matters, i.e. where the difficulty is concentrated in a thin
feature. It is neutral where the difficulty is spread out, and it was never clearly worse. On KdV our prediction
(that the coarse grid would hurt) was wrong: the earlier "2× coarser is 1.25× worse" came mostly from one bad seed.

### 7.7 Inverse problem: learning the viscosity of Burgers

**Setup:**
* $\nu$ is unknown; it is learned as $\log\nu$ together with the network, starting at 0.05 (16× the true
  $0.01/\pi = 3.18\times10^{-3}$);
* data: 2,000 observations of $u$ with 1% Gaussian noise;
* the loss gets a data term $w_{obs}\,\overline{(u_\theta - u_{obs})^2}$;
* the samplers choose only the residual points.

| method | after 40k Adam steps: u error / ν error | after L-BFGS polishing: u error / ν error |
|---|---|---|
| uniform | 3.28e-2 / 79% | 5.7e-4 / **0.36%** |
| fixed DREIS (paper grid) | 1.99e-2 / 44% | 6.4e-4 / **0.53%** |
| fixed 6×6 | 2.68e-2 / 62% | 5.8e-4 / **0.63%** |
| ours from 6×6 | 1.95e-2 / 43% | 5.7e-4 / **0.48%** |
| ours, direction-adaptive | 1.91e-2 / 42% | 5.7e-4 / **0.35%** |

**Adam phase.** The same ordering as the forward problem, all 5/5 seeds:
* DREIS beats uniform **1.65×** (u) and **1.80×** (ν);
* ours rescues the coarse grid **1.37×** / **1.44×**;
* ours matches the paper grid (1.02) with about half the cells.

No method had identified ν yet: all were still improving at step 40k.

**L-BFGS polishing.** L-BFGS uses curvature information from recent gradients and needs a deterministic loss. It runs
on a fixed set of 10,000 points drawn from each run's final sampling distribution, for up to 5,000 iterations (about
6 min per run).
* **ν is identified to ~0.5% by every method** (worst single run 1.5%).
* The u error of ~6e-4 is better than any of our forward results.
* **The sampler no longer matters:** uniform is slightly better than DREIS (0.89 on u, 1/5).

**Conclusion:** adaptive sampling speeds up the stochastic Adam phase; a deterministic L-BFGS finish erases the
difference.

### 7.8 Sensitivity of the untuned settings

Each untuned setting of C3q is halved or doubled (or set to a nearby value), Burgers, seeds 2010–2014. Ratio > 1 means
the **variant** is better:

| setting (default) | lower value | higher value |
|---|---|---|
| batch size (2048) | 1024: 0.82 (1/5), **matters** | 4096: **1.52 (5/5), better**, +6% time |
| IC/BC weight (1) | 0.3: **0.52 (0/5), matters** | 3: 1.63 (3/5), inconsistent |
| β_E, energy memory (0.9) | 0.8: 0.88 | 0.95: 1.22 (4/5) |
| β_p, probability memory (0.9) | 0.8: 1.13 (4/5) | 0.95: 0.93 |
| κ, neighbour weighting (1) | 0.5: 1.06 | 2: 1.13 (4/5), probably noise |
| η, uniform floor (0.05) | 0.02: 1.02 | 0.10: 1.00 |

**Reading:**
* **The loss settings matter more than the sampler settings.** Batch size and the IC/BC weights are shared by every
  method, so our comparisons remain fair; absolute errors could be ~1.5× lower with a larger batch.
* **The sampler's own settings are robust.** κ changes cell probabilities by at most ~2%, and both κ variants came out
  "better", which marks that as noise.
* **My prediction ("no variant is better") was wrong.** Single seeds move up to ±30% under any change, so the
  "better" variants need fresh seeds before any default is changed. The registered defaults are unchanged.

### 7.9 Reproducibility and hardware

| test | result |
|---|---|
| Same hardware (T4), 10 runs repeated 18 days later with code 0.12.0 instead of 0.4.0 | **10/10 bit-identical**, every one of the 80 logged evaluations per run |
| Checkpoint → resume vs uninterrupted run | identical (automated tests) |
| CPU threads 1 vs 4 | differ by ~1e-7 after 400 steps |
| Different hardware: laptop CPU vs T4 GPU (6 runs; Kaggle offered no P100) | 0/6 identical; per-run difference median **6.4%**, max 23.5%. One run's divergence: 0.03% at step 500, 0.3% at 1,000, 8% at 2,500, 34% at 5,000 |
| Conclusion on CPU | ours vs fixed 6×6 **1.71× (3/3)**, against 1.77× on T4 for the same seeds |

**Reading:** the code is exactly deterministic on the same hardware. On different hardware, rounding differences grow
until each run behaves like a different seed, but the paired multi-seed conclusions do not change. This is why every
claim uses 5–15 paired seeds. The CPU is about 10× slower (about 3 h per run vs 15–20 min on a T4).

---

## 8. Answers to the professor's questions, with proof

### 8.1 First review (12 October)

**Q: Run our method from a 50×50 start.**
* **Done** (notebooks 10, 10b): ours from the paper grid split once to 50×50 leaves, with and without merging.
* **Result:** within 8–9% of the best fixed grid on Burgers (0.92), and within 3% on Schrödinger (0.97).
* **With merging:** the same accuracy with 42% / 29% fewer cells, as easy regions merge back to 25×25.
* **Proof:** the table in section 7.2 and its Schrödinger counterpart, both computed by
  `analysis.grid_sensitivity_report`.

**Q: Why 4 children? Why not 5?**
* "4" was the quadtree convention from mesh refinement, which our sampler does not need. We tested the alternatives
  instead of defending the convention (notebook 11):
  * 2 children along x: same accuracy with 4.7× fewer cells;
  * 2 children along t: 0.65×;
  * 9 children: no gain.
* **The direction of the cut matters, not the number of children.** This led to direction-adaptive splitting:
  **~10% more accurate at equal cells on Burgers, confirmed on fresh seeds (15/15)**.
* **Proof:** sections 7.3 and 7.4.

**Q: Study DREIS closely, and related methods.**
* `docs/RELATED_WORK.md`: 48 references, each checked against its DOI or arXiv record. Full texts read for the
  three closest works. Summary in section 9.

**Q: Run an ablation study.**
* **Done:** 15 single changes on 5 fresh seeds; 3 of 15 matter. Proof: section 7.3.

### 8.2 Second review (14 October)

**Q1: How were the hyperparameters chosen, with proof?** Every setting carries one of three tags (Appendix B):
* **From the paper:** cited by page and table (Table 1 on p. 5; the ranges in Sec. 4.1).
* **Tuned by us:** α and τ on held-out seed 1999 by the held-out residual, never the reference solution; the
  learning-rate schedule from the measured 13× swings.
* **Ours:** justified by the ablation (section 7.3).

The remaining untuned defaults were **tested in a sensitivity sweep** (section 7.8). The sampler's settings are robust;
the batch size and the IC/BC weights matter, and they are shared by all methods, so comparisons stay fair.

**Q2: Papers related to DREIS and to our approach.** Section 9. The closest prior work is Trynda et al. 2025, read in
full: it refines a mesh and never coarsens, and it has none of DREIS's probing, neighbour propagation or importance
weights. Area weighting is standard in adaptive Monte Carlo (VEGAS, Foam); we show it is necessary inside DREIS.

**Q3: Does the implementation depend on the machine?**
* **Same hardware:** exactly reproducible (10/10 bit-identical, 18 days and 8 code versions apart).
* **Different hardware** (CPU vs GPU): single runs differ like different seeds (median 6.4%).
* **Conclusions:** unchanged (1.71× vs 1.77×).
* **Proof:** section 7.9, notebook 16, `scripts/run_hw_cpu.py`.

**Q4: Does the method work for inverse problems?**
* **Yes, with a limit.** On Burgers with unknown ν, DREIS and our grid make the Adam phase converge faster (1.65×,
  1.37×; 5/5). After the standard L-BFGS finish every sampler recovers ν to ~0.5%, with no final advantage.
* **Proof:** section 7.7, notebooks 14 and 14b.

**Q5: Other PDEs.**
* All six paper PDEs were tested, including a KdV test from a 4× coarser grid.
* Ours helps where the grid resolution matters (Burgers 1.63×, Schrödinger 1.16×) and is neutral elsewhere.
* **Proof:** section 7.6, notebooks 07, 10b, 13b.

**Q6: Merging of cells.**
* It saves 29–42% of cells at equal accuracy from a too-fine start, and never fires from a coarse start.
* Combined with direction-adaptive splitting: 9.5% more accurate with 10% fewer cells.
* **Proof:** section 7.5, notebooks 10, 10b, 13.

---

## 9. Related work and novelty

| family | examples | how points are chosen | relation to us |
|---|---|---|---|
| point-wise residual samplers | RAR (Lu et al. 2021), RAD (Wu et al. 2023), R3 (Daw et al. 2023) | add or resample individual points by residual | no cell partition |
| fixed-cell regional samplers | ASM I/II (Mao & Meng 2023), GRAR-PINN (Gao et al. 2025), **DREIS** | probabilities on a fixed grid | DREIS is our baseline; the grid is fixed |
| importance sampling for PINNs | DMIS (Yang, Qiu & Fu 2023) | tempered importance weights | DREIS adopted its weighting |
| mesh-guided collocation | **Trynda et al. 2025** (J. Comput. Sci. 91) | refine an FEM mesh where residual / size is high, then place points | closest prior art (below) |
| volume-weighted residuals | VW-PINNs (Song et al. 2024), ASRR-PINN (Zhou et al. 2025) | weight residuals by the volume a point represents | same principle as our area weighting, at a different level |
| adaptive Monte Carlo | VEGAS, MISER (Press & Farrar 1990), Foam (Jadach 2003) | split cells; probability ∝ volume × density; MISER splits the best axis | the origin of area weighting and of direction choice |

**Closest prior art: Trynda et al. 2025** (full text read 19 Oct).
* **What it does:** a nested FEM-style mesh guides collocation. An element is refined when its mean residual divided
  by its size exceeds a tolerance, and a fixed budget is placed by roulette, then uniformly inside the element.
* **What it lacks:** it never merges or coarsens; it has no DREIS probing, no neighbour propagation and no tempered
  importance weights; its tests are 1-D and 2-D spatial problems, with a time mesh listed as future work.

The idea "refine cells where the residual is high, then sample in them" is therefore **not new**.

**What is new, to our knowledge:**
1. A dynamic split/merge partition **inside DREIS**: decisions from the probed, neighbour-propagated energy field, with
   contact-weighted adjacency on a non-conforming quadtree, in space-time.
2. **Area weighting shown to be necessary** for a regional importance sampler on a refined grid, with the failure
   measured (0.47×) and an exact reduction to DREIS on a uniform grid.
3. The evidence framed as **robustness to the grid choice**, plus a **fresh-seed-confirmed** accuracy gain from
   direction-adaptive splitting on an axis-aligned feature.

---

## 10. Limitations, what did not work, and what we do not claim

**We do not claim:**
* higher accuracy than DREIS on its own tuned grid with the standard split (0.97–0.99×);
* that residual-driven refinement is a new idea;
* a final-accuracy advantage in inverse problems after L-BFGS.

**Ideas that failed** (notebook 09, all pre-registered):
* **Probe reuse** (feeding the highest-residual probe points into the batch): catastrophic, 0.15–0.33× (0/10).
  Gradients became dominated by a few points.
* **Full probe coverage of every cell:** 1.09 (4/10), not confirmed.
* **Probing every region at every refresh:** 1.04 pooled, not confirmed.
* **Global sharpening instead of local refinement** (raising α to match our concentration): 0.59×. Local refinement
  is not the same as global concentration.

**Rules that failed narrowly and stayed failed:**
* grid robustness from 12×12 (0.905 vs 0.909);
* direction-adaptive from 6×6 on fresh seeds (1.045 vs 1.05);
* the notebook-12 adoption rule (a design flaw in the rule: both methods hit the same cell cap).

**Predictions that were wrong:**
* KdV would be grid-sensitive (it is not);
* the direction shares on Burgers (x first, then t, not x only);
* no untuned setting would be clearly better (four passed the "better" rule).

**Limits of scope:**
* six benchmark PDEs, all in 1-D space + time;
* direction-adaptive confirmed on one PDE only;
* inverse tests on one PDE, one noise level and one data size;
* the different-hardware check used 3 seeds on one CPU;
* absolute errors are not comparable to the paper's tables (unpublished training details; our own VCMS reference).

---

## 11. Conclusions and next steps

**Conclusions.**
1. **DREIS reproduces:** 3.1× over uniform on Burgers, against the paper's 3.6×.
2. **A dynamic grid inside DREIS needs area weighting.** Without it the method fails (0.47×). With it, the paper's
   method is the exact special case on a uniform grid.
3. **DG-DREIS removes the need to hand-tune the grid** where resolution matters: a 6×6 start recovers the tuned grid's
   accuracy with about half its cells, on 15/15 seeds and on both GPU and CPU.
4. **Choosing the split direction** gives a confirmed ~10% gain at equal cells on an axis-aligned shock.
5. **Merging** saves 29–42% of cells from a too-fine start.
6. **In inverse problems** the benefit is faster convergence, not a better final answer.
7. **The method is neutral, not harmful,** where the grid does not matter.

**Possible next steps** (planned in `docs/NEXT_STEPS_PLAN.md`, not run):
* **Notebook 17 (~3 GPU-h):** confirm the better training settings (batch 4096, β_E 0.95, β_p 0.8) on fresh seeds, and
  check that the main conclusions keep their size with them.
* **Notebook 18 (~4 GPU-h, ~1 day of code):** new PDEs with sharper, more localised features: Burgers with ν/4 (exact
  Cole–Hopf reference) and a 2-D Poisson peak. Where resolution matters more, ours should help more, and might beat
  the paper's grid outright.
* **Paper:** finish the methods draft (`docs/PAPER_DRAFT.md`).

---

## Appendix A. Experiment names

| name | meaning |
|---|---|
| E0 / E1 | uniform sampling / fixed DREIS (the paper's method) on the paper grid |
| E3 | ours (DG-DREIS) from the paper grid |
| C1q / C3q | fixed DREIS / ours from a 4× coarser grid (Burgers 6×6) |
| C1 / C3 | the same from a 2× coarser grid |
| E4, F1 | fixed DREIS on a 2× / 4× finer grid |
| F3 / F3m | ours from a 2× finer (pre-split) start, without / with merging |
| D3q / D3 / D3m | direction-adaptive from 6×6 / the paper grid / the 2× finer start with merging |
| A_* | ablation variants of C3q (section 7.3) |
| H_* | sensitivity variants of C3q (section 7.8) |
| I0, I1, I1q, I3q, ID3q | inverse Burgers with the samplers of E0, E1, C1q, C3q, D3q; suffix L = after L-BFGS |
| HWT4_*, HWCPU_* | hardware-check reruns of C1q / C3q (section 7.9) |

## Appendix B. Every setting and its source

| setting | value | source |
|---|---|---|
| $B_R$, $B_P$, $\xi$, $K$ | 200, 1500, 0.3, 1 | paper, Table 1 caption (p. 5) |
| grid, neighbourhood, $\gamma$, $\lambda_c$ per PDE | Table in section 3.4 | paper, Table 1 |
| network, optimiser, iterations, learning rate | 4×128 tanh, Adam, 40k–100k, 1e-3 | inside the paper's ranges (Sec. 4.1) |
| $\alpha$, $\tau$ | 1, 1 (τ ramps up over 5k steps) | our tuning on seed 1999, held-out residual |
| learning-rate decay | smooth, to 1% | ours: step decay gave 13× swings |
| pool $N$ | 131,072 | ours: enough candidates in the smallest cells (a split is refused below 8 per child) |
| $\kappa, \beta_E, \beta_p, \eta$ | 1, 0.9, 0.9, 0.05 | assumptions; sweep: robust (section 7.8) |
| batch, IC/BC points, IC/BC weights | 2048, 512 + 512, 1 | assumptions; sweep: batch and weights matter, shared by all methods |
| $\theta_{\mathrm{split}}, P_{\mathrm{split}}, K_G, k_{\mathrm{warm}}, D_{\max}$ | 2, 2, 500, 5000, 2–3 | ours; ablation: robust except much later refinement |
| $L_{\max}$ | 2.5 × start cells by default; from 6×6 capped at 622 (< 625) | ours: from a coarse start, never more cells than the paper's grid |
| $\theta_{\mathrm{merge}}, P_{\mathrm{merge}}$ | 0.5, 3 | ours: hysteresis below $\theta_{\mathrm{split}}$ |
| direction rule: bins, $\rho_{\mathrm{dir}}$, minimum probes | 4, 0.25, 64 | ours; checked offline on trained models |
| inverse problem | ν start 0.05, 2,000 observations, 1% noise | ours (Raissi et al. use 2,000 points) |
| L-BFGS polishing | ≤ 5,000 iterations, 10,000 fixed points | ours (the standard finishing step for inverse PINNs) |

## Appendix C. Where everything is

| what | where |
|---|---|
| code and tests | `dreis_lab/`, `tests/` (85 tests) |
| Kaggle notebooks 00–16 | `notebooks/` (built by `scripts/build_notebooks.py`) |
| all runs | `results/v2_all` (570 runs; local, not in git) |
| full project report (33 pages) | `DREIS_Project_Report.docx` |
| short report (10 pages) | `report_implementation_DREIS_OUR_solution.docx` |
| every concept in simple terms (16 pages) | `explaination_full.docx` |
| answers to the review questions, with all REPORT tables | `docs/PROFESSOR_QA_OCT14.md` |
| related work (48 references) | `docs/RELATED_WORK.md` |
| methods paper draft | `docs/PAPER_DRAFT.md` |
| design and implementation notes | `docs/ARCHITECTURE.md`, `complete_solution.docx` |
| project summary and next-step plan | `summary.md`, `docs/NEXT_STEPS_PLAN.md` |

## Appendix D. Project timeline

| date | step | runs | outcome |
|---|---|---|---|
| 28 Sep | paper analysis; design document (`complete_solution.docx`) | – | measure-consistent design |
| late Sep | code, tests, Kaggle workflow; first reproduction (P3); tuning on seed 1999 (P3b) | 32 | smooth learning-rate decay, robust metric, α = τ = 1 |
| 30 Sep | baselines and multi-seed (notebooks 04–05) | 66 | DREIS 3.1× over uniform on Burgers; ours = DREIS on the paper grid |
| 30 Sep – 4 Oct | coarse starts (06–08); improvement ideas (09) | 152 | **coarse-start rescue 1.69× (10/10)**; one false positive caught; probe ideas failed |
| 12 Oct | **first review** (50×50 start, why 4 children, related work, ablation) | | |
| 12–14 Oct | grid sensitivity (10, 10b); ablation (11) | 160 | fixed DREIS grid-sensitive; area weighting essential; the direction of the cut matters |
| 14 Oct | **second review** (hyperparameters, related papers, machine, inverse, other PDEs, merging) | | |
| 14–15 Oct | direction-adaptive splitting (12, 13); inverse Burgers and L-BFGS (14, 14b) | 105 | ~10% gain at equal cells, fresh-seed confirmed; ν to 0.5% |
| 17 Oct | KdV from a 4× coarser grid (13b) | 15 | KdV not grid-sensitive; ours neutral |
| 19 Oct | Trynda, GRAR, ASRR read in full; novelty fixed; paper draft | – | three-point contribution kept |
| 20–21 Oct | sensitivity sweep (15); hardware check on T4 (16) and on a CPU | 76 | loss settings matter most; exact reproducibility; conclusion holds on CPU |

## Appendix E. Likely questions in the evaluation, with short answers

**"Is your method better than DREIS?"** Not on DREIS's own tuned grid (0.97–0.99×). Its value is that it does not
*need* a tuned grid: from a 4× coarser start it recovers the tuned grid's accuracy (1.63× over the fixed coarse grid,
15/15 seeds) with about half the cells. With direction-adaptive splitting it is ~10% more accurate at equal cells on
Burgers.

**"Why should we believe a 10% gain? Isn't that noise?"** It won on 15 of 15 paired seeds; by chance alone that has a
probability of about $2^{-15} \approx 3\times10^{-5}$. On the 5 fresh seeds, chosen after the effect was seen, every
seed was between 1.06 and 1.13.

**"What exactly is wrong with the paper's formula on a refined grid?"** Eq. 5 gives every region equal base weight
(floor $\eta/R$, tempering per region). After a split, four children each get a full region's weight, so the split
area's sampling mass roughly quadruples, again at every level. Weighting by area fixes it, and on a uniform grid it is
identical to the paper (section 5.1). Without it: 0.47×.

**"Why 4 children?"** It was the quadtree convention. We tested 2 (along x), 2 (along t), 4 and 9 children. The
direction matters, not the number (section 7.3), which led to direction-adaptive splitting (section 7.4).

**"Did you tune on the test data?"** No. Every threshold and prediction was written before each run. The only tuning
(α, τ) used a separate seed and the PDE residual on held-out points, never the reference solution.

**"Why does it not help on KdV or Allen–Cahn?"** Their difficulty is spread over the domain rather than concentrated
in a thin feature. There, grid resolution hardly matters even for fixed DREIS: a 63-cell grid is within ~12% of the
1,080-cell paper grid on KdV. So there is nothing to rescue, and ours is neutral, never worse.

**"Would results change on another computer?"** Single runs would: they differ like different seeds (median 6% on a
CPU). The conclusions would not: ours vs fixed 6×6 was 1.71× on the CPU vs 1.77× on the T4. On the same hardware,
results are bit-identical even weeks later.

**"Is it new?"** Refining cells where the residual is high is not new (Trynda et al. 2025). Doing it inside DREIS's
probed, neighbour-propagated, importance-weighted sampler, showing that area weighting is necessary, and adding merge
and direction choice in space-time is new as far as we found (48 references checked, the three closest read in full).

**"What would you do next?"** Confirm the better training settings on fresh seeds (notebook 17). Then test sharper and
more localised problems (Burgers with ν/4, a 2-D Poisson peak), where our method should help most (notebook 18).

