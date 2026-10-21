# Making regional importance sampling robust: DG-DREIS for PINN collocation

*Methods draft, 19 October 2026. Distilled from the mentor report, `docs/ARCHITECTURE.md`, and 494 Tesla T4 runs (`results/v2_all`). Not a fluids/heat/aero application paper. Do not claim that DG-DREIS outperforms DREIS on the paper’s tuned grid.*

**One-sentence contribution.** Robustness to the grid choice, area weighting as a necessary condition, direction-adaptive splitting as a confirmed improvement for axis-aligned features.

---

## Abstract

Physics-informed neural networks (PINNs) train a network by penalising the PDE residual at collocation points. DREIS (Yu et al.) replaces uniform collocation with a *regional* importance sampler: a **fixed, hand-tuned grid** of cells, a cheap probed energy field, neighbour propagation, and tempered importance weights. The DREIS paper itself lists an adaptive grid as future work.

We implement that future work as **DG-DREIS**: a dynamic partition (quadtree split/merge) *inside* DREIS, with two corrections that a naive tree would miss. Region probabilities must be **area-weighted** (measure-consistent); otherwise each split multiplies local sampling mass by four. Neighbour averaging must be **contact-weighted** on a non-conforming tree. A direction-adaptive split (choose $x$, $t$, or both per cell, as in MISER) is a *variant*, not the default.

On six paper PDEs, with pre-registered rules and paired seeds, the story is robustness rather than peak accuracy. From a $4\times$ coarser start, DG-DREIS beats fixed DREIS on the same coarse grid (Burgers $1.63\times$, $15/15$ seeds; Schrödinger $1.16\times$, $5/5$). Without area weighting the dynamic grid is *worse* than doing nothing ($0.47\times$). Direction-adaptive splitting is about $10\%$ more accurate at equal cell count on Burgers ($15/15$), and is not adopted as the default. Merging saves $29$–$42\%$ of cells at equal error. On inverse Burgers the sampler speeds up Adam but gives no final gain after L-BFGS. Where grid size does not matter (KdV, Allen–Cahn, VCMS), the method is neutral. We do **not** outperform DREIS on its tuned $25\times 25$ Burgers grid with plain $2\times 2$ splits.

---

## 1. Introduction

A standard PINN fits a network $u_\theta(x,t)$ by minimising data (initial/boundary, optional observations) plus the squared PDE residual $\rho^2$ at collocation points. Ordinary nets see only the data term. PINNs also force the PDE, using automatic differentiation for the derivatives in $\rho$.

Those collocation points are usually drawn once and held fixed (Latin hypercube, Sobol, a uniform grid). Adaptive PINN sampling then puts **more** points where the residual is still large. Residual, not the total loss, guides placement. Easy points are usually kept.

DREIS occupies a distinct niche in that family. It does not add the top-residual candidates from a global pool (RAR/RAD). It cuts the domain into $R$ rectangles, maintains a scalar energy $E_r$ per rectangle from a few probes, copies energy from neighbours when a cell is not probed, and samples cells with probability $p_r$ built from those energies. Tempered weights $(Nq_j+\varepsilon)^{-\tau}$ correct the bias of sampling the hard cells more often.

The grid is **chosen by hand per PDE** (DREIS Table 1: Burgers $25\times 25$, Schrödinger $25\times 20$, …). A badly chosen grid is a silent failure mode: too coarse, and the sampler cannot isolate the shock; too fine, and the probe budget is spread thin. The DREIS authors write that an adaptive grid which refines high-energy regions is future work (p. 11).

This paper supplies that grid, and then refuses to oversell it.

**What we claim**

1. A hierarchical, dynamic partition *inside* DREIS: split/merge from the probed, neighbour-propagated energy field, with contact-weighted adjacency on a non-conforming quadtree.
2. Area-weighted region mass is **necessary**. Literal per-cell formulas on a refined tree are catastrophic.
3. The right headline is robustness to the starting grid, plus a confirmed $\sim 10\%$ accuracy gain from direction-adaptive splitting on axis-aligned features (Burgers), **not** “we beat DREIS.”

**What we do not claim**

- Higher peak accuracy than DREIS on the paper’s tuned grid with the default $2\times 2$ quadtree.
- A new PINN architecture, a new loss, or a domain application (fluids, heat, chips).
- That residual-driven refinement is a new idea (Trynda et al. 2025 already refine a mesh and then sample in it).

---

## 2. Related work

A full, citation-checked survey is `docs/RELATED_WORK.md` (48 references). The map, in one page:

**Point-wise residual samplers.** RAR (Lu et al., SIAM Rev. 2021) grows a set by adding top-residual candidates. RAD / RAR-D (Wu et al., CMAME 2023) resample from a density $\propto |\varepsilon|^k$. R3 (Daw et al., ICML 2023) keeps high-residual points and redraws the rest. None of these own a *cell* partition.

**Fixed-cell regional samplers.** ASM I/II (Mao & Meng 2023) add points in the worst uniform subdomain. R-PINN (Lu et al., JCP 2026) keeps a *fixed* triangulation and dumps the adaptive budget into the top $\sim 2\%$ of elements. GRAR-PINN (Gao et al., J. Appl. Phys. 2025; full text read) evaluates residuals on a **fixed** sensor grid and draws extra Latin-hypercube points in rectangles around the hottest nodes. DREIS is closer to this family than to RAR, but with probing, neighbour fallback, and tempered IS.

**Mesh-guided collocation.** Trynda et al. (J. Comput. Sci. 91, 2025; full text read) is the closest prior art. A nested $h$-FEM mesh is a *guiding mesh*: elements with mean residual / size above a tolerance are broken; a fixed budget $N$ is placed by roulette on a piecewise-constant density, then uniformly inside the element. “Release” means stop refining, not coarsen. There is no sibling merge, no DREIS energy, no neighbour propagation, no tempered weights in the PINN loss, and the reported tests are 1-D/2-D spatial problems (a temporal mesh is listed as future work). The idea “refine cells, then sample in them” is therefore **not** new. The DREIS-specific machinery is.

**Measure consistency.** VW-PINNs (Song et al., 2024) weight each residual by a KDE estimate of the volume its point occupies. ASRR-PINN (Zhou, Tang & Chen, DAC 2025; method read) recursively splits 3-D-IC thermal subregions and volume-weights the loss. Foam (Jadach 2003) already takes cell probability $\propto$ volume $\times$ density. We apply the same principle at the *region-probability* level of a DREIS tree, and we measure what happens if one does not.

**Split geometry.** MISER (Press & Farrar 1990) bisects the axis that most reduces variance. Foam splits a chosen edge. Path guiding (Müller et al. 2017) splits and prunes a quadtree with mass-conserving children. Our default $2\times 2$ is the quadtree convention (Finkel & Bentley 1974; Samet 1984); our direction-adaptive variant is MISER’s idea inside DREIS, not a new split theory.

**Novelty, locked after those three full texts (2026-10-19).** Trynda overlap is real on “residual $\to$ refine $\to$ sample” and **not** large on probing, neighbour propagation, tempered regional IS, area-weighted $p_r$, or merge. We keep the three claims in the introduction. Direction-adaptive splitting stays a variant (registered rule). Optional extra PDEs are not required by this overlap.

---

## 3. Method

### 3.1 DREIS, as we implement it

Notation. Domain $\Omega\subset\mathbb{R}^2$ (space–time $(x,t)$). A **leaf** $r$ is an axis-aligned rectangle with area $a_r$ (normalised so $\sum_r a_r = 1$), candidate-pool count $n_r$, energy $E_r$, and sampling probability $p_r$. A fixed pool of $N=131{,}072$ Latin-hypercube points is indexed into leaves (CSR). Every $K$ steps:

1. Select $\le B_R$ leaves from a mixture of $p$ and uniform exploration.
2. Split $B_P$ probes over those leaves $\propto p_r\sqrt{n_r}$.
3. Energy from the mean of $\log(1+\rho^2)$ (optional curvature) at probes.
4. Unprobed leaves take a neighbour average.
5. EMA: $E \leftarrow \beta_E E + (1-\beta_E)E_{\mathrm{tgt}}$.
6. Build $\tilde p \propto w\,(E+\varepsilon)^\alpha$, mix with neighbourhood softmax smoothing, previous $p$, and a uniform floor $\eta$.

Each training step draws a residual batch by first sampling a leaf $\sim\mathrm{Cat}(p)$, then a pool point uniformly in that leaf. The residual term is importance-weighted, $w_j=(N p_r/n_r+\varepsilon)^{-\tau}$, batch-mean normalised (Katharopoulos & Fleuret 2018; DREIS Eq. 6). IC/BC terms are separate.

On a **uniform** grid, $w_r=1/R$ whether $w_r$ is “one per cell” or “cell area”. That is the exact-reduction property (test T1): DG-DREIS with splitting off and a paper grid **is** DREIS.

### 3.2 What a naive tree would get wrong

If every cell counts once ($w_r=1/L$), splitting a hot cell into four children **quadruples** its sampling mass. The tree then starves the rest of $\Omega$. This is not a PINN curiosity; it is the reason Foam and VEGAS weight by volume.

DG-DREIS sets $w_r=a_r$ (area / domain area). After a $2\times 2$ split, each child inherits $p_c=p_r/4$ and $E_c=E_r$. Mass is conserved. Ablation A_lit turns this off and keeps every other knob: $0.47\times$ vs the default, worse than a fixed coarse grid.

On a non-conforming quadtree a leaf may touch several neighbours along one side. Unweighted adjacency treats a long contact and a sliver the same. We weight neighbour averages by shared edge length (contact adjacency). Ablation A_adj finds **no** accuracy effect on Burgers; we keep it as geometric correctness, not as a performance trick.

### 3.3 Split and merge

Every $K_G$ steps after a warm-up $k_{\mathrm{warm}}$, a leaf is eligible to split if its relative energy $S_r=E_r/\sum_s w_s E_s$ stays above $\theta_{\mathrm{split}}$ for $P_{\mathrm{split}}$ consecutive decisions, depth $<D_{\max}$, both children would keep $\ge n_{\mathrm{child}}$ pool points, and the leaf count would stay $\le L_{\max}$.

Default geometry is $2\times 2$. Completeness: a complete sibling family whose members are all cold ($S<\theta_{\mathrm{merge}}$ for $P_{\mathrm{merge}}$ decisions) may merge. Merging almost never fires from a **coarse** start (the refined cells stay hard). It is a cell-economy tool from a too-fine start.

**Direction-adaptive variant** (`split_dir="adaptive"`; not the default). Between grid events, probe scores accumulate in `dir_bins` strips along $x$ and along $t$ (no extra residual evaluations). A hot leaf splits along each axis whose between-strip variance is at least `dir_rho` times the stronger axis, subject to per-axis depth. With too few probes it falls back to $2\times 2$. This is MISER’s “split the informative axis” inside DREIS. Registered rule: **do not** make it the default on the strength of Burgers alone.

### 3.4 Training protocol (shared by every method)

Tanh MLP $4\times 128$, Adam, learning rate $10^{-3}$ decaying smoothly to $1\%$ of that value (step decay produced up to $13\times$ end-of-training swings). $40$k steps on Burgers, $60$k on Allen–Cahn / Schrödinger / VCMS, $100$k on KdV. Residual batch $2048$, $512$ IC and $512$ BC points. Metric: relative $L^2$ error (L2RE), **median over the last $20\%$ of training** (`l2re_med`), to kill end-of-training spikes. Comparisons are paired by seed. A “better” claim requires $>10\%$ and $\ge 4/5$ (or $8/10$) wins, then confirmation on fresh seeds. Failed rules stay failed; thresholds are never moved.

Untuned defaults ($\kappa$, $\beta_E$, $\beta_p$, $\eta$, batch size, IC/BC weights) are shared by all methods. $\alpha=1$, $\tau=1$ were tuned **once** on held-out seed $1999$ by held-out PDE residual, never using the reference solution.

---

## 4. Experiments

Six paper settings: Allen–Cahn, Burgers, KdV, Schrödinger, VCMS-FL, VCMS-SD. Reference data: Raissi `.mat` files where they exist; our ETDRK4 Allen–Cahn solver (the paper’s equation form, not the common dataset); our finite-volume VCMS reconstruction.

**494** protocol-v2 runs on Tesla T4, plus notebooks 15–16 (sensitivity of the untuned defaults; hardware check on a P100). Code `dreis_lab` 0.12.0, $85$ CPU tests including exact reduction on a uniform grid.

Main contrasts (see `dreis_lab/experiments.py`):

| ID | Meaning |
|---|---|
| E0 | Uniform collocation |
| E1 | Fixed DREIS, paper grid |
| C1q | Fixed DREIS, $4\times$ coarser ($6\times 6$ on Burgers) |
| C3q | DG-DREIS from that coarse start, depth $3$, cell cap below the paper grid |
| E3 / F3 / F3m | DG-DREIS from the paper grid / $2\times$ finer pre-split / same with merging |
| A_* | One-at-a-time ablations of C3q |
| D3q, D3 | Direction-adaptive from $6\times 6$ / paper grid |
| I* / I*L | Inverse Burgers (learn $\nu$), then L-BFGS polish |

We report misses: the pre-registered “within $10\%$ of the best fixed grid from every start” rule failed at $12\times 12$ ($0.905$ vs $0.909$). An earlier “beats DREIS $1.19\times$ on the paper grid” was a false positive ($0.99$ on ten seeds).

---

## 5. Results

Headline numbers use the same convention as the reports: ratio $>1$ means the **first** named method is more accurate.

### 5.1 Reproduction of DREIS

On Burgers, fixed DREIS beats uniform $3.11\times$ ($5/5$ seeds). Energy fields match the paper’s shock band / moving-source diagonal / interface stripes. Absolute errors are not comparable one-to-one: the DREIS paper omits most training settings. Between-method comparisons in our protocol are fair (identical pool, network, budget, paired seeds).

### 5.2 Robustness to the grid, not peak accuracy

From a $4\times$ coarser start, C3q vs C1q:

- Burgers: $1.63\times$ ($15/15$ seeds; $1.69\times$ on the original ten). About $335$ leaves vs $36$ fixed, still well under the paper’s $625$.
- Schrödinger: $1.16\times$ ($5/5$).

Fixed DREIS on Burgers varies $1.71\times$ across grids from $6\times 6$ to $100\times 100$. DG-DREIS stays near the tuned-grid error from every start we tried ($\sim 1.09\times$ spread), except the narrow miss at $12\times 12$ noted above. Too-fine starts ($50\times 50$, $100\times 100$) cost little for either method.

**At the paper’s tuned grid**, the $2\times 2$ quadtree (E3) is equal or slightly worse than E1 on Burgers (ten seeds). Grid resolution is not the bottleneck there. We do not write “we outperform DREIS.”

Where the grid size does not matter — KdV (notebook 13b: C3q vs C1q ratio $1.00$), Allen–Cahn, both VCMS cases — DG-DREIS is **neutral**. It never clearly hurt.

### 5.3 Area weighting is necessary

Ablation on C3q, Burgers, seeds $2010$–$2014$. Turning off area weighting (A_lit, paper per-region formulas) yields $0.47\times$ ($0/5$): worse than the fixed $6\times 6$ grid. About $92\%$ of sampling mass lands on $24\%$ of the domain. Error outside the shock more than doubles. This is the over-concentration we predicted before writing the sampler.

Child mass by count vs area, contact-weighted adjacency, persistence, warm-up, and the cell cap: no measurable effect. Less or later refinement (depth $2$, $\theta_{\mathrm{split}}=3$, $K_G=2000$) keeps about $80\%$ of the coarse-start benefit.

### 5.4 Direction-adaptive splitting (variant, not default)

On Burgers, at **equal cell count** (both methods hit $L_{\max}$ from the paper grid), D3 vs E3 is $\approx 1.10\times$ ($15/15$ pooled; fresh seeds $2010$–$2014$ all win, $1.06$–$1.13$). From $6\times 6$, D3q uses about half the added cells of C3q at similar or slightly better accuracy. Schrödinger: neutral. Split-shape ablation already showed why: $x$-only matches $2\times 2$ with $4.7\times$ fewer cells; $t$-only is $0.65\times$; $3\times 3$ adds nothing. The Burgers shock is a thin band in $x$ that lasts in $t$.

Registered verdict: **not** the default. One axis-aligned PDE is not a licence to flip the quadtree. A second axis-aligned PDE would be required before that change; it is optional future work, not this paper.

### 5.5 Merging is cell economy

From a too-fine start, merging returns $29\%$ (Schrödinger) to $42\%$ (Burgers) of the cells at equal error. Combined with direction-adaptive splitting it is $9.5\%$ more accurate ($5/5$) with $10\%$ fewer cells (the saved budget is spent on more splits). From a coarse start it never fires: refined cells stay hard. C3m was therefore not run as a main line.

### 5.6 Inverse Burgers

Unknown viscosity $\nu$, $2{,}000$ observations with $1\%$ noise, start $16\times$ too large. After $40$k Adam steps: DREIS vs uniform $1.65\times$ on $u$ ($5/5$); C3q vs C1q $1.37\times$. No method had identified $\nu$ yet (errors $42$–$79\%$). After L-BFGS on $10{,}000$ points from each sampler’s final distribution, every method recovers $\nu$ to $\sim 0.5\%$ and $u$ error $\sim 6\times 10^{-4}$. Uniform is then slightly better than DREIS. The sampler speeds the stochastic phase; it does not improve the polished answer.

### 5.7 Sensitivity of the untuned defaults (notebook 15)

One-at-a-time $\times 1/2$ and $\times 2$ (or a nearby value) of $\kappa$, $\beta_E$, $\beta_p$, $\eta$, batch size, and IC/BC weights on C3q, Burgers, seeds $2010$–$2014$. Pre-registered verdicts: **insensitive** if the ratio vs C3q sits in $[1/1.10,\,1.10]$; **MATTERS** if the default is $>10\%$ better on $\ge 4/5$ seeds; **BETTER** if the variant is, which would need fresh seeds before adoption. Prediction, written before the run: most variants insensitive; batch size and IC/BC weights most likely to matter; no variant BETTER by $>10\%$ on $4/5$ seeds.

**Result (60 new runs plus the 5 reused notebook-11 C3q baselines, 20 Oct, T4$\times$2; ratio $>1$ = variant better).** The prediction "no variant BETTER" was wrong: four variants passed the BETTER rule. **Registered defaults unchanged.**

| setting (default) | lower value | higher value |
|---|---|---|
| batch size (2048) | 1024: $0.82$ ($1/5$), MATTERS | 4096: $1.52$ ($5/5$, every seed $1.28$–$1.91$), BETTER; $+6\%$ wall time |
| IC/BC weight (1) | 0.3: $0.52$ ($0/5$), MATTERS | 3: $1.63$ ($3/5$, seeds $0.76$–$3.96$), unclear |
| $\beta_E$ (0.9) | 0.8: $0.88$ ($3/5$), unclear | 0.95: $1.22$ ($4/5$), BETTER |
| $\beta_p$ (0.9) | 0.8: $1.13$ ($4/5$), BETTER | 0.95: $0.93$ ($1/5$), insensitive |
| $\kappa$ (1) | 0.5: $1.06$ ($4/5$), insensitive | 2: $1.13$ ($4/5$), BETTER |
| $\eta$ (0.05) | 0.02: $1.02$, insensitive | 0.10: $1.00$, insensitive |

Reading:
- **The loss settings dominate.** Batch size and IC/BC weights give the large, consistent effects. These settings are shared by every method, and all our comparisons used the same values, so the relative conclusions are unaffected. Absolute errors could be about $1.5\times$ lower with a larger batch.
- **The sampler's own settings are robust.** $\eta$ is insensitive. The $\kappa=2$ "BETTER" is probably noise: $\kappa$ changes cell probabilities by at most $\sim 2\%$, and both directions came out better. $\beta_E$ and $\beta_p$ move in consistent directions (smoother energies, faster-reacting probabilities) by $13$–$22\%$; they need fresh seeds.
- **Caution.** Any perturbation moves single seeds by up to $\pm 30\%$, and the default C3q runs on seeds 2013–2014 are among its worst, which inflates "better" by regression to the mean. No default is changed without a fresh-seed confirmation.

### 5.8 Hardware (notebook 16)

All $494$ protocol-v2 runs used Tesla T4. Notebook 16 (19 Oct) reran C1q/C3q on Burgers seeds $2000$–$2004$; the session GPU was **T4** (`HWT4_*`), not P100. **HW3 holds:** C3q vs C1q **$1.78\times$ ($5/5$)** on the new session. **HW1 holds (checked locally against the originals):** all $10$ reruns are bit-identical to the original runs, including every one of the $80$ logged evaluations per run. The originals were made 18 days earlier with code 0.4.0 on other Kaggle T4 machines; the reruns used code 0.12.0. Only wall-clock time differs. **HW2 (different hardware, laptop CPU; Kaggle offered no P100):** C1q/C3q on seeds $2000$–$2002$. $0/6$ runs are identical; the per-run difference is median $6.4\%$, max $23.5\%$. For C1q seed $2000$ the two runs agree to $0.03\%$ at step $500$ and drift to seed-like differences by step $5{,}000$. **HW3 holds on CPU:** C3q vs C1q $1.71\times$ ($3/3$), against $1.77\times$ on T4 for the same seeds. Reproducibility is exact on the same hardware type; across hardware, single runs move like seeds, and paired multi-seed conclusions do not change.

---

## 6. Limitations

- No accuracy gain on DREIS’s tuned $25\times 25$ with plain $2\times 2$. The headline must not be inverted.
- Residual-based refinement fails (is neutral) when difficulty is not spatially concentrated (KdV, Allen–Cahn, VCMS). That is a feature of the claim, and a limit on where to apply it.
- Inverse Burgers: sampler does not beat L-BFGS. One PDE, one noise level, one data size.
- Direction-adaptive gain confirmed on Burgers, not on Schrödinger. Default stays $2\times 2$.
- Merging does not help accuracy from a static shock. A moving hard region would be needed to see merge affect error, not only cell count.
- Absolute errors are not comparable to the DREIS tables (unpublished training settings; VCMS is our reconstruction).
- We did not re-implement RAD, R3, ASM II, DMIS, or Trynda’s $h$-FEM sampler as extra baselines. The paper is “DREIS + a dynamic grid,” not a bake-off of every adaptive PINN.
- Hardware last-bits: see §5.8.
- Untuned DREIS knobs: see §5.7.

---

## 7. Conclusion

DREIS already knew how to sample hard regions on a grid someone chose well. DG-DREIS makes that sampler **safe when the grid is chosen badly**, provided the cell probabilities stay area-weighted. Direction-adaptive splitting is a real, confirmed extra on Burgers-like shocks, and it is not the default. That is the paper.

---

## References

See `docs/RELATED_WORK.md` §10. Key items: Yu et al. DREIS (unpublished preprint); Wu et al. 2023; Lu et al. 2021; Mao & Meng 2023; Trynda et al. 2025; Gao et al. GRAR 2025; Zhou et al. ASRR 2025; Song et al. VW-PINNs 2024; Press & Farrar MISER 1990; Jadach Foam 2003; Katharopoulos & Fleuret 2018.

## Reproducibility

`dreis_lab` 0.12.0, `tests/` (85), `notebooks/00`–`16`, `docs/KAGGLE.md`. Reports: `report_build/compute.py` → `figs.py` → `node build_mentor.js`. Training outputs (`results/`, $\sim 1$ GB) are not in git.
