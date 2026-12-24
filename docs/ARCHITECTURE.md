# DG-DREIS — Solution Architecture

Overview of the code in `dreis_lab/`. Equation tags (C1, S3, …) refer to the original design notes (v2.0); the method as published is described in `paper_journal/main.tex`.

## 1. The method in one picture

```
                     ┌──────────────────────── PERSISTENT STATE ────────────────────────┐
                     │ candidate pool C (N pts, fixed)   leaves L^(k): bounds, depth, n_r │
                     │ energy E_r   probability p_r   persistence π_r   mass weight w_r   │
                     │ adjacency A (contact weights c_rs)   CSR index: points of each leaf│
                     └───────────────────────────────────────────────────────────────────┘
                                      ▲ updates                    │ reads
 every K steps ┌──────────────────────┴──────────────┐             │
 (energy       │ A. ENERGY REFRESH  (DREIS core)     │             │
  refresh)     │ A1 select ≤B_R leaves  σ=(1-ξ)p+ξw   (C1)         │
               │ A2 split B_P probes ∝ p√n            (Eq.B4)      │
               │ A3 residual (+curvature) at probes → Ê (Eq.3)     │
               │ A4 E_tgt = Ê (probed) | contact-mean of nbrs (C4) │
               │ A5 E ← β_E E + (1-β_E) E_tgt         (Eq.4)       │
               │ A6 p̃ ∝ w (E+ε)^α                     (C6)         │
               │ A7 p̄ = w·softmax-smoothed density    (C7a,b)      │
               │ A8 p ← (1-η)[β_p p+(1-β_p)((1-γ)p̃+γp̄)] + η w (C8)│
               └──────────────────────┬──────────────┘             │
 every K_G     ┌──────────────────────┴──────────────┐             │
 steps, k ≥    │ B. GRID DECISION  (our extension)   │             │
 k_warm        │ B1 S_r = E_r / Σ w E                  (S1)        │
               │ B2 persistence π_r                    (S2)        │
               │ B3 guards: depth, n_child, L_max      (S3)        │
               │ B4 split: E_c=E_r, p_c=p_r/4, π_c=0   (S4)        │
               │ B5 rebuild CSR index, areas, adjacency            │
               └─────────────────────────────────────┘             │
 every step    ┌─────────────────────────────────────┐             │
               │ C. SAMPLE + TRAIN                   │◄────────────┘
               │ C1 r_b ~ Cat(p), j_b ~ U(points of r_b)  (C9)     │
               │ C2 w_j = (N p_r/n_r + ε)^-τ_k, / batch mean (Eq.6)│
               │ C3 loss = mean(w̄ ρ²) + IC/BC ;  Adam step        │
               └─────────────────────────────────────┘
```

**Mass weight `w_r`** is the single switch between the paper and our correction:

| mode | w_r | meaning |
|---|---|---|
| `area` (ours) | a_r = area / domain area | DREIS as a density over Ω (measure-consistent) |
| `literal` (paper / V1 guide) | 1 / L | every region counts once |

On the paper's uniform grid both are 1/R, so the two modes are identical: that is the exact-reduction guarantee (test T1).

## 2. Methods as configurations of one sampler

| Experiment | sampler | grid | weighting | adjacency | split | split mass |
|---|---|---|---|---|---|---|
| E0 Uniform | uniform | – | – | – | – | – |
| E1 DREIS (paper) | regional | paper | literal | unweighted | off | – |
| E2 regression | regional | paper | area | contact | θ = ∞ | – |
| E3 DG-DREIS (ours) | regional | paper → quadtree | area | contact | on | area (p/4) |
| E4 fixed-fine | regional | 2× paper | literal | unweighted | off | – |
| E5 literal V1 | regional | paper → quadtree | literal | unweighted | on | area (p/4) |
| E6 α-matched | regional | paper | literal | unweighted | off (α raised) | – |
| E7 / A2 | as E3 | | | | on | count |
| E8 / A3 | as E3 | | | unweighted | on | area |
| E9 | E1/E3 with s_κ = −1 | | | | | |

Later configurations (`dreis_lab/experiments.py` is the full registry):

| IDs | meaning |
|---|---|
| C1, C1q / C3, C3q | fixed DREIS / ours from a 2× / 4× coarser start (C3q: depth 3, cell cap below the paper grid) |
| F1 / F3, F3m | fixed 4× finer grid / ours from a 2× finer pre-split start, F3m with merging |
| A_* | notebook-11 ablations of C3q (one change each) |
| D3q, D3, D3m | direction-adaptive splitting from the 6×6 start / paper grid / 2× finer start with merging |
| I0, I1, I1q, I3q, ID3q | inverse Burgers (ν learned) with the samplers of E0, E1, C1q, C3q, D3q |
| I0L … ID3qL | the same runs polished with L-BFGS (`polish_from`) |
| H_* | notebook 15: C3q with one untuned setting changed (κ, β_E, β_p, η, batch size, IC/BC weights) |
| HW<tag>_C1q, HW<tag>_C3q | notebook 16: C1q/C3q rerun on another GPU, tagged by GPU type (`gpu_tag`, `hardware_ids`) |
| C1q+, C3q+, D3q+ | notebook 18: C1q/C3q/D3q with only A1-confirmed training settings (`register_improved`) |
| settings `burgers_sharp`, `poisson_peak` | notebook 19: ν/2 Burgers (exact Cole–Hopf ref, log-space quadrature) + 2D Poisson peak; same E0/E1/C1q/C3q/D3q IDs |

## 3. Software layers

```
dreis_lab/
  config.py       RunConfig dataclass + per-setting paper values
  pdes.py         5 PDEs: residual, curvature, IC/BC loss, domain, reference loader
  reference.py    VCMS FV/BDF solver, Allen–Cahn ETDRK4 solver, .mat loaders
  model.py        tanh MLP with input normalisation
  grid.py         leaves, half-open geometry, split, CSR point index, areas, adjacency
  samplers.py     UniformSampler, RegionalSampler (A, B, C blocks above)
  metrics.py      L2RE/MAE/ME, mechanism + refinement diagnostics, iso-accuracy
  trainer.py      training loop, schedules, eval, checkpoint/resume, cost counters, inverse coefficient + observations
  polish.py       L-BFGS polishing of a finished run on a fixed collocation set (notebook 14b)
  experiments.py  registry (E*, C*, F*, A_*, D*, I*, I*L) → config overrides
  analysis.py     run loading and the pre-registered report of every notebook
  runner.py       batch execution, skip-completed, multi-process per GPU, REPORT block
tests/            pytest T1–T52 (98 tests, CPU)
notebooks/        thin Kaggle drivers (00_setup, 01_reference, 02_baseline, …)
```

Data flow: `pool (seeded) → sampler state → batch indices → trainer → logs` ; results per run in
`results/<exp>/<setting>/seed<s>/{config.json, log.csv, steps.npz, final.json, grid_*.npz, ckpt.pt}`.

## 4. Implementation notes (deviations from the doc, stated explicitly)

- **Probe points** are drawn uniformly *with replacement* inside each selected leaf (vectorised). With ~7 probes among ≥8–130 points, duplicates are rare; stated as a deviation from "subset".
- **Probe-region selection without replacement** uses the Gumbel-top-k trick, which is exactly successive sampling proportional to σ.
- **Adjacency** is rebuilt fully after each grid event (vectorised, O(L²), rare) instead of the local update; test T8 is therefore not needed.
- **Empty leaves never exist**: the paper grids are asserted non-empty at N = 131,072 and the split guard rejects children with < n_child points, so V^(k) = L^(k) and ā_r = a_r.
- **Softmax smoothing** simplifies exactly: W_rr' ∝ c_rr' exp(−s_κ κ E_r'), because the exp(s_κ κ E_r) factor cancels in the row normalisation. So with s_κ = +1 (as printed) a region weights **cooler** neighbours more.
- **Split invariance (S5)** holds exactly for p̃ and the floor. For p̄ it holds only **approximately**, because children see a different smoothing stencil than their parent. The doc's statement for p̄ is corrected here.
- **Split shapes (0.8.0+).** `Grid.split(parents, kx, kt)` takes ints or per-parent sequences; children are appended
  parent by parent in increasing parent index, x-major inside a parent. Each leaf tracks `lx`, `lt` (refinement levels
  along x and t) besides `depth` (number of splits on its path). Sibling groups are detected by area tiling, so
  `merge` inverts any split shape and restores `lx`/`lt`.
- **Direction-adaptive splitting (0.9.0, `split_dir="adaptive"`, notebook 12).** Between two grid events, every probe
  score is added to per-leaf accumulators binned into `dir_bins` strips along x and along t (no extra residual
  evaluations). At a grid event a hot leaf is halved along each axis whose between-strip variance is
  ≥ `dir_rho` × the stronger axis', restricted to axes with level < D_max. With < `dir_min` probe points the rule
  falls back to 2×2; if only an exhausted axis is informative, the leaf is not split. The accumulators reset at every
  grid event. With `split_dir="fixed"` the code is bit-identical to 0.8.0.
  Observed in notebook 12: refinement goes along x first until x reaches D_max, then continues along t in
  those same cells (97–100% of t-refined cells already have full x-depth). With a binding `L_max` cap the cell count
  equals the quadtree's, so compare accuracy at equal budget there.
- **Inverse problems (0.10.0, `inverse=True`, notebook 14).** The PDE coefficient named by `inv_param` (Burgers: `nu`)
  becomes a trainable `log` value, optimised by the same Adam optimiser as the network (own parameter group,
  learning rate `inv_lr_mult` × lr, default 1×) and written onto the PDE object. CPU check (seed 2000): ν fell from
  0.05 to ~0.012–0.013 by step 6,000 together with the u error. With a 10× ν learning rate it was no faster: ν follows how sharply
  the network resolves the shock, so the ν error measures how fast each sampler resolves it
  before each step's residuals (`set_param`). `n_obs` observations are drawn once from the reference grid with their
  own seed stream (6th child of the run's SeedSequence, so the five existing streams are unchanged), with Gaussian
  noise `obs_noise` × std(u). The data loss uses all observations every step, weighted by `w_obs`. The sampler is
  unchanged: it chooses only the residual points. `log.csv` gains `nu`, `param_err` and `obs_loss`; `final.json` gains
  an `inverse` block, and `robust_last20.param_err` is the ν metric. With `inverse=False` the code is bit-identical
  to 0.9.0 (checked on E0, E1, C3q, D3q and F3m with merges).
- **L-BFGS polishing (0.11.0, `polish_from`, `dreis_lab/polish.py`, notebook 14b).** `train()` hands a config with
  `polish_from` to `polish()`. This loads the finished source run (same setting, seed and `out_dir`: `model_final.pth`,
  the learned coefficient from `final.json`, the final sampler snapshot `grid_step{iterations}.npz`). It draws a fixed set of
  `n_colloc` residual points from that run's final distribution: regions by p, uniform inside; a uniform source gives
  uniform points. The points get the training importance weights (density^-τ, mean 1). IC/BC points are fixed by
  re-seeding their generator at every evaluation, and the observations are those of the source run (`make_obs`). The
  loss is therefore deterministic. `torch.optim.LBFGS` (strong Wolfe, history 50) runs in chunks of `lbfgs_chunk`
  iterations up to `lbfgs_iters`, with one evaluation per chunk. It stops early when a chunk makes no progress, and
  restores the last good state on a non-finite loss. The output has the same `final.json` format, plus a `polish` block.
  Observed in notebook 14b: every method recovered ν to ~0.5% (Adam alone: 42–79%), in ~6 min per run on a T4. After
  polishing, the sampler gave no advantage (uniform slightly better than DREIS).
- **Observed in notebook 13:** at the same cell count (both runs fill the `L_max` cap from the paper grid), direction-adaptive
  splitting is ~10% more accurate on Burgers, confirmed on fresh seeds (15/15 overall). With merging (D3m) it was 9.5%
  more accurate with 10% fewer cells: the cells saved per split were spent on twice as many splits.
- **Refinement rules from the professor's questions of 2 Nov (0.13.0, notebook 17).** All three are off by default; with
  the defaults the code is bit-identical to 0.12.0 (checked on 7 configurations, including merging, direction-adaptive
  and inverse runs).
  * `split_gate="hetero"`: a hot leaf is split only if its probe scores vary inside it. Using the same strip
    accumulators as direction-adaptive splitting, plus sums of squares, the highest and lowest of the 4 strip means
    along some axis must differ by a factor of at least `gate_spread` (1.2) and by more than `gate_z` (3) standard
    errors. Strips, not halves, so that a feature in the middle of a leaf is not missed. A first, halves-based version
    would have blocked 52% of the hot Schrödinger cells on trained models; the strip version blocks 0% on Burgers and 27%
    on Schrödinger.
  * `merge_similar=True` (with `merge=True`): a complete sibling family is merged back if its energies stay within
    `sim_ratio` (10%) of each other for `P_merge` grid events. New children start with a grace period of `P_merge`
    events, so they are measured before they can be merged.
  * `energy_mode="progress"`: the tempered term mixes the normalised energy level with its normalised recent decrease
    (slow EMA, `lp_beta` 0.99, minus the current energy), weight `lp_mix` (0.5). Split decisions still use the level.
- **Merge cooldown and gradient-norm energy (0.14.0, notebooks 17b/17c).** Both are off by default; with the defaults
  the code is bit-identical to 0.13.0 (10 configurations, including G3q and L3q).
  * `merge_cooldown`: a family merged for similarity may not split again for this many grid events (G4q uses 20).
    This stops the split/merge cycles seen on KdV in notebook 17.
  * `energy_mode="gradnorm"`: every `gn_every`-th refresh (5), `trainer.fd_grad_norm` estimates ||d rho^2/d theta|| at
    the probes by central differences along `gn_dirs` (2) random weight directions, step `gn_eps` (1e-3). The weights
    are copied back exactly afterwards, and the directions have their own seed stream (saved in checkpoints). Against
    exact per-point gradients the estimate is unbiased (correlation 0.999 with 200 directions; 0.85 with 2). Each cell
    keeps a gradient energy (mean of log(1 + G/mean G), with the same EMA and neighbour fallback as E). It drives
    sampling only; splits still use E.

