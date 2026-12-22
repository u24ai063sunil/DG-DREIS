"""Run configuration. Every value is tagged [PAPER], [ASSUMPTION] or [OURS] as in the design notes (v2.0)."""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field


@dataclass
class RunConfig:
    # --- identity ---
    exp_id: str = "E1"
    setting: str = "burgers"
    seed: int = 2000

    # --- PDE / training protocol ---
    iterations: int = 60_000               # [PAPER] range 40k-100k; per-setting defaults below
    batch_size: int = 2048                 # [ASSUMPTION]
    n_ic: int = 512                        # [ASSUMPTION]
    n_bc: int = 512                        # [ASSUMPTION]
    w_ic: float = 1.0                      # [ASSUMPTION]
    w_bc: float = 1.0                      # [ASSUMPTION]
    depth: int = 4                         # [PAPER] range 3-5 layers
    width: int = 128                       # [PAPER] range 64-256
    lr: float = 1e-3                       # [PAPER] range 7e-4..2e-3
    lr_schedule: str = "exp"               # "exp": smooth decay to lr*lr_final_ratio at the end (P3b fix); "step": P3 v1
    lr_final_ratio: float = 0.01           # [ASSUMPTION]
    lr_decay: float = 0.9                  # "step" schedule only (used in P3 v1 runs)
    lr_decay_every: int = 5000
    ac_form: str = "paper"                 # allen_cahn only: "paper" or "raissi"

    # --- candidate pool ---
    n_pool: int = 131_072                  # [OURS] pool-sizing rule

    # --- sampler selection ---
    sampler: str = "regional"              # "uniform" | "regional" | nb 22 baselines: "qmc" (fixed Hammersley) | "rad" | nb 24: "hadaptive"
    rad_k: float = 1.0                     # [WU2023] RAD density eps^k / mean(eps^k) + c, eps = |residual|
    rad_c: float = 1.0                     # [WU2023]
    rad_every: int = 2000                  # [WU2023] steps between resamplings (their Burgers setting)
    rad_chunk: int = 32768                 # residual evaluation chunk on the pool
    rad_stream: bool = False               # nb 22b: draw a fresh batch from the RAD density every step (the set is not held)
    # nb 24 baseline "hadaptive": Trynda et al. 2025, J. Comput. Sci. 91, 102684 (docs/paper/trynda2025.pdf)
    bh_every: int = 1000                   # [TRYNDA] "1000 epochs per iteration" (Sec. 8): steps between adaptations
    bh_tol: float = 1e-3                   # [TRYNDA] threshold1 = 1e-3 for 2-D problems (Sec. 4.2, 8.4-8.5)
    bh_indicator: str = "ms"               # [TRYNDA] element residual normalised by element size: "ms" = mean r^2
                                           #   (squared L2 norm / measure; our reading) | "rms" = sqrt(mean r^2)
    bh_split: str = "quad"                 # [TRYNDA] "middle point adaptation": 2 x 2 at the midpoint | "longest"
    bh_stream: bool = False                # [TRYNDA] False: one population of batch_size points held between
                                           #   adaptations (Listing 1) | True (nb 24 BHs): fresh batch every step
    bh_max_cells: int = 0                  # 0: no cap; the finest mesh (T_dense) is set by D_max

    # --- DREIS (paper) ---
    grid_nx: int = 25                      # [PAPER] per setting
    grid_nt: int = 25
    grid_ny: int = 0                       # [OURS] nb 27: cells along y for (x, y, t) settings; 0 = 2-D (x, t)
    grid_shift_x: float = 0.0              # [OURS] nb 21: move the grid lines by this fraction of a cell (0.5: half cell)
    grid_shift_t: float = 0.0
    connectivity: int = 4                  # [PAPER] per setting
    gamma: float = 0.3                     # [PAPER] per setting
    lambda_c: float = 0.0                  # [PAPER] per setting
    B_R: int = 200                         # [PAPER]
    B_P: int = 1500                        # [PAPER]
    xi: float = 0.3                        # [PAPER] probe exploration ratio
    K: int = 1                             # [PAPER] energy refresh interval (K_E)
    alpha: float = 1.0                     # [ASSUMPTION] frozen by P3b tuning
    kappa: float = 1.0                     # [ASSUMPTION]
    s_kappa: int = 1                       # [OURS] +1 = formula as printed, -1 = favour hotter neighbours
    beta_E: float = 0.9                    # [ASSUMPTION]
    beta_p: float = 0.9                    # [ASSUMPTION]
    eta: float = 0.05                      # [ASSUMPTION]
    tau_max: float = 1.0                   # [ASSUMPTION] frozen by P3b tuning (alpha=1, tau=1; seed 1999, held-out residual)
    tau_warmup: int = 5000                 # [ASSUMPTION] linear 0 -> tau_max
    eps: float = 1e-8                      # [ASSUMPTION]
    E_min: float = 1e-6                    # [ASSUMPTION]

    # --- measure consistency switches ([OURS]) ---
    weighting: str = "literal"             # "literal" (paper, 1/L) | "area" (ours)
    adjacency: str = "unweighted"          # "unweighted" (paper) | "contact" (ours)
    split_mass: str = "area"               # "area" (p/4) | "count" (p n_c/n_r), ablation A2

    # --- dynamic grid ([OURS]) ---
    dynamic: bool = False
    theta_split: float = 2.0
    P_split: int = 2
    K_G: int = 500
    k_warm: int = 5000
    D_max: int = 2
    n_child: int = 8
    split_kx: int = 2                      # [OURS] children per split along x and t: 2 x 2 = quadtree (default);
    split_kt: int = 2                      #   notebook 11 ablation: 2x1 (x only), 1x2 (t only), 3x3
    split_dir: str = "fixed"               # [OURS] "fixed": every split is split_kx x split_kt; "adaptive" (notebook 12):
                                           #   each hot cell halves along x, t or both, chosen from its probe residuals
    dir_bins: int = 4                      # adaptive: probe scores binned into dir_bins strips along x and along t
    dir_rho: float = 0.25                  # adaptive: halve along a direction if its between-strip variance is
                                           #   >= dir_rho x the stronger direction's (both directions when similar)
    dir_min: int = 64                      # adaptive: fewer probe points than this in the cell since the last
                                           #   grid event -> no evidence, fall back to 2 x 2
    L_max_factor: float = 2.5
    # --- professor's suggestions of 2 Dec 2026 ([OURS], notebook 23) ---
    split_rank: str = "hot"                # "hot": split hot leaves, hottest first (default); "benefit": each grid event
                                           #   adds as many cells as the hot rule would, but chooses the leaves and the
                                           #   split shape (x half, t half or 2 x 2) with the largest estimated benefit
                                           #   per added cell, B = A sqrt(mean f^2) - sum_children A_ch sqrt(mean_ch f^2),
                                           #   f = r^2, from the probes collected since the last grid event
    ben_min: int = 16                      # benefit: fewer probes than this in some quadrant -> leaf not ranked
    stale_age: int = 0                     # probe-staleness bonus: leaves unprobed for >= stale_age steps are probed
                                           #   first (oldest first), up to stale_frac of B_R; 0 = off (DREIS)
    stale_frac: float = 0.25
    # --- refinement rules from the professor's questions of 2 Nov 2026 ([OURS], notebook 17) ---
    split_gate: str = "none"               # "none" | "hetero": split a hot leaf only if its probes vary inside it: on some
                                           #   axis the highest and lowest of dir_bins strip means differ by >= gate_spread
                                           #   and by > gate_z standard errors; a uniformly hard leaf is not split (Q2)
    gate_spread: float = 1.2
    gate_z: float = 3.0
    gate_min: int = 64                     # fewer probes since the last grid event -> no evidence, the split is allowed
    merge_similar: bool = False            # merge a complete sibling family whose energies stay within sim_ratio of each
    sim_ratio: float = 1.1                 #   other for P_merge events (needs merge=True); new children get a grace period
    merge_cooldown: int = 0                # after a similarity merge the parent may not split again for this many grid
                                           #   events (stops split/merge cycles near the gate threshold; notebook 17b)
    energy_mode: str = "level"             # "level" (DREIS) | "progress" | "gradnorm". progress: the tempered term mixes the level with
    lp_beta: float = 0.99                  #   its recent decrease (slow EMA minus current energy), weight lp_mix (Q4)
    lp_mix: float = 0.5
    gn_every: int = 5                      # energy_mode="gradnorm" (notebook 17c): every gn_every-th refresh, estimate the
    gn_dirs: int = 2                       #   loss-gradient norm ||d rho^2 / d theta|| at the probes by central differences
    gn_eps: float = 1e-3                   #   along gn_dirs random weight directions (step gn_eps); cells are sampled by it
    merge: bool = False                    # [OURS] notebook 09: coarsen easy sibling groups back into their parent
    theta_merge: float = 0.5               # merge when all 4 siblings have S_r < theta_merge ...
    P_merge: int = 3                       # ... for P_merge consecutive grid events (hysteresis vs theta_split)
    min_probe: int = 0                     # [OURS] >= this many probe points per selected region (0 = paper)
    reuse_frac: float = 0.0                # [OURS] share of the batch filled with the highest-residual probe points
    init_split: int = 0                    # [OURS] notebook 10: split every initial cell this many times before training
                                           #   (a finer start whose cells are mergeable back to grid_nx x grid_nt)

    # --- inverse problem (notebook 14, [OURS] test design; Raissi et al. 2019 style) ---
    inverse: bool = False                  # learn the PDE coefficient inv_param from noisy observations of u
    inv_param: str = "nu"                  # attribute of the PDE object (Burgers: viscosity nu)
    inv_init: float = 0.05                 # [ASSUMPTION] initial guess (Burgers: ~16x the true 0.01/pi); learned as log
    n_obs: int = 2000                      # [ASSUMPTION] observations drawn from the reference grid (Raissi: 2000)
    obs_noise: float = 0.01                # [ASSUMPTION] Gaussian noise, as a fraction of std(u)
    w_obs: float = 1.0                     # [ASSUMPTION] weight of the data loss (all observations every step)
    inv_lr_mult: float = 1.0               # [ASSUMPTION] learning rate of log(param) = inv_lr_mult x lr (same decay). A CPU check
                                           #   with 10x was no faster: nu follows how sharp the network's shock is, not the lr
    # --- L-BFGS polishing (notebook 14b, [OURS] test design; Raissi et al. 2019 finish with L-BFGS) ---
    polish_from: str = ""                  # exp_id of a finished run (same setting/seed/out_dir) to polish with L-BFGS
    lbfgs_iters: int = 5000                # [ASSUMPTION] total L-BFGS iterations, in chunks of lbfgs_chunk
    lbfgs_chunk: int = 250                 #   (one evaluation and log row per chunk)
    n_colloc: int = 10_000                 # [ASSUMPTION] fixed collocation set drawn once from the source run's final
                                           #   sampling distribution (Raissi: 10,000), importance-weighted as in training

    # --- bookkeeping ---
    eval_every: int = 500
    snapshot_every: int = 10_000
    ckpt_every: int = 5000
    data_dir: str = "data"
    out_dir: str = "results"
    device: str = "auto"
    stop_after: int = 0                    # testing: stop (checkpointed, not final) after this step

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["theta_split"] = "inf" if math.isinf(self.theta_split) else self.theta_split
        return d

    @staticmethod
    def from_dict(d: dict) -> "RunConfig":
        d = dict(d)
        if d.get("theta_split") == "inf":
            d["theta_split"] = math.inf
        names = {f.name for f in dataclasses.fields(RunConfig)}
        return RunConfig(**{k: v for k, v in d.items() if k in names})

    def replace(self, **kw) -> "RunConfig":
        return dataclasses.replace(self, **kw)

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


# Paper Table 1 plus per-setting protocol defaults.
SETTINGS: dict[str, dict] = {
    "allen_cahn":        dict(grid_nx=40, grid_nt=40, connectivity=4, gamma=0.10, lambda_c=0.23, iterations=60_000, ac_form="paper"),
    "allen_cahn_raissi": dict(grid_nx=40, grid_nt=40, connectivity=4, gamma=0.10, lambda_c=0.23, iterations=60_000, ac_form="raissi"),
    "burgers":           dict(grid_nx=25, grid_nt=25, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=40_000),
    # Notebook 19: sharper Burgers (ν/2) and 2-D Poisson peak (paper has no grid for Poisson → 25×25 chosen).
    "burgers_sharp":     dict(grid_nx=25, grid_nt=25, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=40_000),
    "poisson_peak":      dict(grid_nx=25, grid_nt=25, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=20_000, n_ic=0),
    # Notebook-25 pilot only (dropped before the rules): sharp circular front in 2-D space.
    "poisson_ring":      dict(grid_nx=25, grid_nt=25, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=20_000, n_ic=0),
    "poisson_ring_thin": dict(grid_nx=25, grid_nt=25, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=20_000, n_ic=0),
    # Notebook 27 (review of 6 Dec, higher dimension): (x, y, t) on [0, 1]^3, trained by trainer_nd.train_nd.
    # Fine fixed grid 12^3 = 1,728 cells (the "paper-size" grid); coarse start 3^3 (4x coarser per axis, as 25 -> 6).
    "burgers2d_R1000":   dict(grid_nx=12, grid_ny=12, grid_nt=12, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=20_000, n_pool=262_144),
    "burgers2d_R400":    dict(grid_nx=12, grid_ny=12, grid_nt=12, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=20_000, n_pool=262_144),
    "heatpeak_s0.05":    dict(grid_nx=12, grid_ny=12, grid_nt=12, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=20_000, n_pool=262_144),
    # Notebook 28 (review of 7 Dec: a 3-D problem where the grid limits accuracy): a Burgers shock that forms inside
    # [-1, 1]^2 x [0, 1] from a smooth start. Fine fixed grid 16^3 = 4,096 cells; coarse start 4^3 (4x coarser per axis,
    # as 25 -> 6); 40k steps as 1-D Burgers. Pool 2^20: >= 64 points (here 256) in the smallest cell ours can make
    # (4^3 refined 2 levels = 1/16 per axis), the pool-sizing rule of the 7 Dec review.
    "shock3d_x":          dict(grid_nx=16, grid_ny=16, grid_nt=16, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=40_000, n_pool=1_048_576),
    "shock3d_diag":       dict(grid_nx=16, grid_ny=16, grid_nt=16, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=40_000, n_pool=1_048_576),
    "shock3d_diag_sharp": dict(grid_nx=16, grid_ny=16, grid_nt=16, connectivity=4, gamma=0.30, lambda_c=0.0, iterations=40_000, n_pool=1_048_576),
    "kdv":               dict(grid_nx=36, grid_nt=30, connectivity=4, gamma=0.15, lambda_c=0.025, iterations=100_000),
    "schrodinger":       dict(grid_nx=25, grid_nt=20, connectivity=8, gamma=0.40, lambda_c=0.025, iterations=60_000),
    "vcms_fl":           dict(grid_nx=26, grid_nt=24, connectivity=8, gamma=0.05, lambda_c=0.0, iterations=60_000),
    "vcms_sd":           dict(grid_nx=36, grid_nt=28, connectivity=4, gamma=0.12, lambda_c=0.0, iterations=60_000),
}

# Paper Table 2 (Uniform and DREIS rows): (L2RE, MAE, ME)
PAPER_TABLE2 = {
    "Uniform": {"allen_cahn": (1.925e-3, 4.714e-4, 1.880e-2), "burgers": (4.441e-3, 1.422e-3, 4.535e-2),
                "kdv": (8.220e-2, 4.241e-2, 1.733e-1), "schrodinger": (2.394e-2, 9.349e-3, 1.240e-1),
                "vcms_fl": (2.514e-3, 1.170e-3, 5.831e-2), "vcms_sd": (1.180e-3, 3.250e-4, 2.253e-2)},
    "DREIS":   {"allen_cahn": (8.907e-4, 1.997e-4, 1.339e-2), "burgers": (1.237e-3, 5.375e-4, 1.275e-2),
                "kdv": (8.110e-2, 4.238e-2, 1.645e-1), "schrodinger": (5.653e-3, 2.664e-3, 3.494e-2),
                "vcms_fl": (9.294e-4, 3.726e-4, 3.128e-2), "vcms_sd": (2.824e-4, 1.034e-4, 2.783e-3)},
}
PAPER_L2RE = {m: {s: v[0] for s, v in d.items()} for m, d in PAPER_TABLE2.items()}
# Paper Table 3: (r_pS, top-10% share)
PAPER_TABLE3 = {"allen_cahn": (0.822, 0.16), "burgers": (0.997, 0.67), "schrodinger": (0.997, 0.61),
                "kdv": (0.956, 0.24), "vcms_fl": (0.996, 0.54), "vcms_sd": (0.998, 0.82)}
# Paper Tables 4-5: iso-accuracy (T seconds, N iterations) at eps = 1e-2, 1e-3, 1e-4; None = not reached
PAPER_ISO = {
    ("burgers", "K1"):  ((444.2, 658.1, 2461.1), (6650, 9800, 34900)),
    ("burgers", "K20"): ((198.6, 289.9, None), (7100, 10150, None)),
    ("vcms_sd", "K1"):  ((399.7, 466.3, 1769.2), (6650, 7750, 29900)),
    ("vcms_sd", "K20"): ((203.7, 305.0, 1266.6), (5150, 7750, 32600)),
}


def make_config(setting: str, **overrides) -> RunConfig:
    if setting not in SETTINGS:
        raise KeyError(f"unknown setting {setting!r}; choose from {sorted(SETTINGS)}")
    return RunConfig(setting=setting, **SETTINGS[setting]).replace(**overrides)
