"""Experiment registry E0-E12 (complete_solution.docx Sec. 11). Single source of truth for what each ID means."""
from __future__ import annotations

import math

from .config import RunConfig, make_config

PAPER = dict(sampler="regional", weighting="literal", adjacency="unweighted", dynamic=False)
OURS = dict(sampler="regional", weighting="area", adjacency="contact", dynamic=True, split_mass="area")

EXPERIMENTS: dict[str, dict] = {
    "E0": dict(sampler="uniform"),
    "E1": dict(PAPER),
    "E2": dict(OURS, theta_split=math.inf),
    "E3": dict(OURS),
    "E4": dict(PAPER, _grid_factor=2),
    "E5": dict(sampler="regional", weighting="literal", adjacency="unweighted", dynamic=True, split_mass="area"),
    "E6": dict(PAPER, alpha=2.0),                  # alpha re-calibrated after E5 (top-10% share matching)
    "E7": dict(OURS, split_mass="count"),
    "E8": dict(OURS, adjacency="unweighted"),
    "E9a": dict(PAPER, s_kappa=-1),
    "E9b": dict(OURS, s_kappa=-1),
    "E10_theta1.5": dict(OURS, theta_split=1.5),
    "E10_theta3": dict(OURS, theta_split=3.0),
    "E10_KG100": dict(OURS, K_G=100),
    "E10_KG2000": dict(OURS, K_G=2000),
    "E10_D1": dict(OURS, D_max=1),
    "E10_Lmax1.5": dict(OURS, L_max_factor=1.5),
    "E10_Lmax4": dict(OURS, L_max_factor=4.0),
    "E10_N262k": dict(OURS, n_pool=262_144),
    "E12a": dict(PAPER, K=20),
    "E12b": dict(OURS, K=20),
}

# P3b tuning grid on fixed DREIS (seed 1999, choose by held-out residual)
for _a in (1, 2, 3):
    for _t in (0.5, 1.0):
        EXPERIMENTS[f"T_a{_a}_t{_t}"] = dict(PAPER, alpha=float(_a), tau_max=_t)
EXPERIMENTS["T_uniform"] = dict(sampler="uniform")
TUNE_IDS = [f"T_a{a}_t{t}" for a in (1, 2, 3) for t in (0.5, 1.0)]

# Option-1 test (pre-registered 2026-09-30, before any run):
#   C1 = fixed DREIS on a 2x coarser grid; C3 = ours from the same coarse start, leaf budget capped at the paper
#   grid's cell count (L_max = 4 x coarse = paper R). E6 = fixed DREIS with alpha matched to E5's mass on the
#   difficult region (scripts/calibrate_e6.py -> results/v2_all/e6_calibration.json).
EXPERIMENTS["C1"] = dict(PAPER, _grid_factor=0.5)
EXPERIMENTS["C3"] = dict(OURS, _grid_factor=0.5, L_max_factor=4.0)
E6_ALPHA = {"burgers": 3.9, "vcms_sd": 1.3}

# Notebook 07 (pre-registered 2026-10-01): 4x-coarser start (Burgers 6x6 = 36 cells), ours allowed depth 3,
# leaf budget capped below the paper grid's 625 cells (int(17.3 x 36) = 622).
EXPERIMENTS["C1q"] = dict(PAPER, _grid_factor=0.25)
EXPERIMENTS["C3q"] = dict(OURS, _grid_factor=0.25, D_max=3, L_max_factor=17.3)

# Notebook 08 (pre-registered 2026-10-01): M1 = fixed DREIS probing every region at each refresh (B_R >= R),
# same total probe points B_P -> tests whether C3q's gain is explained by probe coverage.
EXPERIMENTS["M1"] = dict(PAPER, B_R=100_000)
# Per-setting overrides: keep C3q's leaf budget below each paper grid (Schrodinger: 6x5 start, 16.6 x 30 = 498 < 500).
SETTING_OVERRIDES = {("C3q", "schrodinger"): dict(L_max_factor=16.6)}

# Notebook 09 (pre-registered 2026-10-04): improvement candidates, Burgers, seeds 2000-2009.
#   C3c  = C3q + full probe coverage (every leaf selected, >= 1 probe point each; same B_P)
#   C3m  = C3c + merging easy sibling groups (keeps the leaf count, hence probes per leaf, favourable)
#   E1R  = fixed DREIS + probe reuse (25% of the batch = highest-residual probe points)
#   C3cR = C3c + probe reuse
EXPERIMENTS["C3c"] = dict(EXPERIMENTS["C3q"], B_R=100_000, min_probe=1)
EXPERIMENTS["C3m"] = dict(EXPERIMENTS["C3c"], merge=True)
EXPERIMENTS["E1R"] = dict(PAPER, reuse_frac=0.25)
EXPERIMENTS["C3cR"] = dict(EXPERIMENTS["C3c"], reuse_frac=0.25)
EXPERIMENTS["M1R"] = dict(EXPERIMENTS["M1"], reuse_frac=0.25)
# Notebook 10 (pre-registered 2026-10-12): grid-sensitivity study, including too-FINE starts (professor's review).
#   F1  = fixed DREIS on a 4x finer grid (Burgers 100x100) -> does an over-fine fixed grid hurt?
#   F3  = ours from a 2x finer start (paper grid pre-split once = 50x50 leaves at depth 1), split only, D_max 3
#         (= 2 levels below the start, as E3 has from the paper grid)
#   F3m = F3 + merging; because the start is a pre-split paper grid, easy regions can coarsen back to the paper grid.
#   A plain 50x50 start (_grid_factor=2) has no parents, so merging could never fire on it.
EXPERIMENTS["F1"] = dict(PAPER, _grid_factor=4)
EXPERIMENTS["F3"] = dict(OURS, init_split=1, D_max=3)
EXPERIMENTS["F3m"] = dict(EXPERIMENTS["F3"], merge=True)

# Notebook 11 (pre-registered 2026-10-12): ablation of our method where it has an effect = Burgers from the 6x6 start
# (C3q beats fixed 6x6 C1q by 1.69x on 10/10 seeds; at the paper grid ours = DREIS, so nothing to ablate there).
# One change per variant, everything else as C3q (depth 3, leaf cap 622 < paper grid's 625 cells).
_A = EXPERIMENTS["C3q"]
ABLATIONS = {
    # (a) remove a component of the method
    "A_lit":    dict(_A, weighting="literal", adjacency="unweighted"),  # paper formulas transplanted (V1 naive)
    "A_cnt":    dict(_A, split_mass="count"),                           # child mass by point count, not area
    "A_adj":    dict(_A, adjacency="unweighted"),                       # plain neighbour mean, no contact weights
    "A_P1":     dict(_A, P_split=1),                                    # no persistence: split on one hot reading
    "A_warm0":  dict(_A, k_warm=0),                                     # no warm-up before splitting
    "A_D2":     dict(_A, D_max=2),                                      # one refinement level less
    "A_Lfree":  dict(_A, L_max_factor=1000.0),                          # no leaf cap (may exceed the paper grid)
    # (b) sensitivity of the split-rule settings
    "A_th1.5":  dict(_A, theta_split=1.5),
    "A_th3":    dict(_A, theta_split=3.0),
    "A_KG100":  dict(_A, K_G=100),
    "A_KG2000": dict(_A, K_G=2000),
    "A_skm":    dict(_A, s_kappa=-1),                                   # neighbour softmax favours hotter cells
    # (c) children per split (the "why 4?" question); finest cell width kept ~1/8 of a 6x6 cell where refined
    "A_b2x":    dict(_A, split_kx=2, split_kt=1),                       # binary split along x only (D_max 3 -> x/8)
    "A_b2t":    dict(_A, split_kx=1, split_kt=2),                       # binary split along t only (wrong axis for a static shock)
    "A_b9":     dict(_A, split_kx=3, split_kt=3, D_max=2),              # 3x3 split (D_max 2 -> /9)
}
EXPERIMENTS.update(ABLATIONS)

# Notebook 12 (pre-registered 2026-10-14): direction-adaptive splitting. Each hot cell halves along x, t or both,
# chosen from the variation of its probe residuals along each axis (samplers.split_shape); depth is capped per
# axis (D_max levels in x and in t), so the finest possible cell equals the quadtree's. Everything else unchanged.
EXPERIMENTS["D3q"] = dict(EXPERIMENTS["C3q"], split_dir="adaptive")      # from the 4x coarser start
EXPERIMENTS["D3"] = dict(EXPERIMENTS["E3"], split_dir="adaptive")        # from the paper grid
SETTING_OVERRIDES[("D3q", "schrodinger")] = dict(L_max_factor=16.6)

# Notebook 13 (pre-registered 2026-10-14, after notebook 12): Burgers fresh seeds 2010-2014 for D3q, D3, E3, E1 (confirm
# the ~10% gain of direction-adaptive splitting seen on seeds 2000-2009), and merging + direction-adaptive splitting:
#   D3m = F3m (2x finer pre-split start, merging) with direction-adaptive splitting, seeds 2000-2004.
EXPERIMENTS["D3m"] = dict(EXPERIMENTS["F3m"], split_dir="adaptive")
# Notebook 13b (pre-registered 2026-10-14): KdV from the 4x coarser start (36x30 -> 9x7 = 63 cells), seeds 2000-2004.
# Leaf cap kept below the paper grid's 1,080 cells: int(17.1 x 63) = 1077.
SETTING_OVERRIDES[("C3q", "kdv")] = dict(L_max_factor=17.1)
SETTING_OVERRIDES[("D3q", "kdv")] = dict(L_max_factor=17.1)

# Notebook 14 (pre-registered 2026-10-14): inverse Burgers. The viscosity nu is unknown (initial guess 0.05, true
# 0.01/pi) and learned from 2,000 noisy observations (1% of std(u)) together with the network; IC/BC known.
# Same samplers as the forward study, applied to the residual points only.
INV = dict(inverse=True)
EXPERIMENTS["I0"] = dict(EXPERIMENTS["E0"], **INV)
EXPERIMENTS["I1"] = dict(EXPERIMENTS["E1"], **INV)
EXPERIMENTS["I1q"] = dict(EXPERIMENTS["C1q"], **INV)
EXPERIMENTS["I3q"] = dict(EXPERIMENTS["C3q"], **INV)
EXPERIMENTS["ID3q"] = dict(EXPERIMENTS["D3q"], **INV)
# Notebook 14b (pre-registered 2026-10-15): L-BFGS polishing of each notebook-14 run (I0 -> I0L, ...): fixed collocation
# set of 10,000 points drawn from that run's final sampling distribution, up to 5,000 L-BFGS iterations.
for _e in ("I0", "I1", "I1q", "I3q", "ID3q"):
    EXPERIMENTS[_e + "L"] = dict(EXPERIMENTS[_e], polish_from=_e)

# Notebook 15 (pre-registered 2026-10-17): sensitivity of the settings that were never tuned ([ASSUMPTION] defaults),
# one at a time, halved/doubled (or a nearby value), on our main configuration C3q (Burgers 6x6), seeds 2010-2014.
SENSITIVITY = {
    "H_kap0.5": dict(_A, kappa=0.5),   "H_kap2": dict(_A, kappa=2.0),          # neighbour weighting strength
    "H_bE0.8": dict(_A, beta_E=0.8),   "H_bE0.95": dict(_A, beta_E=0.95),      # energy memory
    "H_bp0.8": dict(_A, beta_p=0.8),   "H_bp0.95": dict(_A, beta_p=0.95),      # probability memory
    "H_eta0.02": dict(_A, eta=0.02),   "H_eta0.1": dict(_A, eta=0.10),         # uniform floor
    "H_B1024": dict(_A, batch_size=1024), "H_B4096": dict(_A, batch_size=4096),  # residual batch size
    "H_w0.3": dict(_A, w_ic=0.3, w_bc=0.3), "H_w3": dict(_A, w_ic=3.0, w_bc=3.0),  # IC/BC loss weights
}
EXPERIMENTS.update(SENSITIVITY)

# Notebook 16 (pre-registered 2026-10-17): hardware check. C1q and C3q (the main robust result, coarse-start rescue)
# rerun on whatever GPU the session has; IDs are tagged by GPU (HW<tag>_C1q ...) so runs on different hardware never
# collide. Configs are identical to the originals (all run on Tesla T4) except exp_id.
HW_BASE = ("C1q", "C3q")


def gpu_tag(name: str) -> str:
    for k in ("P100", "T4", "V100", "A100", "L4", "H100"):
        if k in name:
            return k
    return "".join(ch for ch in name if ch.isalnum())[:12] or "CPU"


def hardware_ids(tag: str) -> list:
    ids = []
    for e in HW_BASE:
        EXPERIMENTS[f"HW{tag}_{e}"] = dict(EXPERIMENTS[e])
        ids.append(f"HW{tag}_{e}")
    return ids


# Notebook 17 (pre-registered 2026-11-02, from the professor's questions of 2 Nov): two refinement rules on C3q.
#   G3q = C3q + split only heterogeneous leaves (split_gate) + merge similar sibling families (Q2: useless splits)
#   L3q = C3q + learning-progress energy: sample by energy level mixed with its recent decrease (Q4)
EXPERIMENTS["G3q"] = dict(EXPERIMENTS["C3q"], split_gate="hetero", merge=True, merge_similar=True)
EXPERIMENTS["L3q"] = dict(EXPERIMENTS["C3q"], energy_mode="progress")
# Notebook 17b (pre-registered 2026-11-03): G4q = G3q + cooldown after a similarity merge (fixes split/merge churn),
#   confirmed on fresh KdV / Burgers seeds 2005-2009. Notebook 17c: N3q = C3q sampled by the loss-gradient norm (Q4).
EXPERIMENTS["G4q"] = dict(EXPERIMENTS["G3q"], merge_cooldown=20)
EXPERIMENTS["N3q"] = dict(EXPERIMENTS["C3q"], energy_mode="gradnorm")
for _e in ("G3q", "L3q", "G4q", "N3q"):
    SETTING_OVERRIDES[(_e, "schrodinger")] = dict(L_max_factor=16.6)
    SETTING_OVERRIDES[(_e, "kdv")] = dict(L_max_factor=17.1)

# Notebook 18 (rules fixed in REPORT before run, 2026-11-18): confirm BETTER settings from nb15 on fresh seeds
# 2015-2019. Part 1 candidates (κ=2 omitted as noise). Part 2 builds C1q+/C3q+/D3q+ from A1-confirmed settings only.
NB18_CANDIDATES = ("H_B4096", "H_bE0.95", "H_bp0.8")
NB18_CANDIDATE_OVR = {
    "H_B4096": dict(batch_size=4096),
    "H_bE0.95": dict(beta_E=0.95),
    "H_bp0.8": dict(beta_p=0.8),
}
# Placeholders so plan()/get_config work before part 1; register_improved() overwrites after A1.
EXPERIMENTS["C1q+"] = dict(EXPERIMENTS["C1q"])
EXPERIMENTS["C3q+"] = dict(EXPERIMENTS["C3q"])
EXPERIMENTS["D3q+"] = dict(EXPERIMENTS["D3q"])
for _e in ("C3q+", "D3q+"):
    SETTING_OVERRIDES[(_e, "schrodinger")] = dict(L_max_factor=16.6)
    SETTING_OVERRIDES[(_e, "kdv")] = dict(L_max_factor=17.1)
    SETTING_OVERRIDES[(_e, "burgers_sharp")] = dict(L_max_factor=17.3)
    SETTING_OVERRIDES[(_e, "poisson_peak")] = dict(L_max_factor=17.3)
SETTING_OVERRIDES[("C3q", "burgers_sharp")] = dict(L_max_factor=17.3)
SETTING_OVERRIDES[("D3q", "burgers_sharp")] = dict(L_max_factor=17.3)
SETTING_OVERRIDES[("C3q", "poisson_peak")] = dict(L_max_factor=17.3)
SETTING_OVERRIDES[("D3q", "poisson_peak")] = dict(L_max_factor=17.3)
for _e in ("C3q", "D3q"):
    for _s in ("poisson_ring", "poisson_ring_thin"):
        SETTING_OVERRIDES[(_e, _s)] = dict(L_max_factor=17.3)


def register_improved(confirmed: list | tuple) -> list:
    """Build C1q+/C3q+/D3q+ from the H_* keys that passed notebook-18 rule A1. Empty → identical to defaults."""
    ovr = {}
    for k in confirmed:
        if k not in NB18_CANDIDATE_OVR:
            raise KeyError(f"unknown confirmation key {k!r}; choose from {NB18_CANDIDATES}")
        ovr.update(NB18_CANDIDATE_OVR[k])
    EXPERIMENTS["C1q+"] = dict(EXPERIMENTS["C1q"], **ovr)
    EXPERIMENTS["C3q+"] = dict(EXPERIMENTS["C3q"], **ovr)
    EXPERIMENTS["D3q+"] = dict(EXPERIMENTS["D3q"], **ovr)
    return ["C1q+", "C3q+", "D3q+"]


# Notebook 19 uses existing E0/E1/C1q/C3q/D3q on settings burgers_sharp and poisson_peak (no new exp IDs).
# Notebook 20 (seed hygiene): extend Schrödinger coarse-start rescue C1q/C3q to seeds 2005-2009 (10 total with 2000-04).

# Notebook 21 (professor's suggestion 3, 2 Dec 2026): many starting grids on Burgers. Each new grid is run with fixed
# DREIS (suffix 1) and ours (suffix 3). Shifted grids move every grid line by half a cell in x and t, so the Burgers
# shock (x = 0) falls inside a cell on 6x6 / 12x12 and onto an edge on 25x25; they have half-width cells at the
# domain edges, so fixed DREIS uses area weights there (identical to DREIS on equal cells, Proposition 2) to isolate
# the shift from the unequal-cell effect. Stretched grids 16x8 / 8x16 have equal cells (plain DREIS).
# Our settings follow the nearest existing start: <= 128 cells as from 6x6 (depth 3, cap 622 cells = C3q);
# 12x12 shifted as from 12x12 (depth 2, cap 576 = C3); 25x25 shifted as from the paper grid (E3).
def _cap(cells, start_cells):
    """L_max_factor that gives exactly `cells` leaves from a start of `start_cells` (floor-safe)."""
    return (cells + 0.5) / start_cells


SHIFT = dict(grid_shift_x=0.5, grid_shift_t=0.5)
NB21_GRIDS = {          # name: (grid overrides, our extra settings, fixed-DREIS extra settings)
    "G6s": (dict(grid_nx=6, grid_nt=6, **SHIFT), dict(D_max=3, L_max_factor=_cap(622, 7 * 7)), dict(weighting="area")),
    "G12s": (dict(grid_nx=12, grid_nt=12, **SHIFT), dict(L_max_factor=_cap(576, 13 * 13)), dict(weighting="area")),
    "G25s": (dict(grid_nx=25, grid_nt=25, **SHIFT), dict(), dict(weighting="area")),
    "G16x8": (dict(grid_nx=16, grid_nt=8), dict(D_max=3, L_max_factor=_cap(622, 128)), dict()),
    "G8x16": (dict(grid_nx=8, grid_nt=16), dict(D_max=3, L_max_factor=_cap(622, 128)), dict()),
}
for _g, (_grid, _ours, _fixed) in NB21_GRIDS.items():
    EXPERIMENTS[f"{_g}_1"] = dict(PAPER, **_grid, **_fixed)
    EXPERIMENTS[f"{_g}_3"] = dict(OURS, **_grid, **_ours)
NB21_IDS = [f"{g}_{k}" for g in NB21_GRIDS for k in (1, 3)]
# The grid family for the notebook-21 rules: the existing standard grids (seeds 2000-2004 already run) + the new ones.
NB21_FAMILY = {"6x6": ("C1q", "C3q"), "12x12": ("C1", "C3"), "25x25": ("E1", "E3"),
               **{g: (f"{g}_1", f"{g}_3") for g in NB21_GRIDS}}

# Notebook 22 (professor's suggestion 4, 2 Dec 2026): baselines beyond DREIS, settings from Wu et al. 2023 (CMAME 403,
# 115671): BQ = quasi-random Hammersley points fixed for the whole run (their best fixed set on Burgers), batch_size
# points used every step; BR = RAD with k = c = 1, resampled every 2,000 steps from the pool. Plain mean loss for both.
EXPERIMENTS["BQ"] = dict(sampler="qmc")
EXPERIMENTS["BR"] = dict(sampler="rad")
NB22_IDS = ["BQ", "BR"]
EXPERIMENTS["BRs"] = dict(sampler="rad", rad_stream=True, rad_every=100)   # nb 22b: protocol-matched RAD
NB22B_IDS = ["BRs"]

# Notebook 24: h-adaptive collocation (Trynda et al. 2025), from the same 4x coarser start as C3q (T_coarse = 6x6 on
# Burgers, 6x5 on Schroedinger; T_dense = depth 3, i.e. 48x48). BH as published (population of 2,048 held for 1,000
# steps, tol 1e-3); BHs keeps the density but draws a fresh batch every step and adapts every 100 steps (the nb 22b
# protocol match; ~1,300 residual evaluations per step, DREIS probes 1,500).
EXPERIMENTS["BH"] = dict(sampler="hadaptive", _grid_factor=0.25, D_max=3)
EXPERIMENTS["BHs"] = dict(EXPERIMENTS["BH"], bh_stream=True, bh_every=100)
NB24_IDS = ["BH", "BHs"]
# Notebook 25 (professor's critique 6 of 18 Nov): uniform E0 and fixed DREIS E1 on the three paper PDEs whose
# reproduction rows were one seed, now seeds 2000-2004. A 2-D ring-front Poisson problem (PoissonRing) was piloted for
# a 2-D rescue test (critique 4) and dropped before the rules: on the pilot seed the 25x25 grid did not beat 6x6.
NB25_REPRO_PDES = ["kdv", "allen_cahn", "vcms_fl"]
NB25_REPRO_IDS = ["E0", "E1"]

# Notebook 26 (professor's review of 6 Dec: "only five seeds"): the weakest headline result, the Sharp Burgers rescue
# (C3q vs C1q 1.865, 4/5, CI 1.03-3.38 on seeds 2000-2004), re-run on 10 fresh seeds never used before (2015-2024).
# Existing configurations only; rules committed (e4b91bc) before the run.
NB26_IDS = ["E1", "C1q", "C3q"]
NB26_SETTING = "burgers_sharp"
NB26_SEEDS = list(range(2015, 2025))

# Notebook 27 (review of 6 Dec: "all benchmarks are 1-D; higher-dimensional scalability is untested"): (x, y, t).
# T0 uniform; T1 fixed DREIS on the fine 12^3 grid (paper formulas); T1c fixed DREIS on the coarse 3^3 grid;
# T3o ours from 3^3 with octree splits (2x2x2, +7 cells); T3k ours from 3^3 with direction-adaptive (k-d) splits.
# Our cap is the fine grid's cell count (1,728 = 64 x 27), as C3q's cap is the paper grid's 625 cells.
ND_SETTINGS = ["burgers2d_R400", "burgers2d_R1000", "heatpeak_s0.05"]
_C3 = dict(grid_nx=3, grid_ny=3, grid_nt=3)
EXPERIMENTS["T0"] = dict(sampler="uniform")
EXPERIMENTS["T1"] = dict(PAPER)
EXPERIMENTS["T1c"] = dict(PAPER, **_C3)
EXPERIMENTS["T3o"] = dict(OURS, **_C3, D_max=3, L_max_factor=64.0)
EXPERIMENTS["T3k"] = dict(OURS, **_C3, D_max=3, L_max_factor=64.0, split_dir="adaptive")
NB27_IDS = ["T0", "T1", "T1c", "T3o", "T3k"]
NB27_PILOT_SEED = 1999                                     # selection pilot only; never part of the comparison
NB27_SEEDS = [2000, 2001, 2002, 2003, 2004]
NB27_CANDIDATES = ["burgers2d_R400", "burgers2d_R1000", "heatpeak_s0.05"]
# Notebook 28 (review of 7 Dec: "add at least one higher-dimensional problem where the grid really does limit accuracy,
# chosen by first showing coarse and fine fixed grids differ clearly"). Burgers shock forming inside (x, y, t).
# V0 uniform; V1 fixed DREIS on the fine 16^3 grid; V1c fixed DREIS on the coarse 4^3 grid; V3o ours from 4^3 with
# octree splits; V3k ours from 4^3 with direction-adaptive splits. Cap = the fine grid's 4,096 cells (64 x 64); depth
# <= 2 per axis, so our finest cells equal the fine grid's (as 6x6 -> 24x24 vs 25x25 in 1-D).
_C4 = dict(grid_nx=4, grid_ny=4, grid_nt=4)
EXPERIMENTS["V0"] = dict(sampler="uniform")
EXPERIMENTS["V1"] = dict(PAPER)
EXPERIMENTS["V1c"] = dict(PAPER, **_C4)
EXPERIMENTS["V3o"] = dict(OURS, **_C4, D_max=2, L_max_factor=64.0)
EXPERIMENTS["V3k"] = dict(OURS, **_C4, D_max=2, L_max_factor=64.0, split_dir="adaptive")
NB28_IDS = ["V0", "V1", "V1c", "V3o", "V3k"]
NB28_CANDIDATES = ["shock3d_x", "shock3d_diag", "shock3d_diag_sharp"]
NB28_PILOT_SEEDS = [1998, 1999]                            # selection pilot only; never part of the comparison
NB28_SEEDS = list(range(2000, 2010))
ND_SETTINGS = ND_SETTINGS + NB28_CANDIDATES

# Notebook 29 (review of 7 Dec: "bring every claim in the abstract and conclusion up to at least 10-15 seeds"): the
# three abstract claims resting on 5 seeds, extended with existing configurations only.
NB29_PLAN = [(["A_lit"], "burgers", list(range(2000, 2010))),                # area weighting (ablation had 2010-2014)
             (["E1"], "schrodinger", list(range(2005, 2010))),               # tuned grid on Schrodinger (had 2000-2004)
             ([f"{g}_{k}" for g in ("G6s", "G12s", "G25s", "G16x8", "G8x16") for k in (1, 3)], "burgers",
              list(range(2005, 2010)))]                                      # shifted / stretched grids (had 2000-2004)

# notebook 23 (professor's suggestions 1-2 of 2 Dec): benefit-ranked splitting, probe-staleness bonus
# Cell cap = C3q's mean final cell count on seeds 2000-2004 (Burgers 329, Sharp 404, Schrodinger 352), so both rules end
# with the same number of cells and only the choice of splits differs (the CPU pilot without it grew past C3q).
NB23_CELLS = {"burgers": 329, "burgers_sharp": 404, "schrodinger": 352}
EXPERIMENTS["C3b"] = dict(EXPERIMENTS["C3q"], split_rank="benefit", L_max_factor=_cap(329, 36))
SETTING_OVERRIDES[("C3b", "burgers_sharp")] = dict(L_max_factor=_cap(404, 36))
SETTING_OVERRIDES[("C3b", "schrodinger")] = dict(L_max_factor=_cap(352, 30))
STALE = dict(stale_age=10, stale_frac=0.25)
for _e in ("E4", "F3", "F1"):
    EXPERIMENTS[_e + "s"] = dict(EXPERIMENTS[_e], **STALE)
NB23_BENEFIT = [("C3b", s) for s in ("burgers", "burgers_sharp", "schrodinger")]
NB23_STALE = [("E4s", "burgers"), ("F3s", "burgers"), ("F1s", "burgers"), ("E4s", "schrodinger"), ("F3s", "schrodinger")]

# C3m is defined but not run: in all 10 C3q Burgers runs no sibling group ever had S < 1 (median group max-S 4-17),
# so merging cannot fire on a static shock. Merging is kept for problems whose difficulty moves during training.

DESCRIPTIONS = {
    "E0": "Uniform sampling", "E1": "Fixed DREIS (paper)", "E2": "DG-DREIS, no split (regression)",
    "E3": "DG-DREIS corrected (ours)", "E4": "Fixed DREIS, 2x finer grid", "E5": "DG-DREIS literal V1 rules",
    "E6": "Fixed DREIS, alpha matched to E5", "E7": "A2 count-based split mass", "E8": "A3 unweighted adjacency",
    "C1": "Fixed DREIS, 2x coarser grid", "C1q": "Fixed DREIS, 4x coarser grid", "M1": "Fixed DREIS, all regions probed each refresh", "C3c": "Ours 6x6 + full probe coverage", "C3m": "Ours 6x6 + coverage + merging", "E1R": "Fixed DREIS + probe reuse", "M1R": "Fixed DREIS, full coverage + probe reuse", "C3cR": "Ours 6x6 + coverage + probe reuse", "C3q": "DG-DREIS from 4x coarser grid (depth 3)", "C3": "DG-DREIS from 2x coarser grid", "E9a": "E1 with s_kappa=-1", "E9b": "E3 with s_kappa=-1", "E12a": "E1 with K=20", "E12b": "E3 with K=20",
    "A_lit": "C3q with paper (literal) formulas", "A_cnt": "C3q, child mass by count", "A_adj": "C3q, unweighted adjacency",
    "A_P1": "C3q, no split persistence", "A_warm0": "C3q, no warm-up", "A_D2": "C3q, depth 2", "A_Lfree": "C3q, no leaf cap",
    "A_th1.5": "C3q, theta_split 1.5", "A_th3": "C3q, theta_split 3", "A_KG100": "C3q, K_G 100", "A_KG2000": "C3q, K_G 2000",
    "A_skm": "C3q, s_kappa -1", "A_b2x": "C3q, 2 children (x)", "A_b2t": "C3q, 2 children (t)", "A_b9": "C3q, 9 children (3x3)",
    "D3q": "DG-DREIS direction-adaptive, 4x coarser start", "D3": "DG-DREIS direction-adaptive, paper grid",
    "D3m": "DG-DREIS direction-adaptive, 2x finer start + merging",
    "G3q": "C3q + heterogeneity gate + similarity merge", "L3q": "C3q + learning-progress energy",
    "G4q": "G3q + cooldown after similarity merges", "N3q": "C3q sampled by loss-gradient norm",
    "H_kap0.5": "C3q, kappa 0.5", "H_kap2": "C3q, kappa 2", "H_bE0.8": "C3q, beta_E 0.8", "H_bE0.95": "C3q, beta_E 0.95",
    "H_bp0.8": "C3q, beta_p 0.8", "H_bp0.95": "C3q, beta_p 0.95", "H_eta0.02": "C3q, eta 0.02", "H_eta0.1": "C3q, eta 0.1",
    "H_B1024": "C3q, batch 1024", "H_B4096": "C3q, batch 4096", "H_w0.3": "C3q, IC/BC weight 0.3", "H_w3": "C3q, IC/BC weight 3",
    "C1q+": "Fixed DREIS 6x6 with nb18-confirmed training settings",
    "C3q+": "Ours from 6x6 with nb18-confirmed training settings",
    "D3q+": "Direction-adaptive from 6x6 with nb18-confirmed training settings",
    "I0": "Inverse: uniform", "I1": "Inverse: fixed DREIS (paper)", "I1q": "Inverse: fixed DREIS, 4x coarser grid",
    "I0L": "Inverse: uniform + L-BFGS", "I1L": "Inverse: fixed DREIS + L-BFGS", "I1qL": "Inverse: fixed 6x6 + L-BFGS",
    "I3qL": "Inverse: ours 6x6 + L-BFGS", "ID3qL": "Inverse: ours direction-adaptive + L-BFGS",
    "I3q": "Inverse: DG-DREIS from 4x coarser grid", "ID3q": "Inverse: DG-DREIS direction-adaptive, 4x coarser",
    "F1": "Fixed DREIS, 4x finer grid", "BQ": "Quasi-random fixed points (Hammersley)", "BR": "RAD (Wu et al. 2023, k=c=1)", "BRs": "RAD density refreshed every 100 steps, fresh batch every step", "BH": "h-adaptive collocation (Trynda et al. 2025), as published", "BHs": "h-adaptive density, fresh batch every step, adapted every 100 steps", "C3b": "DG-DREIS from 6x6, benefit-ranked splits", "E4s": "Fixed DREIS 50x50 + staleness bonus", "F3s": "DG-DREIS from 50x50 + staleness bonus", "F1s": "Fixed DREIS 100x100 + staleness bonus", "F3": "DG-DREIS from 2x finer start", "F3m": "DG-DREIS from 2x finer start + merging",
}


def get_config(exp_id: str, setting: str, seed: int = 2000, **overrides) -> RunConfig:
    ovr = dict(EXPERIMENTS[exp_id])
    factor = ovr.pop("_grid_factor", 1)
    if exp_id == "E6" and setting in E6_ALPHA:
        ovr["alpha"] = E6_ALPHA[setting]
    ovr.update(SETTING_OVERRIDES.get((exp_id, setting), {}))
    cfg = make_config(setting, exp_id=exp_id, seed=seed, **ovr)
    if factor != 1:
        cfg = cfg.replace(grid_nx=max(1, int(cfg.grid_nx * factor)), grid_nt=max(1, int(cfg.grid_nt * factor)))
    return cfg.replace(**overrides)
