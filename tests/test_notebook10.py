"""T19-T21: pre-split (finer, mergeable) start and the notebook-10 grid-sensitivity report."""
import math

import numpy as np

from dreis_lab.analysis import grid_sensitivity_report
from dreis_lab.config import RunConfig
from dreis_lab.experiments import get_config
from dreis_lab.grid import Grid
from dreis_lab.samplers import RegionalSampler

LO, HI = (-1.0, 0.0), (1.0, 1.0)


def test_T19_presplit_start_equals_direct_finer_grid():
    pts = np.random.default_rng(0).uniform(LO, HI, size=(60000, 2))
    fine = Grid(LO, HI, 10, 8, pts, 4, "contact")
    pre = Grid(LO, HI, 5, 4, pts, 4, "contact")
    pre.split(np.arange(pre.L))
    assert pre.L == fine.L == 80 and (pre.depth == 1).all()
    key = lambda g: sorted(zip(np.round(g.x0, 12), np.round(g.t0, 12), g.n))
    assert key(pre) == key(fine)                                      # same cells, same points per cell
    assert np.allclose(np.sort(pre.area), np.sort(fine.area))
    assert len(pre.sibling_groups()) == 20 and not fine.sibling_groups()   # only the pre-split start can merge


def test_T20_merging_coarsens_presplit_start_back_to_base_grid():
    cfg = RunConfig(grid_nx=5, grid_nt=4, weighting="area", adjacency="contact", dynamic=True, merge=True,
                    theta_split=2.0, P_split=1, theta_merge=0.5, P_merge=1, k_warm=0, K_G=1, D_max=3, n_child=8)
    pts = np.random.default_rng(1).uniform(LO, HI, size=(60000, 2))
    g = Grid(LO, HI, 5, 4, pts, 4, "contact")
    g.split(np.arange(g.L))
    s = RegionalSampler(cfg, g, seed=2)
    assert s.R0 == 80
    base = (s.grid.x0 < -0.6 + 1e-9) & (s.grid.t0 < 0.25 - 1e-9)       # the 4 leaves of base cell 0
    s.E[:] = 0.01; s.E[~base] = 1.0                                   # only base cell 0 is easy
    out = s.grid_event(0)
    assert out["n_merge"] == 1 and s.grid.L == 77
    assert math.isclose(s.p.sum(), 1.0)
    assert (s.grid.depth == 0).sum() == 1 and s.grid.depth.min() == 0  # merged back to a paper-grid cell, no further


def test_T21_notebook10_configs_and_report_rules():
    f3, f3m, f1 = (get_config(e, "burgers") for e in ("F3", "F3m", "F1"))
    assert (f3.grid_nx, f3.init_split, f3.D_max, f3.merge, f3.weighting) == (25, 1, 3, False, "area")
    assert f3m.merge and f3m.replace(merge=False) == f3.replace(exp_id="F3m")
    assert (f1.grid_nx, f1.grid_nt, f1.dynamic) == (100, 100, False)
    # synthetic runs: fixed grids spread 1.5x, ours within 5% of the best from every start -> S1 and S2 true
    err = {"C1q": 6.0, "C1": 5.0, "E1": 4.0, "E4": 4.4, "C3q": 4.1, "C3": 4.2, "E3": 4.0, "F3": 4.15, "F3m": 3.5, "F1": 5.0}
    runs = [dict(exp_id=e, setting="burgers", seed=sd, robust_last20={"l2re": v * 1e-3 * (1 + 0.01 * (sd - 2000))},
                 grid={"leaf_count": 100}, final={"mae": 0.0}) for e, v in err.items() for sd in range(2000, 2010)]
    rep = grid_sensitivity_report(runs, settings=("burgers",))
    assert "ROBUSTNESS CLAIM SUPPORTED" in rep and "merging RESCUES" in rep and "over-fine fixed grid HURTS" in rep
    runs = [r for r in runs if not (r["exp_id"] == "E4")]
    assert "incomplete" in grid_sensitivity_report(runs, settings=("burgers",))
