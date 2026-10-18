"""T22-T24: kx x kt splits (children-per-split ablation) and the notebook-11 ablation report."""
import math

import numpy as np
import pytest

from dreis_lab.analysis import ablation_report
from dreis_lab.config import RunConfig
from dreis_lab.experiments import ABLATIONS, get_config
from dreis_lab.grid import Grid
from dreis_lab.samplers import RegionalSampler

LO, HI = (-1.0, 0.0), (1.0, 1.0)


@pytest.mark.parametrize("kx,kt", [(2, 1), (1, 2), (3, 3), (2, 2)])
def test_T22_kxkt_split_tiles_parent_and_conserves_points(kx, kt):
    pts = np.random.default_rng(0).uniform(LO, HI, size=(30000, 2))
    g = Grid(LO, HI, 4, 3, pts, 8, "contact")
    pr, n0 = g.rect(5), g.n[5]
    g.split([5], kx, kt)
    kids = np.arange(g.L - kx * kt, g.L)
    assert g.n.sum() == 30000 and g.n[kids].sum() == n0 and (g.depth[kids] == 1).all()
    assert math.isclose(((g.x1 - g.x0) * (g.t1 - g.t0))[kids].sum(), (pr[1] - pr[0]) * (pr[3] - pr[2]))
    assert np.allclose(g.x1[kids] - g.x0[kids], (pr[1] - pr[0]) / kx) and np.allclose(g.t1[kids] - g.t0[kids], (pr[3] - pr[2]) / kt)
    for r in kids:                                                    # every point lies inside its (half-open) leaf
        p = g.pts[g.members(r)]
        assert ((p[:, 0] >= g.x0[r]) & (p[:, 0] < g.x1[r]) & (p[:, 1] >= g.t0[r]) & (p[:, 1] < g.t1[r])).all()
    assert list(g.sibling_groups().values()) == [list(kids)]
    keep, _ = g.merge(list(g.sibling_groups().values()))              # merge inverts any kx x kt split
    assert g.L == 12 and (g.depth == 0).all()


@pytest.mark.parametrize("kx,kt", [(2, 1), (3, 3)])
def test_T23_sampler_split_conserves_family_mass(kx, kt):
    cfg = RunConfig(grid_nx=6, grid_nt=6, weighting="area", adjacency="contact", dynamic=True, theta_split=2.0,
                    P_split=1, k_warm=0, K_G=1, D_max=3, n_child=8, L_max_factor=10, split_kx=kx, split_kt=kt)
    pts = np.random.default_rng(1).uniform(LO, HI, size=(40000, 2))
    s = RegionalSampler(cfg, Grid(LO, HI, 6, 6, pts, 4, "contact"), seed=2)
    s.E[:] = 1.0; s.E[7] = 20.0
    p7 = s.p[7]
    assert s.grid_event(0)["n_split"] == 1 and s.grid.L == 36 - 1 + kx * kt
    kids = np.arange(s.grid.L - kx * kt, s.grid.L)
    assert math.isclose(s.p[kids].sum(), p7) and np.allclose(s.p[kids], p7 / (kx * kt))
    s.update(np.array([], int), np.array([]))                          # one refresh with inherited energies
    assert s.p.sum() == pytest.approx(1.0)


def test_T24_ablation_configs_change_one_thing_and_report_rules():
    base = get_config("C3q", "burgers").to_dict()
    for e in ABLATIONS:
        diff = {k for k, v in get_config(e, "burgers").to_dict().items() if base[k] != v} - {"exp_id"}
        assert diff and (len(diff) <= 2 or (e == "A_b9" and diff == {"split_kx", "split_kt", "D_max"})), (e, diff)
    err = {"C1q": 6.0, "C3q": 3.5, "A_lit": 5.0, "A_b2x": 2.8}
    runs = [dict(exp_id=e, setting="burgers", seed=sd, robust_last20={"l2re": v * 1e-3 * (1 + 0.02 * (sd - 2010))},
                 grid={"leaf_count": 100}, final={"mae": 0.0}) for e, v in err.items() for sd in range(2010, 2015)]
    rep = ablation_report(runs)
    assert "A_lit 0.70 (0/5) -> MATTERS" in rep and "A_b2x 1.25 (5/5) -> BETTER" in rep
    assert "C3q | " in rep and rep.split("C3q | ")[1].split("\n")[0].endswith("100%")    # rescue kept by C3q itself
