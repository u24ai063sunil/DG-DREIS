"""T15-T18: merging, guaranteed probe coverage and probe reuse (notebook 09 features)."""
import numpy as np
import pytest

from dreis_lab.config import RunConfig
from dreis_lab.grid import Grid
from dreis_lab.samplers import RegionalSampler

LO, HI = (-1.0, 0.0), (1.0, 1.0)


def make(nx=6, nt=6, N=40000, **kw):
    cfg = RunConfig(grid_nx=nx, grid_nt=nt, weighting="area", adjacency="contact", **kw)
    pts = np.random.default_rng(0).uniform(LO, HI, size=(N, 2))
    return cfg, RegionalSampler(cfg, Grid(LO, HI, nx, nt, pts, 4, "contact"), seed=1)


def test_T15_merge_is_exact_inverse_of_split():
    pts = np.random.default_rng(0).uniform(LO, HI, size=(20000, 2))
    g = Grid(LO, HI, 5, 4, pts, 8, "contact")
    before = {k: getattr(g, k).copy() for k in ("x0", "x1", "t0", "t1", "depth", "n")}
    leaf_rect = [g.rect(r) for r in g.leaf_of]
    g.split([3, 7])
    kid = int(np.nonzero(g.depth == 1)[0][0])
    g.split([kid])                                         # depth 2 under one of them
    assert len(g.sibling_groups()) == 2                    # depth-1 group of the untouched parent + depth-2 group
    rounds = 0
    while g.sibling_groups():                              # merge everything back, deepest first
        groups = g.sibling_groups()
        deepest = max(g.depth[v[0]] for v in groups.values())
        g.merge([v for v in groups.values() if g.depth[v[0]] == deepest])
        rounds += 1
    assert rounds == 2
    assert g.L == 20 and (g.depth == 0).all()
    order = np.lexsort((g.t0, g.x0)); ref = np.lexsort((before["t0"], before["x0"]))
    for k in ("x0", "x1", "t0", "t1", "n"):
        np.testing.assert_array_equal(getattr(g, k)[order], before[k][ref])
    assert [g.rect(r) for r in g.leaf_of] == leaf_rect     # every point back in its original cell


def test_T16_merge_rule_conserves_mass_and_needs_persistence():
    cfg, s = make(dynamic=True, merge=True, theta_split=2.0, P_split=1, theta_merge=0.5, P_merge=2,
                  k_warm=0, K_G=1, D_max=2, n_child=8, L_max_factor=10)
    s.E[:] = 1.0; s.E[7] = 20.0
    assert s.grid_event(0)["n_split"] == 1                 # split the hot cell
    kids = np.nonzero(s.grid.depth == 1)[0]
    p_family = s.p[kids].sum()
    s.E[:] = 1.0; s.E[kids] = 0.01                         # children become easy
    assert s.grid_event(1)["n_merge"] == 0                 # persistence 1 < P_merge
    out = s.grid_event(2)
    assert out["n_merge"] == 1 and s.grid.L == 36 and (s.grid.depth == 0).all()
    assert s.p.sum() == pytest.approx(1.0) and s.p[-1] == pytest.approx(p_family / s.p.sum() * 1.0, rel=1e-9)
    assert s.E[-1] == pytest.approx(0.01)


def test_T17_min_probe_gives_every_selected_region_a_probe():
    cfg, s = make(B_R=10**6, B_P=200, min_probe=1)
    s.p = np.random.default_rng(3).dirichlet(np.ones(s.grid.L) * 0.05)    # very uneven probabilities
    S = s.select_regions()
    m = s.allocate(S)
    assert len(S) == s.grid.L and (m >= 1).all() and m.sum() == 200
    cfg0, s0 = make(B_R=10**6, B_P=200, min_probe=0)
    s0.p = s.p.copy()
    assert (s0.allocate(s0.select_regions()) == 0).any()    # paper allocation can skip regions


def test_T18_probe_reuse_fills_batch_with_top_residual_points():
    cfg, s = make(reuse_frac=0.25, batch_size=64, B_P=400, tau_max=1.0, tau_warmup=0)
    resid = np.random.default_rng(4).random(s.N)
    seen = []
    s.refresh(0, lambda idx: (seen.append(idx.copy()) or resid[idx], None))
    probed = np.unique(seen[0])
    top16 = set(probed[np.argsort(-resid[probed])][:16].tolist())
    assert set(s.reuse_idx.tolist()) == top16                      # exactly the 16 highest-residual probe points
    idx, w = s.sample(64, 10)
    assert len(idx) == 64 and (idx[-16:] == s.reuse_idx).all() and (w[-16:] == 1).all()
    assert w[:48].mean() == pytest.approx(1.0)
