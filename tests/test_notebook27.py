"""Notebook 27: d-dimensional grid, (x, y, t) PDEs and the 3-D sampler."""
import numpy as np
import torch

from dreis_lab.experiments import NB27_CANDIDATES as ND_SETTINGS, NB27_IDS, get_config
from dreis_lab.grid import Grid
from dreis_lab.grid_nd import GridND
from dreis_lab.pdes_nd import make_pde_nd


def _pts(d, n=20_000, seed=0):
    return np.random.default_rng(seed).uniform(0, 1, size=(n, d))


def test_2d_gridnd_matches_grid():
    """In 2-D, GridND reproduces grid.Grid: same leaves, areas and adjacency, before and after splits."""
    p = _pts(2)
    for mode in ("unweighted", "contact"):
        a = Grid((0, 0), (1, 1), 4, 4, p, connectivity=4, adjacency=mode)
        b = GridND((0, 0), (1, 1), (4, 4), p, adjacency=mode)
        assert np.array_equal(a.leaf_of, b.leaf_of) and np.allclose(a.area, b.area)
        assert abs(a.A - b.A).max() < 1e-12
        a.split([5, 6], [2, 1], [2, 2])
        b.split([5, 6], [(2, 2), (1, 2)])
        assert np.array_equal(a.leaf_of, b.leaf_of) and np.allclose(a.area, b.area)
        assert abs(a.A - b.A).max() < 1e-12


def test_3d_split_merge_roundtrip_and_adjacency():
    p = _pts(3)
    g = GridND((0, 0, 0), (1, 1, 1), (3, 3, 3), p, adjacency="contact")
    A0 = g.A.copy()
    assert g.L == 27 and np.isclose(g.area.sum(), 1)
    assert (np.asarray((g.A > 0).sum(1)).ravel() == 6).sum() == 1          # only the centre cell has 6 face neighbours
    src = g.split([13, 0], [(2, 2, 2), (2, 1, 1)])                       # octree on the centre, k-d on a corner
    assert g.L == 27 - 2 + 8 + 2 and np.isclose(g.area.sum(), 1)
    assert (src[-10:-8] == 0).all() and (src[-8:] == 13).all()
    assert all(((p[g.members(r)] >= g.a0[r]) & (p[g.members(r)] < g.a1[r])).all() for r in range(g.L))
    # a neighbour of the split centre cell touches 4 of its 8 children, each with a quarter of its face
    w = g.A[np.where((g.a0 == [1 / 3, 1 / 3, 0]).all(1))[0][0]].toarray().ravel()
    assert np.isclose(w, 0.25).sum() == 4
    grp = list(g.sibling_groups().values())
    assert sorted(len(x) for x in grp) == [2, 8]
    g.merge(grp)
    assert g.L == 27 and np.isclose(g.area.sum(), 1)
    order = np.lexsort(g.a0.T[::-1])
    g2 = GridND((0, 0, 0), (1, 1, 1), (3, 3, 3), p, adjacency="contact")
    o2 = np.lexsort(g2.a0.T[::-1])
    assert np.allclose(g.a0[order], g2.a0[o2]) and abs(g.A[order][:, order] - A0[o2][:, o2]).max() < 1e-12


def test_exact_solutions_satisfy_pdes():
    for s in ND_SETTINGS:
        p = make_pde_nd(s)
        X = torch.rand(3000, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
        r2 = p.residual(lambda Z: p.exact(Z), X.clone()).detach()
        assert float(r2.max()) ** 0.5 < 1e-9


def test_registry():
    assert NB27_IDS == ["T0", "T1", "T1c", "T3o", "T3k"]
    for s in ND_SETTINGS:
        f, c, o, k = (get_config(e, s, 2000) for e in ("T1", "T1c", "T3o", "T3k"))
        assert (f.grid_nx, f.grid_ny, f.grid_nt) == (12, 12, 12) and (c.grid_nx, c.grid_ny, c.grid_nt) == (3, 3, 3)
        assert int(o.L_max_factor * 27) == 12 ** 3 and o.split_dir == "fixed" and k.split_dir == "adaptive"
        assert f.weighting == "literal" and o.weighting == "area" and o.adjacency == "contact"


def test_training_smoke(tmp_path):
    from dreis_lab.trainer import train
    tiny = dict(out_dir=str(tmp_path), device="cpu", iterations=40, eval_every=20, batch_size=128, n_ic=32, n_bc=32,
                depth=2, width=16, n_pool=40_000, K_G=10, k_warm=10, theta_split=1.0, P_split=1, dir_min=8)
    for e in NB27_IDS:
        r = train(get_config(e, "burgers2d_R400", 3, **tiny))
        assert np.isfinite(r["robust_last20"]["l2re"])
        if e in ("T3o", "T3k"):
            assert r["grid"]["leaf_count"] > 27


def _r(e, s, sd, err, cells=None, secs=60.0):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, final={"l2re": err}, wall_clock_s=secs,
                grid={"leaf_count": cells})


def test_selection_rule():
    from dreis_lab.analysis import nb27_select
    runs = [_r("T1", "burgers2d_R400", 1999, 0.02), _r("T1c", "burgers2d_R400", 1999, 0.03),     # 1.5x, passes
            _r("T1", "burgers2d_R1000", 1999, 0.05), _r("T1c", "burgers2d_R1000", 1999, 0.10),     # 2.0x, passes, larger
            _r("T1", "heatpeak_s0.05", 1999, 0.20), _r("T1c", "heatpeak_s0.05", 1999, 0.90)]      # does not train
    assert nb27_select(runs)[:2] == ("burgers2d_R1000", "rescue")
    weak = [r for r in runs if r["setting"] != "burgers2d_R1000"]
    weak[1] = _r("T1c", "burgers2d_R400", 1999, 0.022)                                          # 1.1x: trained only
    assert nb27_select(weak)[:2] == ("burgers2d_R400", "no-harm")
    assert nb27_select([_r("T1", "heatpeak_s0.05", 1999, 0.5), _r("T1c", "heatpeak_s0.05", 1999, 0.6)])[:2] == (None, None)


def test_report_verdicts():
    from dreis_lab.analysis import nb27_report
    s, runs = "burgers2d_R1000", []
    for sd in range(2000, 2005):
        j = 1 + 0.01 * (sd - 2000)
        runs += [_r("T0", s, sd, 0.08 * j), _r("T1", s, sd, 0.02 * j, 1728), _r("T1c", s, sd, 0.04 * j, 27),
                 _r("T3o", s, sd, 0.021 * j, 1722), _r("T3k", s, sd, 0.02 * j, 900)]
    t = nb27_report(runs, s, "rescue", ["SELECTED: burgers2d_R400 (mode: rescue)"])
    assert "H1 resolution matters (T1 vs T1c): 2.000 (5/5) -> HOLDS" in t
    assert "H2 rescue, octree (T3o vs T1c): 1.905 (5/5) -> HOLDS" in t
    assert "H3 rescue, direction-adaptive (T3k vs T1c): 2.000 (5/5) -> HOLDS" in t
    assert "H4 2^d cost: T3k/T3o cells 0.523" in t and "-> HOLDS" in t
    assert "H5 T3o vs T1 (fine grid): 0.952 (0/5) -> HOLDS (non-inferior)" in t
    t2 = nb27_report(runs, s, "no-harm", [])
    assert "H2 no-harm check, octree (T3o vs T1c): 1.905 (5/5) -> no harm" in t2
