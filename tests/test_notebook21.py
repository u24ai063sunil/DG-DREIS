"""Notebook 21: shifted / stretched starting grids, registry, and the GF1–GF5 report."""
import os

import numpy as np
import pytest

from dreis_lab.analysis import grid_family_report
from dreis_lab.experiments import NB21_FAMILY, NB21_IDS, get_config
from dreis_lab.grid import Grid, grid_edges
from dreis_lab.trainer import train

LO, HI = (-1.0, 0.0), (1.0, 1.0)
DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def _pts(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(LO[0], HI[0], n), rng.uniform(LO[1], HI[1], n)]


def test_grid_edges_no_shift_is_linspace():
    np.testing.assert_array_equal(grid_edges(-1, 1, 6), np.linspace(-1, 1, 7))


def test_grid_edges_half_shift():
    e = grid_edges(-1.0, 1.0, 6, 0.5)
    h = 2 / 6
    assert len(e) == 8                                     # 7 cells
    np.testing.assert_allclose(np.diff(e), [h / 2] + [h] * 5 + [h / 2])
    assert not np.any(np.isclose(e, 0.0))                  # the Burgers shock is inside a cell
    with pytest.raises(ValueError):
        grid_edges(0, 1, 4, 1.0)


@pytest.mark.parametrize("nx,nt,shift", [(6, 6, (0.5, 0.5)), (12, 12, (0.5, 0.5)), (5, 3, (0.25, 0.0))])
def test_shifted_grid_partitions_the_domain(nx, nt, shift):
    pts = _pts()
    g = Grid(LO, HI, nx, nt, pts, 4, "contact", shift=shift)
    assert g.L == (nx + (shift[0] > 0)) * (nt + (shift[1] > 0))
    np.testing.assert_allclose(g.area.sum(), 1.0)
    r = g.leaf_of
    inside = (pts[:, 0] >= g.x0[r]) & (pts[:, 0] < g.x1[r]) & (pts[:, 1] >= g.t0[r]) & (pts[:, 1] < g.t1[r])
    assert inside.all()                                    # every point lies in the half-open leaf it is assigned to
    assert (g.A != g.A.T).nnz == 0 if g.adjacency_mode == "unweighted" else (g.A > 0).sum() == (g.A.T > 0).sum()
    g.split(np.arange(g.L))                                # splitting a shifted grid still partitions the domain
    np.testing.assert_allclose(g.area.sum(), 1.0)


def test_unshifted_grid_unchanged():
    pts = _pts()
    a = Grid(LO, HI, 6, 6, pts, 4, "contact")
    b = Grid(LO, HI, 6, 6, pts, 4, "contact", shift=(0.0, 0.0))
    np.testing.assert_array_equal(a.leaf_of, b.leaf_of)
    np.testing.assert_array_equal(a.x0, b.x0)


def test_nb21_registry():
    assert len(NB21_IDS) == 10
    for e in NB21_IDS:
        c = get_config(e, "burgers")
        fixed = e.endswith("_1")
        assert c.dynamic is (not fixed)
        if e.startswith(("G6s", "G12s", "G25s")):
            assert c.grid_shift_x == 0.5 and c.grid_shift_t == 0.5 and c.weighting == "area"
        else:
            assert c.grid_shift_x == 0.0 and c.weighting == ("literal" if fixed else "area")
    assert get_config("G16x8_1", "burgers").grid_nx == 16 and get_config("G8x16_1", "burgers").grid_nt == 16
    assert len(NB21_FAMILY) == 8


def test_shifted_run_smoke(tmp_path):
    tiny = dict(iterations=40, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200,
                eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA,
                k_warm=0, K_G=10, theta_split=1.0, P_split=1)
    res = train(get_config("G6s_3", "burgers", 3, out_dir=str(tmp_path), **tiny))
    assert np.isfinite(res["final"]["l2re"]) and res["grid"]["leaf_count"] > 49
    res = train(get_config("G6s_1", "burgers", 3, out_dir=str(tmp_path), **tiny))
    assert np.isfinite(res["final"]["l2re"]) and res["grid"]["leaf_count"] == 49


def _r(e, sd, err, val):
    return dict(exp_id=e, setting="burgers", seed=sd, robust_last20={"l2re": err, "val_residual": val},
                final={"l2re": err, "val_residual": val}, wall_clock_s=1000.0, grid={"leaf_count": 100})


def test_grid_family_report_verdicts():
    runs = []
    errs_fixed = [8.0, 5.0, 4.0, 7.0, 5.5, 4.2, 4.6, 6.0]     # spread 2.0
    for sd in range(2000, 2005):
        for i, (f, o) in enumerate(NB21_FAMILY.values()):
            runs.append(_r(f, sd, errs_fixed[i], errs_fixed[i]))       # residual ranks grids correctly
            runs.append(_r(o, sd, 4.0 + 0.05 * i, 4.0 + 0.05 * i))     # ours nearly flat
    t = grid_family_report(runs)
    assert "GF1 fixed spread 2.000 -> HOLDS" in t
    line = {k: next(x for x in t.splitlines() if x.startswith(k)) for k in ("GF2 fixed spread /", "GF3 random grid: ours", "GF4 worst grid: ours")}
    assert all(v.endswith("HOLDS") for v in line.values()), line
    assert "first matches one run of ours at k = " in t
    assert "incomplete" not in t
    t2 = grid_family_report(runs[:-1])
    assert "incomplete data" in t2
