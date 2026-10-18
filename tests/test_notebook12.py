"""T25-T29: direction-adaptive splitting (per-cell split shapes, the direction rule, resume) and the notebook-12 report."""
import math
import os

import numpy as np
import pytest

from dreis_lab.analysis import direction_report
from dreis_lab.config import RunConfig
from dreis_lab.experiments import get_config
from dreis_lab.grid import Grid
from dreis_lab.samplers import RegionalSampler
from dreis_lab.trainer import train

LO, HI = (-1.0, 0.0), (1.0, 1.0)
DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def test_T25_mixed_shapes_tile_track_levels_and_merge_back():
    pts = np.random.default_rng(0).uniform(LO, HI, size=(40000, 2))
    g = Grid(LO, HI, 4, 3, pts, 4, "contact")
    rects = {r: g.rect(r) for r in (9, 3, 5)}
    src = g.split([9, 3, 5], [2, 1, 2], [2, 2, 1])            # unsorted parents, shapes aligned with them
    assert g.L == 12 - 3 + 4 + 2 + 2 and g.n.sum() == 40000
    for r, (kx, kt) in {3: (1, 2), 5: (2, 1), 9: (2, 2)}.items():
        kids = np.nonzero(src == r)[0]
        kids = kids[kids >= 9]
        x0, x1, t0, t1 = rects[r]
        assert len(kids) == kx * kt
        assert np.allclose(g.x1[kids] - g.x0[kids], (x1 - x0) / kx) and np.allclose(g.t1[kids] - g.t0[kids], (t1 - t0) / kt)
        assert (g.lx[kids] == (kx > 1)).all() and (g.lt[kids] == (kt > 1)).all() and (g.depth[kids] == 1).all()
    for r in range(g.L):                                        # every point inside its half-open leaf
        p = g.pts[g.members(r)]
        assert ((p[:, 0] >= g.x0[r]) & (p[:, 0] < g.x1[r]) & (p[:, 1] >= g.t0[r]) & (p[:, 1] < g.t1[r])).all()
    g.split([g.L - 1], 2, 1)                                    # a second x-split of a 2x2 child: lx 2, lt 1
    assert g.lx[-1] == 2 and g.lt[-1] == 1 and g.depth[-1] == 2
    assert len(g.sibling_groups()) == 3                         # the 2x2 family is incomplete now
    g.merge(list(g.sibling_groups().values()))
    assert len(g.sibling_groups()) == 1
    g.merge(list(g.sibling_groups().values()))
    assert g.L == 12 and (g.depth == 0).all() and (g.lx == 0).all() and (g.lt == 0).all()


def _sampler(**kw):
    cfg = RunConfig(grid_nx=6, grid_nt=6, weighting="area", adjacency="contact", dynamic=True, theta_split=2.0, P_split=1,
                    k_warm=0, K_G=1, D_max=3, n_child=8, L_max_factor=10, split_dir="adaptive").replace(**kw)
    pts = np.random.default_rng(1).uniform(LO, HI, size=(60000, 2))
    return RegionalSampler(cfg, Grid(LO, HI, 6, 6, pts, 4, "contact"), seed=2)


def _feed(s, r, f, rng=np.random.default_rng(3)):
    idx = s.grid.members(r)
    p = s.grid.pts[idx]
    s._accumulate(idx, np.full(len(idx), r), f(p[:, 0], p[:, 1]) + 0.05 * rng.standard_normal(len(idx)))


@pytest.mark.parametrize("make,shape", [
    (lambda xc, tc: lambda x, t: 3 * x, (2, 1)),                                   # residual changes along x only
    (lambda xc, tc: lambda x, t: 3 * t, (1, 2)),                                   # ... along t only
    (lambda xc, tc: lambda x, t: 3 * (x + t), (2, 2)),                             # ... along both (moving front)
    (lambda xc, tc: lambda x, t: np.exp(-((x - xc) / 0.03) ** 2), (2, 1)),         # thin feature centred in x: no
])                                                                                 # half-contrast, but strips see it
def test_T26_direction_rule(make, shape):
    s = _sampler()
    r = 14
    _feed(s, r, make(0.5 * (s.grid.x0[r] + s.grid.x1[r]), 0.5 * (s.grid.t0[r] + s.grid.t1[r])))
    assert s.split_shape(r) == shape


def test_T26b_no_evidence_falls_back_to_quadtree_and_exhausted_axis_is_not_split():
    s = _sampler()
    assert s.split_shape(7) == (2, 2)                           # no probe points yet
    _feed(s, 7, lambda x, t: 3 * x)
    s.grid.lx[7] = 3                                            # x already at full depth, signal only along x
    assert s.split_shape(7) == (1, 1)
    s.E[:] = 1.0; s.E[7] = 20.0
    assert s.grid_event(0)["n_split"] == 0 and s.grid.L == 36


def test_T27_adaptive_grid_event_conserves_mass_counts_shapes_and_resets():
    s = _sampler()
    _feed(s, 7, lambda x, t: 3 * x)
    _feed(s, 20, lambda x, t: 3 * t)
    s.E[:] = 1.0; s.E[7] = 20.0; s.E[20] = 18.0
    p7, p20 = s.p[7], s.p[20]
    ev = s.grid_event(0)
    assert ev["n_split"] == 2 and s.grid.L == 36 - 2 + 4
    assert list(s.n_shape) == [1, 1, 0]
    assert math.isclose(s.p[-4:].sum(), p7 + p20) and np.allclose(sorted(s.p[-4:]), sorted([p7 / 2] * 2 + [p20 / 2] * 2))
    assert s.acc_n.shape == (s.grid.L, 2, 4) and s.acc_n.sum() == 0
    d = s.diagnostics()
    assert (d["split_x"], d["split_t"], d["split_xt"], d["max_lx"], d["max_lt"]) == (1, 1, 0, 1, 1)


def test_T28_registry_and_resume_reproduces_uninterrupted_adaptive_run(tmp_path):
    for a, b in (("D3q", "C3q"), ("D3", "E3")):
        for st in ("burgers", "schrodinger"):
            A, B = get_config(a, st).to_dict(), get_config(b, st).to_dict()
            assert {k for k in A if A[k] != B[k]} == {"exp_id", "split_dir"}
    tiny = dict(iterations=60, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200,
                eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA, k_warm=0, K_G=10,
                theta_split=1.0, P_split=1, merge=True, theta_merge=1.0, P_merge=1)
    a = get_config("D3q", "burgers", 7, out_dir=str(tmp_path / "a"), **tiny)
    ra = train(a)
    assert train(a.replace(out_dir=str(tmp_path / "b"), stop_after=20)) == {"stopped_at": 20}
    rb = train(a.replace(out_dir=str(tmp_path / "b")))
    assert ra["final"] == rb["final"] and ra["grid"] == rb["grid"]
    g = ra["grid"]
    assert g["split_x"] + g["split_t"] + g["split_xt"] == g["split_total"] > 0


def test_T29_direction_report_rules():
    def runs_for(e, s, err, cells, seeds, shapes=(0, 0, 0)):
        return [dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err * (1 + 0.01 * (sd - 2000))}, wall_clock_s=1000.0,
                     grid=dict(leaf_count=cells, split_x=shapes[0], split_t=shapes[1], split_xt=shapes[2]))
                for sd in seeds]
    B, S = range(2000, 2010), range(2000, 2005)
    runs = (runs_for("C1q", "burgers", 6.0, 36, B) + runs_for("C3q", "burgers", 3.5, 336, B)
            + runs_for("D3q", "burgers", 3.6, 156, B, (80, 2, 18)) + runs_for("E1", "burgers", 3.5, 625, B)
            + runs_for("E3", "burgers", 3.6, 1525, B) + runs_for("D3", "burgers", 3.6, 1225, B, (50, 0, 50)))
    rep = direction_report(runs, settings=("burgers",))
    assert "burgers D3q vs C3q: R1 0.97 (0/10) -> accuracy kept; R2 cells added 120 vs 300 (0.40x) -> fewer cells" in rep
    assert "R3 1.67 (10/10) -> coarse-grid rescue kept" in rep
    assert "burgers D3 vs E3: R1 1.00" in rep and "(0.67x) -> NOT <= 0.60x" in rep
    assert "80% / 2% / 18%" in rep and "=> do NOT adopt" in rep
    assert "=> incomplete data" in direction_report(runs, settings=("burgers", "schrodinger"))
