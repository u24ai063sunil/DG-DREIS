"""Notebook 23 (professor's suggestions 1-2 of 2 Dec): benefit-ranked splitting and the probe-staleness bonus."""
import os

import numpy as np

from dreis_lab.experiments import get_config
from dreis_lab.grid import Grid
from dreis_lab.samplers import RegionalSampler
from dreis_lab.trainer import train

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
LO, HI = (-1.0, 0.0), (1.0, 1.0)
TINY = dict(iterations=60, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=400,
            eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA, k_warm=0, K_G=10,
            theta_split=1.0, P_split=1, ben_min=2)


def _sampler(exp, n=4, **kw):
    cfg = get_config(exp, "burgers", 1, **kw)
    pts = np.random.default_rng(0).uniform(LO, HI, size=(40_000, 2))
    return RegionalSampler(cfg, Grid(LO, HI, n, n, pts, cfg.connectivity, cfg.adjacency), seed=3)


def test_registry():
    from dreis_lab.experiments import NB23_CELLS
    from dreis_lab.samplers import RegionalSampler as RS
    for s in ("burgers", "burgers_sharp", "schrodinger"):
        A, B = get_config("C3b", s).to_dict(), get_config("C3q", s).to_dict()
        assert {k for k in A if A[k] != B[k]} == {"exp_id", "split_rank", "L_max_factor"}
        import math
        assert math.floor(A["L_max_factor"] * A["grid_nx"] * A["grid_nt"]) == NB23_CELLS[s]   # cap = C3q's mean cells
    for e in ("E4", "F3", "F1"):
        A, B = get_config(e + "s", "burgers").to_dict(), get_config(e, "burgers").to_dict()
        assert {k for k in A if A[k] != B[k]} == {"exp_id", "stale_age"} and A["stale_age"] == 10
    assert get_config("C3q", "burgers").split_rank == "hot" and get_config("E1", "burgers").stale_age == 0


def test_benefit_prefers_the_axis_the_residual_changes_along():
    s = _sampler("C3b", ben_min=4)
    g = s.grid
    idx = np.arange(len(g.pts))
    reg = g.leaf_of[idx]
    xm = 0.5 * (g.x0[reg] + g.x1[reg])
    # leaf 0: residual only in its right x half; leaf 5: only in its upper t half; others flat and small
    rho2 = np.full(len(idx), 0.1)
    rho2[(reg == 0) & (g.pts[idx, 0] >= xm)] = 10.0
    tm = 0.5 * (g.t0[reg] + g.t1[reg])
    rho2[(reg == 5) & (g.pts[idx, 1] >= tm)] = 5.0
    s._accumulate_ben(idx, reg, rho2)
    B = s.split_benefits()
    assert B[0, 0] > 0 and abs(B[0, 1]) < 1e-3 * B[0, 0] and B[0, 0] > B[0, 2] / 3   # per added cell: half beats 2 x 2
    assert B[5, 1] > 0 and abs(B[5, 0]) < 1e-3 * B[5, 1]
    assert np.allclose(B[np.setdiff1d(np.arange(g.L), [0, 5])], 0, atol=1e-9)    # flat leaves: no benefit
    ch, kx, kt = s._benefit_choice(np.ones(g.L, bool), budget=2)
    assert ch == [0, 5] and (kx, kt) == ([2, 1], [1, 2])                           # halvings, best first
    assert s._benefit_choice(np.ones(g.L, bool), budget=1)[0] == [0]               # the budget binds
    s.grid.lx[0] = s.cfg.D_max                                                     # x at full depth: leaf 0 not halved in x
    ch, kx, kt = s._benefit_choice(np.ones(g.L, bool), budget=5)
    assert 0 not in ch or kx[ch.index(0)] == 1
    s.ben_n[5, 2] = 1                                                              # too few probes -> not ranked
    assert np.isnan(s.split_benefits()[5]).all()


def test_staleness_bonus_probes_the_oldest_leaves():
    off = _sampler("E4", n=20, B_R=40)                                             # 400 leaves, 40 probed per refresh
    on = _sampler("E4s", n=20, B_R=40)
    assert off.cfg.stale_age == 0 and on.cfg.stale_age == 10
    fn = lambda idx: (np.ones(len(idx)), None)
    gaps_off, gaps_on = [], []
    for step in range(300):
        for s, gaps in ((off, gaps_off), (on, gaps_on)):
            s.refresh(step, fn)
            gaps.append(s.age.max())
    assert max(gaps_on[100:]) < max(gaps_off[100:])                                # the bonus shortens the longest gap
    assert on.n_stale > 0 and off.n_stale == 0
    S = on.select_regions()
    assert len(S) == 40 and len(np.unique(S)) == 40


def test_bonus_off_leaves_selection_unchanged():
    a, b = _sampler("E1", n=10), _sampler("E1", n=10, stale_age=0)
    for _ in range(5):
        np.testing.assert_array_equal(a.select_regions(), b.select_regions())


def test_benefit_and_stale_runs_resume_bit_identically(tmp_path):
    for e in ("C3b", "E4s"):
        kw = dict(TINY, **({"grid_nx": 24, "grid_nt": 24, "B_R": 20} if e == "E4s" else {}))
        cfg = get_config(e, "burgers", 7, out_dir=str(tmp_path / e / "a"), **kw)
        ra = train(cfg)
        assert train(cfg.replace(out_dir=str(tmp_path / e / "b"), stop_after=20)) == {"stopped_at": 20}
        rb = train(cfg.replace(out_dir=str(tmp_path / e / "b")))
        assert ra["final"] == rb["final"] and ra["grid"] == rb["grid"]
        g = ra["grid"]
        if e == "C3b":
            assert g["split_total"] > 0 and g["split_x"] + g["split_t"] + g["split_xt"] == g["split_total"]
        else:
            assert g["stale_probed"] > 0


def _r(e, s, sd, err, cells=100, **g):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, final={"l2re": err}, wall_clock_s=1.0,
                grid=dict(leaf_count=cells, **g))


def test_nb23_report_verdicts():
    from dreis_lab.analysis import nb23_report
    runs = []
    for sd in range(2000, 2005):
        for s in ("burgers", "burgers_sharp", "schrodinger"):
            runs += [_r("C3q", s, sd, 4.0, 340), _r("D3q", s, sd, 3.8, 180), _r("E1", s, sd, 3.9, 625),
                     _r("C3b", s, sd, 3.0 if s == "burgers" else 4.5, 330, split_x=60, split_t=30, split_xt=5)]
        for e, s in (("E4", "burgers"), ("F1", "burgers"), ("F3", "burgers"), ("E4", "schrodinger"), ("F3", "schrodinger")):
            runs += [_r(e, s, sd, 4.4), _r(e + "s", s, sd, 4.0, age_median=8.0, age_max=40.0, age_gt10=0.3)]
    t = nb23_report(runs)
    assert "BB1 burgers C3b vs C3q: 1.333 (5/5) -> HOLDS" in t
    assert "BB2 burgers_sharp C3b vs C3q: 0.889 (0/5) -> HARM" in t
    assert "ST1 E4 burgers E4s vs E4: 1.100 (5/5) -> NOT met" in t                # 1.10 is not > 1.10
    assert "ST2 F3 schrodinger F3s vs F3: 1.100 (5/5) -> no harm" in t
    assert "60 / 30 / 5" in t and "8.0 / 40, 0.30" in t and "incomplete" not in t
    t2 = nb23_report([r for r in runs if not (r["exp_id"] == "F1s" and r["seed"] == 2004)])
    assert "ST F1 burgers: incomplete data" in t2
