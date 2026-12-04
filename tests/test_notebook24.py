"""Notebook 24 baseline: h-adaptive collocation (Trynda et al. 2025)."""
import os

import numpy as np

from dreis_lab.experiments import EXPERIMENTS, NB24_IDS, get_config
from dreis_lab.grid import Grid
from dreis_lab.samplers import HAdaptiveSampler
from dreis_lab.trainer import train

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
TINY = dict(iterations=40, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, eval_every=20,
            ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA)


def _setup(e="BH", **kw):
    cfg = get_config(e, "burgers", 1, batch_size=400, rad_chunk=700, **kw)
    pts = np.random.default_rng(0).uniform((-1, 0), (1, 1), size=(40_000, 2))
    g = Grid((-1, 0), (1, 1), 6, 6, pts)
    return cfg, pts, g, HAdaptiveSampler(cfg, g, seed=1)


def test_registry_matches_paper_transcription():
    assert NB24_IDS == ["BH", "BHs"]
    for s, shape in (("burgers", (6, 6)), ("schrodinger", (6, 5))):
        c = get_config("BH", s, 2000)
        assert (c.grid_nx, c.grid_nt) == shape and c.D_max == 3            # same coarse start as C3q
        assert (c.bh_every, c.bh_tol, c.bh_split, c.bh_stream, c.bh_indicator) == (1000, 1e-3, "quad", False, "ms")
    c = get_config("BHs", "burgers", 2000)
    assert c.bh_stream and c.bh_every == 100
    assert EXPERIMENTS["BHs"]["sampler"] == "hadaptive"


def test_refines_hot_band_to_dense_and_restarts_from_coarse():
    cfg, pts, g, s = _setup()
    hot = np.abs(pts[:, 0]) < 0.05
    r2 = np.where(hot, 1.0, 1e-6)
    assert s.refresh(500, lambda i: (r2[i], None)) == 0                    # not an adaptation step
    assert s.refresh(1000, lambda i: (r2[i], None)) == len(pts)            # whole pool evaluated
    assert g.L > 36 and max(g.lx.max(), g.lt.max()) == 3                    # broken down to T_dense in one adaptation
    far = (g.x0 >= 1 / 3 - 1e-12) | (g.x1 <= -1 / 3 + 1e-12)               # coarse cells away from the band
    assert far.sum() == 24 and (g.lx[far] == 0).all()                       # never broken
    # density: element probability proportional to its residual L2 norm sqrt(area * mean r^2)
    ms = np.bincount(g.leaf_of, r2, minlength=g.L) / g.n
    want = np.sqrt(g.area * ms); want /= want.sum()
    assert np.allclose(s.rho, want)
    held = s.idx.copy()
    assert np.array_equal(s.sample(400, 1001)[0], held)                     # population held between adaptations
    # residual now below tolerance everywhere: the next adaptation restarts from T_coarse and breaks nothing
    low = np.full(len(pts), 1e-6)
    s.refresh(2000, lambda i: (low[i], None))
    assert g.L == 36 and s.last["bh_rounds"] == 0
    assert np.allclose(s.rho, 1 / 36)


def test_stream_draws_fresh_batch_and_resume_is_identical():
    cfg, pts, g, s = _setup("BHs")
    r2 = np.where(np.abs(pts[:, 1] - 0.5) < 0.05, 1.0, 1e-6)
    s.refresh(100, lambda i: (r2[i], None))
    a, w = s.sample(400, 101)
    assert (w == 1).all() and not np.array_equal(a, s.sample(400, 102)[0])
    st = s.state_dict()
    g2 = Grid((-1, 0), (1, 1), 6, 6, pts)
    s2 = HAdaptiveSampler(cfg, g2, seed=99)
    s2.load_state_dict(st)
    assert g2.L == g.L and np.array_equal(s2.rho, s.rho)
    assert np.array_equal(s.sample(400, 103)[0], s2.sample(400, 103)[0])


def test_training_smoke(tmp_path):
    for e, every in (("BH", 10), ("BHs", 10)):
        res = train(get_config(e, "burgers", 3, out_dir=str(tmp_path), bh_every=every, **TINY))
        assert np.isfinite(res["final"]["l2re"])
        assert res["probe_evals"] == 3 * 40_000                             # pool evaluated at steps 10, 20, 30
        assert res["grid"]["bh_adapts"] == 3


def _r(e, s, sd, err):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, final={"l2re": err}, wall_clock_s=1.0)


def test_report_verdicts():
    from dreis_lab.analysis import nb24_report
    runs = []
    for s in ("burgers", "burgers_sharp", "schrodinger"):
        for sd in range(2000, 2005):
            bh = {"burgers": 8.0, "burgers_sharp": 12.0, "schrodinger": 5.0}[s]      # Sharp: BH worse than uniform
            for e, err in (("E0", 10.0), ("BH", bh), ("BHs", 6.0), ("E1", 4.0), ("C1q", 6.0), ("C3q", 4.0)):
                runs.append(_r(e, s, sd, err))
    t = nb24_report(runs)
    assert "BH0 burgers BH vs E0: 1.250 (5/5) -> HOLDS" in t
    assert "BH0 burgers_sharp BH vs E0: 0.833 (0/5) -> NOT met" in t
    assert "BH1 burgers C3q vs BHs (most accurate working variant): 1.500 (5/5) -> non-inferior" in t
    assert "BH1 schrodinger C3q vs BH (most accurate working variant): 1.250 (5/5)" in t
    assert "BH2 burgers_sharp C3q vs BHs: 1.500 (5/5) -> HOLDS" in t
