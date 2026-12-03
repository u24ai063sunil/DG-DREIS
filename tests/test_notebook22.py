"""Notebook 22 baselines: fixed Hammersley points (BQ) and RAD (BR)."""
import os

import numpy as np

from dreis_lab.experiments import get_config
from dreis_lab.samplers import RADSampler, hammersley
from dreis_lab.trainer import train

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
TINY = dict(iterations=40, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, eval_every=20,
            ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA)


def test_hammersley_is_stratified_and_in_box():
    h = hammersley(1024, (-1, 0), (1, 1))
    assert h.shape == (1024, 2) and len(np.unique(h, axis=0)) == 1024
    assert (h[:, 0] >= -1).all() and (h[:, 0] < 1).all() and (h[:, 1] >= 0).all() and (h[:, 1] < 1).all()
    assert (np.histogram2d(h[:, 0], h[:, 1], bins=8)[0] == 16).all()


def test_rad_follows_residual_and_schedule():
    cfg = get_config("BR", "burgers", 1, batch_size=500, rad_every=10, rad_chunk=300)
    N = 2000
    s = RADSampler(cfg, N, seed=1)
    r2 = np.where(np.arange(N) < 100, 1e4, 1e-4)             # residual concentrated on the first 100 points
    fn = lambda idx: (r2[idx], None)
    assert s.refresh(0, fn) == 0 and s.refresh(5, fn) == 0     # no resampling before rad_every
    first = s.idx.copy()
    assert s.refresh(10, fn) == N                               # whole pool evaluated
    assert not np.array_equal(first, s.idx) and len(np.unique(s.idx)) == 500
    # p ∝ eps/mean(eps) + 1: the 100 hot points have p ≈ (100/sum)... all of them are drawn (without replacement)
    assert np.isin(np.arange(100), s.idx).mean() > 0.95
    idx, w = s.sample(500, 11)
    assert (w == 1).all() and len(idx) == 500
    st = s.state_dict(); s2 = RADSampler(cfg, N, seed=99); s2.load_state_dict(st)
    assert np.array_equal(s2.idx, s.idx)


def test_baseline_runs_smoke(tmp_path):
    for e, extra in (("BQ", {}), ("BR", dict(rad_every=10))):
        res = train(get_config(e, "burgers", 3, out_dir=str(tmp_path), **TINY, **extra))
        assert np.isfinite(res["final"]["l2re"])
        assert res["probe_evals"] == (0 if e == "BQ" else 3 * 40_000)   # RAD evaluates the pool at steps 10, 20, 30


def _r(e, s, sd, err):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, final={"l2re": err}, wall_clock_s=1.0)


def test_baseline_report_verdicts():
    from dreis_lab.analysis import baseline_report
    runs = []
    for s in ("burgers", "burgers_sharp", "schrodinger"):
        for sd in range(2000, 2005):
            for e, err in (("E0", 10.0), ("BQ", 8.0), ("BR", 4.2), ("E1", 4.0), ("C1q", 6.0), ("C3q", 4.0)):
                runs.append(_r(e, s, sd, err))
    t = baseline_report(runs)
    assert "BL1 burgers C3q vs BQ: 2.000 (5/5) -> HOLDS" in t
    assert "BL2 schrodinger C3q vs BR: 1.050 (5/5) -> non-inferior" in t
    assert "incomplete" not in t
    t2 = baseline_report([r for r in runs if not (r["exp_id"] == "BR" and r["setting"] == "schrodinger")])
    assert "schrodinger: incomplete data" in t2


def test_rad_stream_draws_fresh_batches_from_the_density():
    cfg = get_config("BRs", "burgers", 1, batch_size=1000, rad_every=10, rad_chunk=300)
    assert cfg.rad_stream and cfg.rad_every == 10 and cfg.sampler == "rad"
    assert get_config("BRs", "burgers", 1).rad_every == 100
    N = 2000
    s = RADSampler(cfg, N, seed=1)
    a, _ = s.sample(1000, 0); b, _ = s.sample(1000, 1)
    assert not np.array_equal(a, b) and (a < N).all()            # uniform and fresh before the first density
    assert abs((a < 100).mean() - 0.05) < 0.03
    r2 = np.where(np.arange(N) < 100, 1e4, 1e-4)
    assert s.refresh(10, lambda idx: (r2[idx], None)) == N
    c, w = s.sample(1000, 11); d, _ = s.sample(1000, 12)
    assert (w == 1).all() and not np.array_equal(c, d)
    # p = eps/mean(eps) + 1: hot points have p ≈ 1 + 20, cold ≈ 1, so ~ 100*21 / (100*21 + 1900) ≈ 0.525 are hot
    assert abs((c < 100).mean() - 0.525) < 0.06
    st = s.state_dict(); s2 = RADSampler(cfg, N, seed=99); s2.load_state_dict(st)
    assert np.array_equal(s2.sample(50, 13)[0], s.sample(50, 13)[0])


def test_rad_stream_smoke_and_report(tmp_path):
    from dreis_lab.analysis import rad_stream_report
    res = train(get_config("BRs", "burgers", 3, out_dir=str(tmp_path), **TINY, rad_every=10))
    assert np.isfinite(res["final"]["l2re"]) and res["probe_evals"] == 3 * 40_000
    runs = []
    for s in ("burgers", "burgers_sharp", "schrodinger"):
        for sd in range(2000, 2005):
            for e, err in (("E0", 10.0), ("BR", 50.0), ("BRs", 5.0), ("E1", 4.0), ("C1q", 6.0), ("C3q", 4.0)):
                runs.append(_r(e, s, sd, err))
    t = rad_stream_report(runs)
    assert "RB0 burgers BRs vs E0: 2.000 (5/5) -> HOLDS" in t
    assert "RB1 burgers C3q vs BRs: 1.250 (5/5) -> non-inferior" in t
    assert "RB2 burgers C3q vs BRs: 1.250 (5/5) -> HOLDS" in t
    assert "incomplete" not in t
    assert "schrodinger: incomplete data" in rad_stream_report([r for r in runs if r["exp_id"] != "BRs" or r["setting"] != "schrodinger"])
