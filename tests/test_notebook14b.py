"""T34-T36: notebook 14b L-BFGS polishing (registry, collocation draw, deterministic polishing) and its report."""
import csv
import os

import numpy as np

from dreis_lab.analysis import polish_report
from dreis_lab.config import RunConfig
from dreis_lab.experiments import get_config
from dreis_lab.polish import collocation
from dreis_lab.trainer import train

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
TINY = dict(iterations=60, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200,
            eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA, n_obs=200,
            k_warm=0, K_G=10, theta_split=1.0, P_split=1, lbfgs_iters=20, lbfgs_chunk=10, n_colloc=500)


def test_T34_registry():
    for e in ("I0", "I1", "I1q", "I3q", "ID3q"):
        A, B = get_config(e + "L", "burgers").to_dict(), get_config(e, "burgers").to_dict()
        assert {k for k in A if A[k] != B[k]} == {"exp_id", "polish_from"} and A["polish_from"] == e


def test_T35_collocation_follows_final_distribution(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    x0, x1 = np.array([-1.0, 0.0]), np.array([0.0, 1.0])
    np.savez(d / "grid_step60.npz", x0=x0, x1=x1, t0=np.zeros(2), t1=np.ones(2), p=np.array([0.8, 0.2]))
    cfg = RunConfig(iterations=60, sampler="regional", tau_max=1.0)
    pts, w = collocation(cfg, str(d), 20000, 3, np.array([-1.0, 0.0]), np.array([1.0, 1.0]))
    left = pts[:, 0] < 0
    assert abs(left.mean() - 0.8) < 0.02 and np.isclose(w.mean(), 1.0)
    assert np.allclose(w[left], w[left][0]) and np.isclose(w[~left][0] / w[left][0], 4.0)   # weight = 1 / density
    pu, wu = collocation(cfg.replace(sampler="uniform"), str(d), 100, 3, np.array([-1.0, 0.0]), np.array([1.0, 1.0]))
    assert (wu == 1).all() and pu[:, 0].min() >= -1 and pu[:, 1].max() <= 1


def test_T36_polish_is_deterministic_and_starts_from_the_source(tmp_path):
    for src in ("I3q", "I0"):
        out = str(tmp_path / src)
        rs = train(get_config(src, "burgers", 5, out_dir=out, **TINY))
        a = train(get_config(src + "L", "burgers", 5, out_dir=out, **TINY))
        assert a["polish"]["source"] == src and a["inverse"]["init"] == rs["inverse"]["final"]
        assert abs(a["polish"]["start_l2re"] - rs["final"]["l2re"]) < 1e-6
        loss = [float(r["loss"]) for r in csv.DictReader(open(os.path.join(out, src + "L", "burgers", "seed5", "log.csv")))]
        assert all(b <= a_ + 1e-12 for a_, b in zip(loss, loss[1:])) and loss[-1] < loss[0]
        os.remove(os.path.join(out, src + "L", "burgers", "seed5", "final.json"))
        b = train(get_config(src + "L", "burgers", 5, out_dir=out, **TINY))
        assert a["final"] == b["final"] and a["inverse"] == b["inverse"]


def _runs(e, err, nu_err, iters=None):
    out = []
    for sd in range(2000, 2005):
        f = 1 + 0.01 * (sd % 10)
        r = dict(exp_id=e, setting="burgers", seed=sd, robust_last20={"l2re": err * f, "param_err": nu_err * f},
                 inverse=dict(final=0.0032), grid={})
        if iters:
            r["polish"] = dict(lbfgs_iters=iters, stop="budget used")
        out.append(r)
    return out


def test_T37_polish_report():
    runs = []
    for e, (eu, en) in dict(I0=(3.3, 0.8), I1=(2.0, 0.44), I1q=(2.7, 0.62), I3q=(1.95, 0.43), ID3q=(1.9, 0.42)).items():
        runs += _runs(e, eu, en) + _runs(e + "L", eu / 3, en / 12, 5000)
    t = polish_report(runs)
    assert "-> holds for every method" in t and "P2 nu identified (<= 5%): paper I1L 3.74%, ours I3qL 3.65% -> IDENTIFIED" in t
    assert "J3L-u I3qL vs I1L: 1.026 (5/5) -> parity kept" in t and "J1L-u I1L vs I0L: 1.650 (5/5) -> DREIS helps" in t
    assert "incomplete data" in polish_report(runs[:-5])
