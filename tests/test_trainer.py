"""T13 checkpoint/resume and end-to-end smoke runs of every setting on CPU."""
import json
import os

import numpy as np
import pytest

from dreis_lab.experiments import get_config
from dreis_lab.trainer import train

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
TINY = dict(iterations=40, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200,
            eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA)


def test_T13_resume_reproduces_uninterrupted_run(tmp_path):
    a = get_config("E3", "burgers", 7, out_dir=str(tmp_path / "a"), **TINY)
    b = a.replace(out_dir=str(tmp_path / "b"))
    ra = train(a)
    assert train(b.replace(stop_after=20)) == {"stopped_at": 20}
    rb = train(b)
    la = np.load(os.path.join(tmp_path, "a", "E3", "burgers", "seed7", "steps.npz"))["loss"]
    lb = np.load(os.path.join(tmp_path, "b", "E3", "burgers", "seed7", "steps.npz"))["loss"]
    np.testing.assert_array_equal(la, lb)
    assert ra["final"] == rb["final"]


@pytest.mark.parametrize("setting", ["burgers", "allen_cahn", "kdv", "schrodinger", "vcms_fl", "vcms_sd"])
@pytest.mark.parametrize("exp", ["E0", "E1", "E3"])
def test_smoke_every_setting(tmp_path, setting, exp):
    extra = dict(k_warm=0, K_G=10, theta_split=1.0, P_split=1) if exp == "E3" else {}
    cfg = get_config(exp, setting, 3, out_dir=str(tmp_path), **TINY, **extra)
    res = train(cfg)
    assert np.isfinite(res["final"]["l2re"])
    run = os.path.join(tmp_path, exp, setting, "seed3")
    assert {"config.json", "log.csv", "final.json", "steps.npz"} <= set(os.listdir(run))
    if exp == "E3":
        assert res["grid"]["leaf_count"] > cfg.grid_nx * cfg.grid_nt      # the split rule must actually fire
    json.dumps(res, default=float)
