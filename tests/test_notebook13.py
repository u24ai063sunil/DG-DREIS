"""T30-T33: notebook 13/13b/14 registry, the inverse problem (learned nu, observations, resume) and the three reports."""
import math
import os

import numpy as np

from dreis_lab.analysis import confirm_report, inverse_report, kdv_report
from dreis_lab.experiments import get_config
from dreis_lab.trainer import train

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
TINY = dict(iterations=60, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200,
            eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA, n_obs=200)


def _diff(a, b, s):
    A, B = get_config(a, s).to_dict(), get_config(b, s).to_dict()
    return {k for k in A if A[k] != B[k]}


def test_T30_registry():
    assert _diff("D3m", "F3m", "burgers") == {"exp_id", "split_dir"}
    for e in ("C3q", "D3q"):
        c = get_config(e, "kdv")
        assert (c.grid_nx, c.grid_nt) == (9, 7) and int(c.L_max_factor * 63) == 1077 < 36 * 30
    for inv, fwd in (("I0", "E0"), ("I1", "E1"), ("I1q", "C1q"), ("I3q", "C3q"), ("ID3q", "D3q")):
        assert _diff(inv, fwd, "burgers") == {"exp_id", "inverse"}
        assert get_config(inv, "burgers").inverse and not get_config(fwd, "burgers").inverse


def test_T31_inverse_learns_nu_logs_it_and_resumes_exactly(tmp_path):
    a = get_config("I3q", "burgers", 7, out_dir=str(tmp_path / "a"), k_warm=0, K_G=10, theta_split=1.0, P_split=1, **TINY)
    ra = train(a)
    inv = ra["inverse"]
    assert inv["param"] == "nu" and math.isclose(inv["true"], 0.01 / math.pi, rel_tol=1e-6) and inv["init"] == 0.05
    assert inv["final"] != 0.05 and math.isclose(inv["err_final"], abs(inv["final"] - inv["true"]) / inv["true"], rel_tol=1e-9)
    assert "param_err" in ra["robust_last20"]
    assert train(a.replace(out_dir=str(tmp_path / "b"), stop_after=20)) == {"stopped_at": 20}
    rb = train(a.replace(out_dir=str(tmp_path / "b")))
    assert ra["final"] == rb["final"] and ra["inverse"] == rb["inverse"] and ra["grid"] == rb["grid"]


def test_T32_forward_runs_untouched_by_inverse_code(tmp_path):
    f = get_config("E1", "burgers", 7, out_dir=str(tmp_path / "f"), **TINY)
    i = get_config("I1", "burgers", 7, out_dir=str(tmp_path / "i"), w_obs=0.0, inv_init=0.01 / math.pi, **TINY)
    rf, ri = train(f), train(i)
    assert "inverse" not in rf and "param_err" not in rf["robust_last20"]
    # with zero data weight and nu started at the truth, the inverse run differs only through Adam's update of nu
    assert abs(ri["final"]["l2re"] - rf["final"]["l2re"]) < 0.05 * rf["final"]["l2re"]


def _runs(e, s, err, seeds, cells=None, nu_err=None):
    out = []
    for sd in seeds:
        rob = {"l2re": err * (1 + 0.01 * (sd % 10))}
        r = dict(exp_id=e, setting=s, seed=sd, robust_last20=rob, wall_clock_s=1.0, grid=dict(leaf_count=cells, split_total=10,
                 merge_total=0))
        if nu_err is not None:
            rob["param_err"] = nu_err * (1 + 0.01 * (sd % 10))
            r["inverse"] = dict(final=0.0032)
        out.append(r)
    return out


def test_T33_reports():
    B, F, A = range(2000, 2010), range(2010, 2015), range(2000, 2015)
    runs = (_runs("C3q", "burgers", 3.7, A, 340) + _runs("D3q", "burgers", 3.3, A, 180) + _runs("E1", "burgers", 3.7, A, 625)
            + _runs("E3", "burgers", 3.9, A, 1561) + _runs("D3", "burgers", 3.75, A, 1550) + _runs("C1q", "burgers", 6.3, A, 36)
            + _runs("F3m", "burgers", 3.5, B[:5], 1975) + _runs("D3m", "burgers", 3.6, B[:5], 1500))
    t = confirm_report(runs)
    assert "C1 D3q vs C3q fresh seeds: 1.121 (5/5) -> CONFIRMED" in t
    assert "C2 D3 vs E3 fresh seeds (equal cell budget): 1.040 (5/5) -> not confirmed" in t
    assert "C3 D3q vs paper DREIS E1, seeds 2000-2014: 1.121 (15/15) -> BETTER" in t
    assert "M1 D3m vs F3m: 0.972 (0/5) -> accuracy kept" in t and "(0.76x) -> fewer cells" in t
    k = (_runs("C1q", "kdv", 4.0, range(2000, 2005), 63) + _runs("C3q", "kdv", 3.0, range(2000, 2005), 700)
         + _runs("D3q", "kdv", 3.1, range(2000, 2005), 400) + _runs("E1", "kdv", 2.3, range(2000, 2003), 1080))
    t = kdv_report(k)
    assert "K1 E1 vs C1q: 1.739 (3/3) -> resolution matters" in t and "K2 C3q vs C1q: 1.333 (5/5) -> rescue" in t
    assert "-> direction-adaptive rescue" in t
    S = range(2000, 2005)
    inv = (_runs("I0", "burgers", 9.0, S, None, 0.10) + _runs("I1", "burgers", 4.0, S, 625, 0.05)
           + _runs("I1q", "burgers", 6.0, S, 36, 0.02) + _runs("I3q", "burgers", 4.0, S, 300, 0.02)
           + _runs("ID3q", "burgers", 3.8, S, 150, 0.02))
    t = inverse_report(inv)
    assert "J1-u I1 vs I0: 2.250 (5/5) -> DREIS helps" in t and "J2-nu I3q vs I1q: 1.000 (0/5) -> not met" in t
    assert "J3-nu I3q vs I1: 2.500 (5/5) -> parity kept" in t
    assert "incomplete data" in inverse_report(inv[:5])
