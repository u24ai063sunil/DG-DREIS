"""T41-T46: notebook 17 refinement rules (heterogeneity gate, similarity merge, learning-progress energy)."""
import math
import os

import numpy as np

from dreis_lab.analysis import refine_rules_report
from dreis_lab.config import RunConfig
from dreis_lab.experiments import get_config
from dreis_lab.grid import Grid
from dreis_lab.samplers import RegionalSampler
from dreis_lab.trainer import train

LO, HI = (-1.0, 0.0), (1.0, 1.0)
DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def _sampler(**kw):
    cfg = RunConfig(grid_nx=6, grid_nt=6, weighting="area", adjacency="contact", dynamic=True, theta_split=2.0, P_split=1,
                    k_warm=0, K_G=1, D_max=3, n_child=8, L_max_factor=10, split_gate="hetero").replace(**kw)
    pts = np.random.default_rng(1).uniform(LO, HI, size=(60000, 2))
    return RegionalSampler(cfg, Grid(LO, HI, 6, 6, pts, 4, "contact"), seed=2)


def _feed(s, r, f, rng=np.random.default_rng(3)):
    idx = s.grid.members(r)
    p = s.grid.pts[idx]
    s._accumulate(idx, np.full(len(idx), r), f(p[:, 0], p[:, 1]) + 0.05 * rng.standard_normal(len(idx)))


def test_T41_registry():
    for e, extra in (("G3q", {"split_gate", "merge", "merge_similar"}), ("L3q", {"energy_mode"})):
        for st in ("burgers", "schrodinger", "kdv"):
            A, B = get_config(e, st).to_dict(), get_config("C3q", st).to_dict()
            assert {k for k in A if A[k] != B[k]} == {"exp_id"} | extra


def test_T42_gate_separates_uniform_from_structured_leaves():
    s = _sampler()
    assert s.heterogeneous(7)                                   # no probes yet: no evidence, split allowed
    _feed(s, 7, lambda x, t: 2.0 + 0 * x)                       # uniformly hard: halves equal
    assert not s.heterogeneous(7)
    xc = 0.5 * (s.grid.x0[14] + s.grid.x1[14])
    _feed(s, 14, lambda x, t: 1.0 + 2.0 * (x > xc))             # a jump inside the leaf
    assert s.heterogeneous(14)


def test_T43_gate_blocks_the_split_of_a_uniformly_hard_leaf():
    s = _sampler()
    xc = 0.5 * (s.grid.x0[14] + s.grid.x1[14])
    _feed(s, 7, lambda x, t: 2.0 + 0 * x)
    _feed(s, 14, lambda x, t: 1.0 + 2.0 * (x > xc))
    s.E[:] = 1.0; s.E[7] = 20.0; s.E[14] = 18.0
    ev = s.grid_event(0)
    assert ev["n_split"] == 1 and s.n_blocked == 1 and s.grid.L == 36 - 1 + 4
    assert s.diagnostics()["gate_blocked"] == 1


def test_T44_similarity_merge_waits_for_grace_and_persistence_and_conserves_mass():
    s = _sampler(split_gate="none", merge=True, merge_similar=True, P_merge=2, theta_merge=0.0)
    s.E[:] = 1.0; s.E[7] = 20.0
    assert s.grid_event(0)["n_split"] == 1 and s.grid.L == 39
    s.E[:] = 1.0                                                # the parent is no longer hot; children identical
    p_before = s.p.copy()
    merged_at = None
    for k in range(1, 8):
        if s.grid_event(k)["n_merge"]:
            merged_at = k
            break
    assert merged_at == 2 * s.cfg.P_merge - 1                   # 2*P_merge similar checks, counting the split event 0
    assert s.grid.L == 36 and math.isclose(s.p.sum(), 1.0) and s.n_sim_merges == 1
    assert math.isclose(p_before.sum(), 1.0)
    t = _sampler(split_gate="none", merge=True, merge_similar=True, P_merge=2, theta_merge=0.0)
    t.E[:] = 1.0; t.E[7] = 20.0
    t.grid_event(0)
    t.E[:] = 1.0; t.E[-4:] = [1.0, 2.0, 1.0, 2.0]              # dissimilar children: never merged
    assert all(t.grid_event(k)["n_merge"] == 0 for k in range(1, 8))


def test_T45_progress_energy_prefers_improving_over_stagnant_leaves():
    s = _sampler(split_gate="none", energy_mode="progress", lp_mix=0.5)
    w = s.mass_w()
    s.E[:] = 1.0; s.E[3] = s.E[4] = 3.0
    s.E_slow = s.E.copy(); s.E_slow[3] = 6.0                    # leaf 3 is improving, leaf 4 is stuck at the same level
    sc = s.progress_score(w)
    assert sc[3] > sc[4] > sc[0]
    s.E_slow = s.E.copy()                                       # no progress anywhere: pure energy level
    assert np.allclose(s.progress_score(w), s.E / (w * s.E).sum())


def test_T46_resume_reproduces_uninterrupted_runs(tmp_path):
    tiny = dict(iterations=60, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200,
                eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA, k_warm=0, K_G=10,
                theta_split=1.0, P_split=1, gate_min=8, P_merge=1)
    for e in ("G3q", "L3q"):
        a = get_config(e, "burgers", 5, out_dir=str(tmp_path / e / "a"), **tiny)
        ra = train(a)
        assert train(a.replace(out_dir=str(tmp_path / e / "b"), stop_after=20)) == {"stopped_at": 20}
        rb = train(a.replace(out_dir=str(tmp_path / e / "b")))
        assert ra["final"] == rb["final"] and ra["grid"] == rb["grid"]


def _r(e, s, sd, err, cells=100, extra=None):
    g = dict(leaf_count=cells, split_total=10, merge_total=0, **(extra or {}))
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, wall_clock_s=1.0, grid=g)


def test_T47_report():
    runs = []
    for sd in range(2000, 2005):
        f = 1 + 0.01 * (sd - 2000)
        runs += [_r("C1q", "burgers", sd, 6.0 * f, 36), _r("C3q", "burgers", sd, 3.7 * f, 344), _r("G3q", "burgers", sd, 3.75 * f, 300),
                 _r("L3q", "burgers", sd, 3.6 * f, 340), _r("C1q", "schrodinger", sd, 2.6 * f, 30), _r("C3q", "schrodinger", sd, 2.26 * f, 352),
                 _r("G3q", "schrodinger", sd, 2.27 * f, 300), _r("L3q", "schrodinger", sd, 2.25 * f, 350),
                 _r("C1q", "kdv", sd, 2.43 * f, 63), _r("C3q", "kdv", sd, 2.44 * f, 258), _r("G3q", "kdv", sd, 2.44 * f, 90)]
    t = refine_rules_report(runs)
    assert "H1 KdV: cells 90 vs 258 (0.35x), accuracy 1.000 (" in t and "-> HOLDS" in t
    assert "H2 burgers: G3q vs C3q 0.987" in t and "rescue vs C1q 1.600" in t
    assert "P1 burgers: L3q vs C3q 1.028" in t and "no harm" in t
    assert "incomplete" in refine_rules_report(runs[:-11])
