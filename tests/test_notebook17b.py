"""T48-T52: notebook 17b/17c: merge cooldown, gradient-norm energy, finite-difference gradient norms, resume, reports."""
import os

import numpy as np
import torch

from dreis_lab.analysis import churn_report, gradnorm_report
from dreis_lab.config import RunConfig
from dreis_lab.experiments import get_config
from dreis_lab.grid import Grid
from dreis_lab.model import MLP
from dreis_lab.pdes import make_pde
from dreis_lab.samplers import RegionalSampler
from dreis_lab.trainer import fd_grad_norm, train

LO, HI = (-1.0, 0.0), (1.0, 1.0)
DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def _sampler(**kw):
    cfg = RunConfig(grid_nx=6, grid_nt=6, weighting="area", adjacency="contact", dynamic=True, theta_split=2.0, P_split=1,
                    k_warm=0, K_G=1, D_max=3, n_child=8, L_max_factor=10).replace(**kw)
    pts = np.random.default_rng(1).uniform(LO, HI, size=(60000, 2))
    return RegionalSampler(cfg, Grid(LO, HI, 6, 6, pts, 4, "contact"), seed=2)


def test_T48_cooldown_blocks_resplitting_after_a_similarity_merge():
    s = _sampler(merge=True, merge_similar=True, P_merge=1, theta_merge=0.0, merge_cooldown=3)
    s.E[:] = 1.0; s.E[7] = 20.0
    assert s.grid_event(0)["n_split"] == 1
    s.E[:] = 1.0
    k = 1
    while not s.grid_event(k)["n_merge"]:
        k += 1
    assert s.grid.L == 36 and s.cool[-1] == 3
    s.E[:] = 1.0; s.E[-1] = 20.0                                # the merged parent is hot again
    splits = [s.grid_event(k + i)["n_split"] for i in range(1, 6)]
    assert splits[:3] == [0, 0, 0] and splits[3] == 1           # blocked for 3 events, then allowed


def test_T49_gradnorm_energy_moves_probability_to_large_gradients():
    s = _sampler(dynamic=False, energy_mode="gradnorm", gn_every=1, B_R=36, B_P=3600)
    xc = s.grid.x0[14]
    rf = lambda idx: (np.ones(len(idx)), None)                     # equal residuals everywhere
    gf = lambda idx: np.where(s.grid.leaf_of[idx] == 14, 50.0, 1.0)  # but large loss gradients in leaf 14
    for k in range(30):
        s.refresh(k, rf, gf)
    assert s.p[14] == s.p.max() and s.p[14] > 3 * np.median(s.p)
    t = _sampler(dynamic=False, energy_mode="gradnorm", gn_every=1, B_R=36, B_P=3600)
    for k in range(30):
        t.refresh(k, rf)                                        # no grad_fn: gradient energy unchanged, p stays flat
    assert np.allclose(t.p, t.p[0])


def test_T50_fd_grad_norm_restores_weights_and_matches_exact_norms():
    torch.manual_seed(0)
    pde = make_pde("burgers"); m = MLP(pde.lo, pde.hi, 1, 2, 16)
    x, t = torch.rand(32) * 2 - 1, torch.rand(32)
    before = [q.detach().clone() for q in m.parameters()]
    G = fd_grad_norm(m, pde, x, t, torch.Generator().manual_seed(1), dirs=100)
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters())) and all(q.requires_grad for q in m.parameters())
    ex = []
    for i in range(32):
        m.zero_grad(); r2, _ = pde.residual(m, x[i:i + 1].clone(), t[i:i + 1].clone()); r2.sum().backward()
        ex.append(float(torch.sqrt(sum((q.grad ** 2).sum() for q in m.parameters()))))
    assert np.corrcoef(G, ex)[0, 1] > 0.98 and 0.8 < np.median(G / np.array(ex)) < 1.25


def test_T51_resume_and_registry(tmp_path):
    for e, extra in (("G4q", {"split_gate", "merge", "merge_similar", "merge_cooldown"}), ("N3q", {"energy_mode"})):
        A, B = get_config(e, "kdv").to_dict(), get_config("C3q", "kdv").to_dict()
        assert {k for k in A if A[k] != B[k]} == {"exp_id"} | extra
    tiny = dict(iterations=60, batch_size=128, n_ic=32, n_bc=32, depth=2, width=16, n_pool=40_000, B_R=50, B_P=200,
                eval_every=20, ckpt_every=20, snapshot_every=20, device="cpu", data_dir=DATA, k_warm=0, K_G=10,
                theta_split=1.0, P_split=1, gate_min=8, P_merge=1, gn_every=2)
    for e in ("G4q", "N3q"):
        a = get_config(e, "burgers", 5, out_dir=str(tmp_path / e / "a"), **tiny)
        ra = train(a)
        assert train(a.replace(out_dir=str(tmp_path / e / "b"), stop_after=20)) == {"stopped_at": 20}
        rb = train(a.replace(out_dir=str(tmp_path / e / "b")))
        assert ra["final"] == rb["final"] and ra["grid"] == rb["grid"]


def _r(e, s, sd, err, cells=100, sim=0, wall=1000.0, top=0.2):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, wall_clock_s=wall,
                grid=dict(leaf_count=cells, split_total=10, merge_total=sim, merge_similar_total=sim, gate_blocked=5, top10_share=top))


def test_T52_reports():
    runs = []
    for sd in range(2000, 2005):
        runs.append(_r("G3q", "kdv", sd, 2.4, 114, sim=98))
    for sd in range(2005, 2010):
        f = 1 + 0.01 * (sd - 2005)
        runs += [_r("C3q", "kdv", sd, 2.44 * f, 258), _r("G4q", "kdv", sd, 2.42 * f, 110, sim=12),
                 _r("C1q", "burgers", sd, 6.0 * f, 36), _r("C3q", "burgers", sd, 3.7 * f, 344), _r("G4q", "burgers", sd, 3.72 * f, 340)]
    t = churn_report(runs)
    assert "C1 churn: similarity merges per run G4q 12 vs G3q 98 (0.12x) -> FIXED" in t
    assert "C2 KdV fresh seeds: cells 110 vs 258 (0.43x), accuracy 1.008 (5/5) -> CONFIRMED" in t
    assert "C3 Burgers fresh seeds: G4q vs C3q 0.995" in t and "-> HOLDS" in t
    g = []
    for sd in range(2000, 2005):
        g += [_r("C3q", "burgers", sd, 3.7, wall=1000), _r("N3q", "burgers", sd, 3.0, wall=1300),
              _r("C3q", "schrodinger", sd, 2.26), _r("N3q", "schrodinger", sd, 2.3)]
    t = gradnorm_report(g)
    assert "P2 burgers: N3q vs C3q 1.233 (5/5) -> BETTER" in t and "P2 schrodinger: N3q vs C3q 0.983 (0/5) -> no harm" in t
