"""T1-T3, T6, T9-T12: sampler mathematics."""
import math

import numpy as np
import pytest
from scipy.stats import chisquare

from dreis_lab.config import RunConfig
from dreis_lab.grid import Grid
from dreis_lab.samplers import RegionalSampler

LO, HI = (-1.0, 0.0), (1.0, 1.5)       # non-square domain -> rectangular cells


def make(nx=7, nt=5, conn=4, N=20000, seed=0, **kw):
    cfg = RunConfig(grid_nx=nx, grid_nt=nt, connectivity=conn, gamma=0.3, alpha=1.3, kappa=2.0, **kw)
    pts = np.random.default_rng(seed).uniform(LO, HI, size=(N, 2))
    g = Grid(LO, HI, nx, nt, pts, conn, cfg.adjacency)
    return cfg, RegionalSampler(cfg, g, seed=1)


def paper_update(E, p, S, Ehat, nx, nt, conn, c, sign=1):
    """Independent loop implementation of paper Eq. 4, Alg. 1 l.10 and Eq. 5 on the uniform grid."""
    R = nx * nt

    def nbrs(r):
        i, j = divmod(r, nt)
        steps = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if conn == 8 else [])
        return [(i + a) * nt + (j + b) for a, b in steps if 0 <= i + a < nx and 0 <= j + b < nt]

    Sset = dict(zip(S.tolist(), Ehat.tolist()))
    tgt = np.array([Sset[r] if r in Sset else np.mean([E[s] for s in nbrs(r)]) for r in range(R)])
    En = c.beta_E * E + (1 - c.beta_E) * tgt
    pt = (En + c.eps) ** c.alpha
    pt /= pt.sum()
    pb = np.zeros(R)
    for r in range(R):
        cl = [r] + nbrs(r)
        wts = np.array([math.exp(sign * c.kappa * (En[r] - En[s])) for s in cl])
        pb[r] = (wts / wts.sum() * pt[cl]).sum()
    pb /= pb.sum()
    pn = (1 - c.eta) * (c.beta_p * p + (1 - c.beta_p) * ((1 - c.gamma) * pt + c.gamma * pb)) + c.eta / R
    return En, pn / pn.sum()


@pytest.mark.parametrize("conn", [4, 8])
@pytest.mark.parametrize("mode", [("literal", "unweighted"), ("area", "contact")])
@pytest.mark.parametrize("sign", [1, -1])
def test_T1_exact_reduction_to_paper(conn, mode, sign):
    cfg, s = make(conn=conn, weighting=mode[0], adjacency=mode[1], s_kappa=sign)
    rng = np.random.default_rng(5)
    E, p = s.E.copy(), s.p.copy()
    for _ in range(40):
        S = np.sort(rng.choice(s.grid.L, 12, replace=False))
        Ehat = rng.uniform(0.01, 5.0, len(S))
        E, p = paper_update(E, p, S, Ehat, cfg.grid_nx, cfg.grid_nt, conn, cfg, sign)
        s.update(S, Ehat)
        np.testing.assert_allclose(s.E, E, rtol=1e-12, atol=0)
        np.testing.assert_allclose(s.p, p, rtol=1e-10, atol=1e-15)


def family_share(s, members):
    w = s.mass_w()
    pt = w * (s.E + s.cfg.eps) ** s.cfg.alpha
    return pt[members].sum() / pt.sum()


def _split_one(s, r):
    s.cfg = s.cfg.replace(dynamic=True, theta_split=0.0, P_split=1, k_warm=0, K_G=1, n_child=1, L_max_factor=10)
    before = s.grid.L
    s.E[:] = 1.0; s.E[r] = 3.0
    s.grid.splittable[:] = False; s.grid.splittable[r] = True
    s.grid_event(0)
    assert s.grid.L == before + 3
    return np.arange(s.grid.L - 4, s.grid.L)


def test_T2_area_split_preserves_tempered_and_floor_mass():
    cfg, s = make(weighting="area", adjacency="contact")
    r = 17
    s.E[:] = 1.0; s.E[r] = 3.0
    f_before = family_share(s, [r]); floor_before = s.mass_w()[r]; p_before = s.p[r]
    kids = _split_one(s, r)
    assert family_share(s, kids) == pytest.approx(f_before, rel=1e-12)
    assert s.mass_w()[kids].sum() == pytest.approx(floor_before, rel=1e-12)
    assert s.p[kids].sum() == pytest.approx(p_before, rel=1e-12)            # conservation at split
    np.testing.assert_allclose(s.p[kids], p_before / 4, rtol=1e-12)


def test_T3_literal_split_amplifies_by_formula():
    cfg, s = make(weighting="literal", adjacency="unweighted")
    r = 17
    s.E[:] = 1.0; s.E[r] = 3.0
    f = family_share(s, [r])
    kids = _split_one(s, r)
    assert family_share(s, kids) == pytest.approx(4 * f / (1 + 3 * f), rel=1e-12)


def test_T2b_count_split_keeps_pointwise_q():
    cfg, s = make(weighting="area", adjacency="contact", split_mass="count")
    r = 17
    q_before = s.p[r] / s.grid.n[r]
    kids = _split_one(s, r)
    np.testing.assert_allclose(s.p[kids] / s.grid.n[kids], q_before, rtol=1e-12)


def test_T6_normalisation_through_updates_and_splits():
    cfg, s = make(weighting="area", adjacency="contact", dynamic=True, theta_split=1.2, P_split=1, k_warm=0, K_G=1,
                  n_child=4, D_max=3, L_max_factor=3)
    rng = np.random.default_rng(3)
    for k in range(30):
        S = np.sort(rng.choice(s.grid.L, 10, replace=False))
        Ehat = rng.gamma(0.5, 2.0, len(S))
        s.update(S, Ehat)
        s.grid_event(k)
        assert (s.p >= 0).all() and s.p.sum() == pytest.approx(1.0, abs=1e-12)
        q = s.p[s.grid.leaf_of] / s.grid.n[s.grid.leaf_of]
        assert q.sum() == pytest.approx(1.0, abs=1e-10)
    assert s.grid.L > cfg.grid_nx * cfg.grid_nt


def test_T9_two_stage_sampler_matches_q():
    cfg, s = make(nx=4, nt=4, N=400, weighting="area", adjacency="contact")
    s.p = np.random.default_rng(2).dirichlet(np.ones(s.grid.L))
    q = s.p[s.grid.leaf_of] / s.grid.n[s.grid.leaf_of]
    draws = np.concatenate([s.sample(4096, 0)[0] for _ in range(100)])
    obs = np.bincount(draws, minlength=400)
    assert chisquare(obs, q * len(draws)).pvalue > 1e-3


def test_T9b_importance_weights():
    cfg, s = make(tau_max=1.0, tau_warmup=0)
    idx, w = s.sample(1000, 0)
    assert w.mean() == pytest.approx(1.0)
    cfg, s = make(tau_max=0.5, tau_warmup=100)
    _, w = s.sample(100, 0)
    np.testing.assert_allclose(w, 1.0)                    # tau = 0 at step 0 -> unweighted


def test_T9c_mean_normalized_weights_match_snis_loss():
    raw = np.array([0.5, 1.0, 2.0, 4.0])
    residual_sq = np.array([4.0, 1.0, 9.0, 16.0])
    weights = raw / raw.mean()
    implemented = np.mean(weights * residual_sq)
    snis = np.sum(raw * residual_sq) / np.sum(raw)
    assert weights.mean() == pytest.approx(1.0)
    assert implemented == pytest.approx(snis)


def test_T10_guards():
    cfg, s = make(weighting="area", adjacency="contact", dynamic=True, theta_split=2.0, P_split=2, k_warm=100,
                  K_G=10, n_child=8, D_max=1, L_max_factor=41.5 / 35)
    s.E[:] = 1.0; s.E[[3, 20]] = 10.0
    assert s.grid_event(50) == {}                         # before warm-up
    assert s.grid_event(105) == {}                        # not a K_G multiple
    assert s.grid_event(100)["n_split"] == 0              # persistence 1 < P_split
    assert s.grid_event(110)["n_split"] == 2              # persistent -> both split (L_max allows +6)
    s.E[:] = 1.0; s.E[-1] = 50.0
    s.grid_event(120); assert s.grid_event(130)["n_split"] == 0   # D_max = 1 reached
    cfg, s = make(N=2000, weighting="area", adjacency="contact", dynamic=True, theta_split=2.0, P_split=1, k_warm=0,
                  K_G=1, n_child=10_000)
    s.E[:] = 1.0; s.E[3] = 10.0
    assert s.grid_event(0)["n_split"] == 0 and not s.grid.splittable[3]   # child guard rejects, marks unsplittable


def test_T11_probe_allocation():
    cfg, s = make()
    s.p = np.random.default_rng(1).dirichlet(np.ones(s.grid.L) * 0.3)
    S = s.select_regions()
    assert len(S) == min(cfg.B_R, s.grid.L) and len(set(S)) == len(S)
    m = s.allocate(S)
    assert m.sum() == cfg.B_P and (m >= 0).all()
