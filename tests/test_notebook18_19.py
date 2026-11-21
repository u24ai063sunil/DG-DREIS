"""Notebooks 18–20: registry, Cole–Hopf / Poisson PDEs, and report verdicts."""
import math
import os

import numpy as np
import pytest
import torch

from dreis_lab.analysis import (
    better_settings_report,
    decide_confirmed,
    seed_hygiene_report,
    sharp_pde_report,
)
from dreis_lab.experiments import (
    NB18_CANDIDATES,
    get_config,
    register_improved,
)
from dreis_lab.pdes import Burgers, BurgersSharp, Poisson2D, make_pde
from dreis_lab.reference import solve_burgers_cole_hopf

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def test_nb18_candidates_are_single_change_of_C3q():
    base = get_config("C3q", "burgers").to_dict()
    for e in NB18_CANDIDATES:
        d = get_config(e, "burgers").to_dict()
        changed = {k for k in d if d[k] != base[k]} - {"exp_id"}
        assert len(changed) == 1, (e, changed)


def test_register_improved_builds_plus_ids():
    register_improved(["H_B4096", "H_bE0.95"])
    c = get_config("C3q+", "burgers")
    assert c.batch_size == 4096 and c.beta_E == 0.95 and c.beta_p == 0.9
    d = get_config("D3q+", "burgers")
    assert d.split_dir == "adaptive" and d.batch_size == 4096
    f = get_config("C1q+", "burgers")
    assert f.dynamic is False and f.batch_size == 4096
    register_improved([])  # reset placeholders for other tests


def _r(e, s, sd, err, cells=100, wall=1000.0):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, final={"l2re": err},
                wall_clock_s=wall, grid={"leaf_count": cells})


def test_better_settings_report_a1_a2():
    runs = []
    for sd in range(2015, 2020):
        runs.append(_r("C3q", "burgers", sd, 4.0))
        runs.append(_r("H_B4096", "burgers", sd, 4.0 / 1.2))          # 1.2× better → A1
        runs.append(_r("H_bE0.95", "burgers", sd, 4.0 / 1.01))         # noise
        runs.append(_r("H_bp0.8", "burgers", sd, 4.0 / 1.01))
        runs.append(_r("C1q+", "burgers", sd, 8.0))
        runs.append(_r("C3q+", "burgers", sd, 8.0 / 1.5))              # rescue 1.5
        runs.append(_r("D3q+", "burgers", sd, 8.0 / 1.5 / 1.02))
    assert decide_confirmed(runs) == ["H_B4096"]
    t = better_settings_report(runs, confirmed=["H_B4096"])
    assert "A1 H_B4096" in t and "CONFIRMED" in t
    assert "rescue KEPT" in t
    assert "non-inferior" in t


def test_cole_hopf_matches_ic_and_standard_mat():
    import scipy.io
    x, t, U = solve_burgers_cole_hopf(0.01 / math.pi, n_quad=64)
    np.testing.assert_allclose(U[:, 0], -np.sin(math.pi * x), atol=1e-12)
    # against the public burgers_shock.mat (same IC/ν); quadrature vs tabulated PDE solution
    m = scipy.io.loadmat(os.path.join(DATA, "burgers_shock.mat"))
    xref, tref, Uref = m["x"].ravel(), m["t"].ravel(), m["usol"]
    _, _, Ugh = solve_burgers_cole_hopf(0.01 / math.pi, x_eval=xref, t_eval=tref, n_quad=96)
    assert np.abs(Ugh - Uref).max() < 1e-8                      # exact solution: agrees with the tabulated data


def _cole_hopf_brute(nu, x, t, n=400_001):
    """Independent check: direct trapezoid over a window covering the full range of the integrand."""
    a = 4 * nu * t
    W = math.sqrt(a * (1 / (nu * math.pi) + 60))
    y = np.linspace(x - W, x + W, n)
    lg = -(x - y) ** 2 / a - np.cos(math.pi * y) / (2 * nu * math.pi)
    w = np.exp(lg - lg.max())
    return -(w * np.sin(math.pi * y)).sum() / w.sum()


def test_cole_hopf_sharp_matches_brute_force_and_stored_reference():
    # Gauss-Hermite quadrature (the first version) was off by up to 0.02 here, near the shock at t ~ 0.7
    nu = 0.0025 / math.pi
    xs, ts = np.array([-0.4, -0.02, -0.004, 0.0, 0.006, 0.03, 0.5]), np.array([0.5, 0.7, 0.8, 1.0])
    _, _, U = solve_burgers_cole_hopf(nu, xs, ts)
    for i, x in enumerate(xs):
        for j, t in enumerate(ts):
            assert abs(U[i, j] - _cole_hopf_brute(nu, x, t)) < 1e-9, (x, t)
    z = np.load(os.path.join(DATA, "burgers_sharp.npz"))         # the stored reference is for BurgersSharp.nu
    ii, jj = [0, 60, 127, 128, 140, 255], [0, 50, 70, 100]
    _, _, V = solve_burgers_cole_hopf(BurgersSharp.nu, z["x"][ii], z["t"][jj])
    np.testing.assert_allclose(z["u"][np.ix_(ii, jj)], V, atol=1e-10)


def test_burgers_sharp_nu_and_residual():
    p = BurgersSharp()
    assert p.nu == pytest.approx(Burgers().nu / 2)
    g = torch.Generator().manual_seed(0)
    x = p.lo[0] + (p.hi[0] - p.lo[0]) * torch.rand(32, generator=g, dtype=torch.float64)
    t = p.lo[1] + (p.hi[1] - p.lo[1]) * torch.rand(32, generator=g, dtype=torch.float64)
    f = lambda x, t: (torch.sin(2 * x) * torch.exp(-t))[:, None]
    r2, _ = p.residual(f, x.clone(), t.clone())
    u = torch.sin(2 * x) * torch.exp(-t)
    ux, uxx = 2 * torch.cos(2 * x) * torch.exp(-t), -4 * torch.sin(2 * x) * torch.exp(-t)
    torch.testing.assert_close(r2, (-u + u * ux - p.nu * uxx) ** 2)


def test_poisson_peak_exact_field_has_tiny_residual():
    p = Poisson2D()
    g = torch.Generator().manual_seed(1)
    x = p.lo[0] + (p.hi[0] - p.lo[0]) * torch.rand(64, generator=g, dtype=torch.float64)
    y = p.lo[1] + (p.hi[1] - p.lo[1]) * torch.rand(64, generator=g, dtype=torch.float64)
    exact = lambda x, y: p.u_exact(x, y)
    r2, _ = p.residual(exact, x.clone(), y.clone())
    assert float(r2.max().detach()) < 1e-8
    xr, yr, U = p.reference(DATA)
    assert U.shape[1] == 1
    # peak is at (0,0); with even grid size the nearest node is slightly off-centre
    assert U.max() > 0.95


def test_make_pde_new_settings():
    assert isinstance(make_pde("burgers_sharp"), BurgersSharp)
    assert isinstance(make_pde("poisson_peak"), Poisson2D)
    c = get_config("C3q", "poisson_peak")
    assert c.n_ic == 0 and c.iterations == 20_000 and c.grid_nx == 6


def test_sharp_pde_report_and_seed_hygiene():
    runs = []
    for s, factor in (("burgers_sharp", 2.0), ("poisson_peak", 1.3)):
        for sd in range(2000, 2005):
            runs += [
                _r("E0", s, sd, 10.0), _r("E1", s, sd, 5.0), _r("C1q", s, sd, 5.0 * factor),
                _r("C3q", s, sd, 5.0), _r("D3q", s, sd, 5.0 / 1.08 if s == "burgers_sharp" else 5.0),
            ]
    t = sharp_pde_report(runs)
    assert "B1 burgers_sharp" in t and "MATTERS" in t
    assert "BIGGER" in t  # 2.0 > 1.63
    assert "direction HELPS" in t
    assert "B5 poisson_peak" in t

    sch = []
    for sd in range(2000, 2010):
        sch += [_r("C1q", "schrodinger", sd, 3.0), _r("C3q", "schrodinger", sd, 3.0 / 1.2)]
    t2 = seed_hygiene_report(sch)
    assert "S1 pooled" in t2 and "HOLDS" in t2
    assert "1.05" in t2 and "miss" in t2.lower()
