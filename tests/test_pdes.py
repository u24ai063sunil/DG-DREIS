"""PDE residuals against manufactured analytic fields, and reference-data conventions."""
import math
import os

import numpy as np
import pytest
import torch

from dreis_lab.pdes import VCMS, AllenCahn, Burgers, KdV, Schrodinger, make_pde, vcms_a, vcms_s
from dreis_lab.reference import solve_vcms

DATA = os.environ.get("DREIS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))


def pts(pde, n=64):
    g = torch.Generator().manual_seed(0)
    x = pde.lo[0] + (pde.hi[0] - pde.lo[0]) * torch.rand(n, generator=g, dtype=torch.float64)
    t = pde.lo[1] + (pde.hi[1] - pde.lo[1]) * torch.rand(n, generator=g, dtype=torch.float64)
    return x, t


f = lambda x, t: (torch.sin(2 * x) * torch.exp(-t))[:, None]      # u, u_x=2cos e, u_xx=-4 sin e, u_xxx=-8cos e, u_t=-u


def test_burgers_residual():
    p = Burgers(); x, t = pts(p)
    r2, c2 = p.residual(f, x.clone(), t.clone(), curvature=True)
    u, ux, uxx = torch.sin(2 * x) * torch.exp(-t), 2 * torch.cos(2 * x) * torch.exp(-t), -4 * torch.sin(2 * x) * torch.exp(-t)
    torch.testing.assert_close(r2, (-u + u * ux - p.nu * uxx) ** 2)
    torch.testing.assert_close(c2, uxx ** 2)


def test_kdv_and_allen_cahn_residuals():
    x, t = pts(KdV())
    u, ux, uxxx = torch.sin(2 * x) * torch.exp(-t), 2 * torch.cos(2 * x) * torch.exp(-t), -8 * torch.cos(2 * x) * torch.exp(-t)
    uxx = -4 * u
    torch.testing.assert_close(KdV().residual(f, x.clone(), t.clone())[0], (-u + u * ux + 0.0025 * uxxx) ** 2)
    torch.testing.assert_close(AllenCahn("paper").residual(f, x.clone(), t.clone())[0], (-u - 1e-4 * uxx - u + u ** 3) ** 2)
    torch.testing.assert_close(AllenCahn("raissi").residual(f, x.clone(), t.clone())[0], (-u - 1e-4 * uxx + 5 * u ** 3 - 5 * u) ** 2)


def test_schrodinger_residual_on_exact_soliton():
    # h = sech(x) exp(i t/2) solves i h_t + 0.5 h_xx + |h|^2 h = 0
    p = Schrodinger(); x, t = pts(p)
    h = lambda x, t: torch.stack([torch.cos(t / 2) / torch.cosh(x), torch.sin(t / 2) / torch.cosh(x)], -1)
    r2, _ = p.residual(h, x.clone(), t.clone())
    assert r2.max() < 1e-20


def test_vcms_residual_matches_expanded_form():
    p = VCMS("vcms_fl"); x, t = pts(p)
    r2, _ = p.residual(f, x.clone(), t.clone())
    xs = x.clone().requires_grad_(True)
    a = vcms_a(xs, p.P, torch); ax = torch.autograd.grad(a.sum(), xs)[0]
    u, ux, uxx = torch.sin(2 * x) * torch.exp(-t), 2 * torch.cos(2 * x) * torch.exp(-t), -4 * torch.sin(2 * x) * torch.exp(-t)
    torch.testing.assert_close(r2, (-u - (ax.detach() * ux + a.detach() * uxx) - vcms_s(x, t, p.P, torch)) ** 2)


@pytest.mark.parametrize("setting", ["burgers", "allen_cahn", "allen_cahn_raissi", "kdv", "schrodinger", "vcms_fl", "vcms_sd"])
def test_reference_initial_condition_matches_u0(setting):
    p = make_pde(setting)
    x, t, U = p.reference(DATA)
    at0 = t == t.min()
    assert t.min() == pytest.approx(p.lo[1]) and t.max() <= p.hi[1] + 1e-12
    u0 = p.u0(torch.tensor(x[at0])).numpy()
    tol = {"burgers": 2e-2, "vcms_fl": 1e-5, "vcms_sd": 1e-5}.get(setting, 1e-6)   # .mat precision; linear interp of the FV solution
    np.testing.assert_allclose(U[at0], u0, atol=tol)


def test_burgers_sharp_reference_matches_ic():
    p = make_pde("burgers_sharp")
    x, t, U = p.reference(DATA)
    at0 = t == t.min()
    u0 = p.u0(torch.tensor(x[at0])).numpy()
    np.testing.assert_allclose(U[at0], u0, atol=1e-10)


@pytest.mark.slow
def test_T14_vcms_solver_converges():
    for regime in ("vcms_fl", "vcms_sd"):
        u, u2 = solve_vcms(regime, 4001), solve_vcms(regime, 2001)
        assert np.linalg.norm(u - u2) / np.linalg.norm(u) < 1e-5
