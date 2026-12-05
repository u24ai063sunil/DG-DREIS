"""The five benchmark PDEs (six settings, plus the common Allen-Cahn form).

Each PDE provides its domain, the squared residual magnitude, the optional curvature
term |u_xx|^2 used by DREIS, soft IC/BC losses, and a reference solution on an
evaluation grid. Domains and IC/BC for the standard benchmarks follow the usual
Raissi et al. setups [ASSUMPTION: the paper states only the PDEs].
"""
from __future__ import annotations

import math
import os

import numpy as np
import scipy.io
import torch


def d(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def _rand(gen, n, lo, hi, device):
    return (lo + (hi - lo) * torch.rand(n, generator=gen)).to(device)


class PDE:
    name = ""
    lo = (0.0, 0.0)
    hi = (1.0, 1.0)
    out_dim = 1
    periodic = False

    def residual(self, model, x, t, curvature=False):
        """Returns (rho^2, |u_xx|^2 or None), each of shape (n,)."""
        raise NotImplementedError

    def u0(self, x):
        raise NotImplementedError

    def ic_bc_loss(self, model, n_ic, n_bc, gen, device):
        x0 = _rand(gen, n_ic, self.lo[0], self.hi[0], device)
        u = model(x0, torch.full_like(x0, self.lo[1]))
        ic = ((u - self.u0(x0)) ** 2).sum(-1).mean()
        tb = _rand(gen, n_bc, self.lo[1], self.hi[1], device)
        xl = torch.full_like(tb, self.lo[0])
        xr = torch.full_like(tb, self.hi[0])
        if self.periodic:
            xl.requires_grad_(True)
            xr.requires_grad_(True)
            ul, ur = model(xl, tb), model(xr, tb)
            bc = ((ul - ur) ** 2).sum(-1).mean()
            for k in range(self.out_dim):
                bc = bc + ((d(ul[:, k], xl) - d(ur[:, k], xr)) ** 2).mean()
        else:
            bc = (model(xl, tb) ** 2).sum(-1).mean() + (model(xr, tb) ** 2).sum(-1).mean()
        return ic, bc

    def reference(self, data_dir):
        """Returns (x, t, U) flattened: x, t of shape (M,), U of shape (M, out_dim)."""
        raise NotImplementedError


def _grid_ref(x, t, U):
    X, T = np.meshgrid(x, t, indexing="ij")          # U indexed [x, t, ...]
    return X.ravel(), T.ravel(), U.reshape(X.size, -1)


class Burgers(PDE):
    name, lo, hi = "burgers", (-1.0, 0.0), (1.0, 1.0)
    nu = 0.01 / math.pi

    def u0(self, x):
        return -torch.sin(math.pi * x)[:, None]

    def residual(self, model, x, t, curvature=False):
        x.requires_grad_(True); t.requires_grad_(True)
        u = model(x, t)[:, 0]
        ux, ut = d(u, x), d(u, t)
        uxx = d(ux, x)
        r = ut + u * ux - self.nu * uxx
        return r ** 2, (uxx ** 2 if curvature else None)

    def reference(self, data_dir):
        m = scipy.io.loadmat(os.path.join(data_dir, "burgers_shock.mat"))
        return _grid_ref(m["x"].ravel(), m["t"].ravel(), m["usol"])


class AllenCahn(PDE):
    name, lo, hi, periodic = "allen_cahn", (-1.0, 0.0), (1.0, 1.0), True

    def __init__(self, form="paper"):
        self.form = form  # paper: u_t - eps^2 u_xx - u + u^3 ; raissi: u_t - 1e-4 u_xx + 5u^3 - 5u

    def u0(self, x):
        return (x ** 2 * torch.cos(math.pi * x))[:, None]

    def residual(self, model, x, t, curvature=False):
        x.requires_grad_(True); t.requires_grad_(True)
        u = model(x, t)[:, 0]
        ux, ut = d(u, x), d(u, t)
        uxx = d(ux, x)
        if self.form == "paper":
            r = ut - 1e-4 * uxx - u + u ** 3
        else:
            r = ut - 1e-4 * uxx + 5 * u ** 3 - 5 * u
        return r ** 2, (uxx ** 2 if curvature else None)

    def reference(self, data_dir):
        if self.form == "raissi":
            m = scipy.io.loadmat(os.path.join(data_dir, "AC.mat"))
            return _grid_ref(m["x"].ravel(), m["tt"].ravel(), m["uu"])
        z = np.load(os.path.join(data_dir, "ac_paper.npz"))
        return _grid_ref(z["x"], z["t"], z["u"])


class KdV(PDE):
    name, lo, hi, periodic = "kdv", (-1.0, 0.0), (1.0, 1.0), True
    beta = 0.0025

    def u0(self, x):
        return torch.cos(math.pi * x)[:, None]

    def residual(self, model, x, t, curvature=False):
        x.requires_grad_(True); t.requires_grad_(True)
        u = model(x, t)[:, 0]
        ux, ut = d(u, x), d(u, t)
        uxx = d(ux, x)
        uxxx = d(uxx, x)
        r = ut + u * ux + self.beta * uxxx
        return r ** 2, (uxx ** 2 if curvature else None)

    def reference(self, data_dir):
        m = scipy.io.loadmat(os.path.join(data_dir, "KdV.mat"))
        return _grid_ref(m["x"].ravel(), m["tt"].ravel(), m["uu"])


class Schrodinger(PDE):
    name, lo, hi, periodic, out_dim = "schrodinger", (-5.0, 0.0), (5.0, math.pi / 2), True, 2

    def u0(self, x):
        return torch.stack([2.0 / torch.cosh(x), torch.zeros_like(x)], -1)

    def residual(self, model, x, t, curvature=False):
        x.requires_grad_(True); t.requires_grad_(True)
        h = model(x, t)
        u, v = h[:, 0], h[:, 1]
        ux, vx = d(u, x), d(v, x)
        uxx, vxx = d(ux, x), d(vx, x)
        ut, vt = d(u, t), d(v, t)
        m2 = u ** 2 + v ** 2
        r_re = -vt + 0.5 * uxx + m2 * u
        r_im = ut + 0.5 * vxx + m2 * v
        return r_re ** 2 + r_im ** 2, (uxx ** 2 + vxx ** 2 if curvature else None)

    def reference(self, data_dir):
        m = scipy.io.loadmat(os.path.join(data_dir, "NLS.mat"))
        h = m["uu"]
        return _grid_ref(m["x"].ravel(), m["tt"].ravel(), np.stack([h.real, h.imag], -1))


# VCMS reconstruction (complete_solution.docx Sec. 8.3). v, x0(SD), sigma: [PAPER]; x0(FL): [INFERRED]; rest: [ASSUMPTION].
VCMS_PARAMS = {
    "vcms_fl": dict(v=0.85, x0=0.12, sigma=0.01, a0=0.004, ab=0.020, xb=0.30, wb=0.08, as_=0.036, xs=0.65, ws=0.02,
                    A=20.0, lam=2.0, b=0.05, wp=0.03, fp=15.0),
    "vcms_sd": dict(v=0.58, x0=0.18, sigma=0.01, a0=0.021, ab=0.002, xb=0.30, wb=0.08, as_=0.0, xs=0.65, ws=0.02,
                    A=20.0, lam=2.0, b=0.05, wp=0.03, fp=15.0),
}


def vcms_a(x, P, lib=np):
    return P["a0"] + P["ab"] * lib.exp(-(x - P["xb"]) ** 2 / (2 * P["wb"] ** 2)) + 0.5 * P["as_"] * (1 + lib.tanh((x - P["xs"]) / P["ws"]))


def vcms_s(x, t, P, lib=np):
    xc = P["x0"] + P["v"] * t
    return P["A"] * lib.exp(-P["lam"] * t) * lib.exp(-(x - xc) ** 2 / (2 * P["sigma"] ** 2))


def vcms_u0(x, P, lib=np):
    return lib.sin(math.pi * x) + P["b"] * lib.exp(-(x - 0.35) ** 2 / (2 * P["wp"] ** 2)) * lib.sin(2 * math.pi * P["fp"] * x)


class VCMS(PDE):
    lo, hi = (0.0, 0.0), (1.0, 1.0)

    def __init__(self, regime):
        self.name, self.P = regime, VCMS_PARAMS[regime]

    def path(self, t):
        return self.P["x0"] + self.P["v"] * t

    def u0(self, x):
        return vcms_u0(x, self.P, torch)[:, None]

    def residual(self, model, x, t, curvature=False):
        x.requires_grad_(True); t.requires_grad_(True)
        u = model(x, t)[:, 0]
        ux, ut = d(u, x), d(u, t)
        flux = vcms_a(x, self.P, torch) * ux
        r = ut - d(flux, x) - vcms_s(x, t, self.P, torch)
        uxx = d(ux, x) if curvature else None
        return r ** 2, (uxx ** 2 if curvature else None)

    def reference(self, data_dir):
        z = np.load(os.path.join(data_dir, f"{self.name}.npz"))
        return _grid_ref(z["x"], z["t"], z["u"])


class BurgersSharp(Burgers):
    """Same Burgers setup with viscosity ν/2 = 0.005/π (notebook 19: sharper shock, 2× thinner).

    ν/4 was the first choice, but a CPU pilot (19 Nov, seed 2000, 10k steps) showed that the PINN does not train at
    ν/4 under our protocol with either fixed DREIS (L2RE 0.41) or DG-DREIS (0.40), so no sampler comparison is
    possible there. At ν/2 fixed DREIS reached 0.061 at 10k steps and was still falling."""
    name = "burgers_sharp"
    nu = 0.005 / math.pi

    def reference(self, data_dir):
        path = os.path.join(data_dir, "burgers_sharp.npz")
        if os.path.exists(path):
            z = np.load(path)
            return _grid_ref(z["x"], z["t"], z["u"])
        from .reference import solve_burgers_cole_hopf
        x, t, u = solve_burgers_cole_hopf(self.nu)
        cache = os.environ.get("DREIS_REF_CACHE")
        if cache:
            os.makedirs(cache, exist_ok=True)
            np.savez(os.path.join(cache, "burgers_sharp.npz"), x=x, t=t, u=u)
        return _grid_ref(x, t, u)


class Poisson2D(PDE):
    """−Δu = f on [−1, 1]² with manufactured peak u = exp(−r²/ε), ε = 0.005 (notebook 19).

    The second coordinate is spatial y (still passed as the trainer's `t` slot). No initial
    condition: all four sides are Dirichlet. Direction-adaptive splitting is preferred so
    children stay binary when one axis dominates; the isotropic peak often yields 2×2.
    """
    name, lo, hi = "poisson_peak", (-1.0, -1.0), (1.0, 1.0)
    eps = 0.005
    has_ic = False

    def u0(self, x):
        # unused (elliptic); kept so callers that expect u0 do not crash
        return torch.exp(-(x ** 2) / self.eps)[:, None]

    def u_exact(self, x, y):
        return torch.exp(-(x ** 2 + y ** 2) / self.eps)[:, None]

    def forcing(self, x, y, lib=torch):
        # f = −Δu for u = exp(−r²/ε): f = u · (4/ε − 4 r²/ε²)
        r2 = x ** 2 + y ** 2
        u = lib.exp(-r2 / self.eps)
        return u * (4.0 / self.eps - 4.0 * r2 / (self.eps ** 2))

    def residual(self, model, x, t, curvature=False):
        # t is y; residual of −Δu − f = 0 ⇔ u_xx + u_yy + f = 0 with f = −Δu_exact
        x.requires_grad_(True); t.requires_grad_(True)
        u = model(x, t)[:, 0]
        ux, uy = d(u, x), d(u, t)
        uxx, uyy = d(ux, x), d(uy, t)
        r = uxx + uyy + self.forcing(x, t)
        return r ** 2, ((uxx ** 2 + uyy ** 2) if curvature else None)

    def ic_bc_loss(self, model, n_ic, n_bc, gen, device):
        ic = torch.zeros((), device=device)
        if n_bc <= 0:
            return ic, ic
        # equal share on the four edges of [−1, 1]²
        n = max(1, n_bc // 4)
        xs = _rand(gen, n, self.lo[0], self.hi[0], device)
        ys = _rand(gen, n, self.lo[1], self.hi[1], device)
        edges = [
            (xs, torch.full_like(xs, self.lo[1])),
            (xs, torch.full_like(xs, self.hi[1])),
            (torch.full_like(ys, self.lo[0]), ys),
            (torch.full_like(ys, self.hi[0]), ys),
        ]
        bc = torch.zeros((), device=device)
        for xe, ye in edges:
            bc = bc + ((model(xe, ye) - self.u_exact(xe, ye)) ** 2).sum(-1).mean()
        return ic, bc / 4.0

    def reference(self, data_dir):
        n = 129  # odd so (0,0) sits on a node
        x = np.linspace(self.lo[0], self.hi[0], n)
        y = np.linspace(self.lo[1], self.hi[1], n)
        X, Y = np.meshgrid(x, y, indexing="ij")
        U = np.exp(-(X ** 2 + Y ** 2) / self.eps)
        return _grid_ref(x, y, U)


RING_DELTA = {"poisson_ring": 0.02, "poisson_ring_thin": 0.01}


class PoissonRing(Poisson2D):
    """−Δu = f on [−1, 1]² with a sharp circular front u = tanh((r − 0.5)/δ) (notebook-25 pilot only).

    Piloted on CPU for a 2-D rescue test and dropped before the rules: at δ = 0.02 the 6×6 grid beat 25×25 on the
    pilot seed, and at δ = 0.01 no method trained in 10k steps. Kept so the pilot can be reproduced.

    A curved 2-D analogue of the Burgers shock: the front is thin (δ = 0.02 or 0.01) and not aligned with any grid
    line, so most of a coarse cell that contains it is flat. f = −(u'' + u'/r); u' ≈ 0 near r = 0, so a tiny floor on
    r keeps the 1/r term finite. Dirichlet data from the exact field on all four sides.
    """
    r0 = 0.5

    def __init__(self, setting: str = "poisson_ring"):
        self.name = setting
        self.delta = RING_DELTA[setting]

    def _r(self, x, y, lib=torch):
        return lib.sqrt(x ** 2 + y ** 2 + 1e-12)

    def u0(self, x):
        return torch.tanh((x.abs() - self.r0) / self.delta)[:, None]

    def u_exact(self, x, y):
        return torch.tanh((self._r(x, y) - self.r0) / self.delta)[:, None]

    def forcing(self, x, y, lib=torch):
        r = self._r(x, y, lib)
        th = lib.tanh((r - self.r0) / self.delta)
        sech2 = 1.0 - th ** 2
        up = sech2 / self.delta
        upp = -2.0 * th * sech2 / self.delta ** 2
        return -(upp + up / r)

    def reference(self, data_dir):
        n = 513  # 0.0039 spacing: 5 points per front width at δ = 0.02, 2.6 at δ = 0.01
        x = np.linspace(self.lo[0], self.hi[0], n)
        y = np.linspace(self.lo[1], self.hi[1], n)
        X, Y = np.meshgrid(x, y, indexing="ij")
        U = np.tanh((np.sqrt(X ** 2 + Y ** 2 + 1e-12) - self.r0) / self.delta)
        return _grid_ref(x, y, U)


def make_pde(setting: str, ac_form: str = "paper") -> PDE:
    if setting == "burgers":
        return Burgers()
    if setting == "burgers_sharp":
        return BurgersSharp()
    if setting == "poisson_peak":
        return Poisson2D()
    if setting in RING_DELTA:
        return PoissonRing(setting)
    if setting in ("allen_cahn", "allen_cahn_raissi"):
        return AllenCahn("raissi" if setting == "allen_cahn_raissi" else ac_form)
    if setting == "kdv":
        return KdV()
    if setting == "schrodinger":
        return Schrodinger()
    if setting in VCMS_PARAMS:
        return VCMS(setting)
    raise KeyError(setting)
