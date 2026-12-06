"""PDEs on (x, y, t) for notebook 27 (higher-dimensional test). Inputs are an (N, 3) tensor X = [x, y, t] on the
unit cube [0, 1]^3; Dirichlet data on the four side faces and the initial condition are taken from the exact solution.

burgers2d_R{R}: coupled 2-D viscous Burgers, u_t + u u_x + v u_y = (u_xx + u_yy)/R (same for v), with the classical
    exact solution (Fletcher 1983; Bahadir 2003) u = 3/4 - 1/(4(1 + exp(R(-4x + 4y - t)/32))), v = 3/2 - u:
    a sharp planar front y = x + t/4 whose width shrinks as 1/R.
heatpeak_s{sigma}: u_t = k (u_xx + u_yy) + f, k = 0.01, manufactured u = exp(-|z - c(t)|^2 / sigma^2) with the centre
    c(t) = (0.5, 0.5) + 0.25 (cos 2 pi t, sin 2 pi t): a Gaussian peak moving on a circle (a thin helical tube in
    space-time)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

ND_SETTINGS_PDE = {"burgers2d_R400": ("burgers2d", 400.0), "burgers2d_R1000": ("burgers2d", 1000.0),
                   "heatpeak_s0.05": ("heatpeak", 0.05)}


class MLPND(nn.Module):
    """tanh MLP on d inputs mapped to [-1, 1] (same initialisation as model.MLP)."""

    def __init__(self, lo, hi, out_dim=1, depth=4, width=128):
        super().__init__()
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32))
        layers, d = [], len(lo)
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, X):
        return self.net(2.0 * (X - self.lo) / (self.hi - self.lo) - 1.0)


def _d(u, X):
    return torch.autograd.grad(u.sum(), X, create_graph=True)[0]


class PDEND:
    lo = (0.0, 0.0, 0.0)
    hi = (1.0, 1.0, 1.0)
    out_dim = 1

    def exact(self, X):
        raise NotImplementedError

    def residual(self, model, X):
        raise NotImplementedError

    def boundary_points(self, n_ic, n_bc, gen, device):
        ic = torch.rand(n_ic, 3, generator=gen); ic[:, 2] = 0.0
        bc = torch.rand(n_bc, 3, generator=gen)
        face = torch.randint(0, 4, (n_bc,), generator=gen)
        bc[face == 0, 0] = 0.0; bc[face == 1, 0] = 1.0; bc[face == 2, 1] = 0.0; bc[face == 3, 1] = 1.0
        return ic.to(device), bc.to(device)

    def ic_bc_loss(self, model, n_ic, n_bc, gen, device):
        ic, bc = self.boundary_points(n_ic, n_bc, gen, device)
        l_ic = ((model(ic) - self.exact(ic)) ** 2).sum(-1).mean()
        l_bc = ((model(bc) - self.exact(bc)) ** 2).sum(-1).mean()
        return l_ic, l_bc

    def reference(self, n=(41, 41, 21)):
        g = [np.linspace(self.lo[k], self.hi[k], n[k]) for k in range(3)]
        X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        U = self.exact(torch.tensor(X, dtype=torch.float64)).numpy()
        return X, U


class Burgers2D(PDEND):
    out_dim = 2

    def __init__(self, R):
        self.R = float(R)

    def exact(self, X):
        x, y, t = X[:, 0], X[:, 1], X[:, 2]
        u = 0.75 - 0.25 * torch.sigmoid(-self.R * (-4 * x + 4 * y - t) / 32)     # 1/(1+e^z) = sigmoid(-z)
        return torch.stack([u, 1.5 - u], -1)

    def residual(self, model, X):
        X = X.requires_grad_(True)
        out = model(X)
        r2 = 0.0
        u, v = out[:, 0], out[:, 1]
        for w in (u, v):
            gw = _d(w, X)
            wx, wy, wt = gw[:, 0], gw[:, 1], gw[:, 2]
            wxx = _d(wx, X)[:, 0]
            wyy = _d(wy, X)[:, 1]
            r = wt + u * wx + v * wy - (wxx + wyy) / self.R
            r2 = r2 + r ** 2
        return r2


class HeatPeak(PDEND):
    k = 0.01

    def __init__(self, sigma):
        self.sigma = float(sigma)

    def _c(self, t, lib=torch):
        return 0.5 + 0.25 * lib.cos(2 * math.pi * t), 0.5 + 0.25 * lib.sin(2 * math.pi * t)

    def exact(self, X):
        x, y, t = X[:, 0], X[:, 1], X[:, 2]
        cx, cy = self._c(t)
        return torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / self.sigma ** 2)[:, None]

    def forcing(self, X):
        x, y, t = X[:, 0], X[:, 1], X[:, 2]
        cx, cy = self._c(t)
        dcx, dcy = -0.5 * math.pi * torch.sin(2 * math.pi * t), 0.5 * math.pi * torch.cos(2 * math.pi * t)
        s2 = self.sigma ** 2
        r2 = (x - cx) ** 2 + (y - cy) ** 2
        g = torch.exp(-r2 / s2)
        g_t = g * 2.0 / s2 * ((x - cx) * dcx + (y - cy) * dcy)
        lap = g * (4.0 * r2 / s2 ** 2 - 4.0 / s2)
        return g_t - self.k * lap

    def residual(self, model, X):
        X = X.requires_grad_(True)
        u = model(X)[:, 0]
        gu = _d(u, X)
        uxx = _d(gu[:, 0], X)[:, 0]
        uyy = _d(gu[:, 1], X)[:, 1]
        r = gu[:, 2] - self.k * (uxx + uyy) - self.forcing(X.detach())
        return r ** 2


def make_pde_nd(setting):
    kind, par = ND_SETTINGS_PDE[setting]
    return Burgers2D(par) if kind == "burgers2d" else HeatPeak(par)
