"""PDEs on (x, y, t) for notebook 27 (higher-dimensional test). Inputs are an (N, 3) tensor X = [x, y, t] on the
unit cube [0, 1]^3; Dirichlet data on the four side faces and the initial condition are taken from the exact solution.

burgers2d_R{R}: coupled 2-D viscous Burgers, u_t + u u_x + v u_y = (u_xx + u_yy)/R (same for v), with the classical
    exact solution (Fletcher 1983; Bahadir 2003) u = 3/4 - 1/(4(1 + exp(R(-4x + 4y - t)/32))), v = 3/2 - u:
    a sharp planar front y = x + t/4 whose width shrinks as 1/R.
shock3d_*: Burgers shock forming inside the domain (notebook 28), see Shock3D.
heatpeak_s{sigma}: u_t = k (u_xx + u_yy) + f, k = 0.01, manufactured u = exp(-|z - c(t)|^2 / sigma^2) with the centre
    c(t) = (0.5, 0.5) + 0.25 (cos 2 pi t, sin 2 pi t): a Gaussian peak moving on a circle (a thin helical tube in
    space-time)."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

ND_SETTINGS_PDE = {"burgers2d_R400": ("burgers2d", 400.0), "burgers2d_R1000": ("burgers2d", 1000.0),
                   "heatpeak_s0.05": ("heatpeak", 0.05),
                   # notebook 28 (review of 7 Dec): a shock that forms inside the domain from a smooth start
                   "shock3d_x": ("shock3d", ("x", 0.01 / math.pi)),
                   "shock3d_diag": ("shock3d", ("diag", 0.01 / math.pi)),
                   "shock3d_diag_sharp": ("shock3d", ("diag", 0.005 / math.pi))}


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

    def boundary_points(self, n_ic, n_bc, gen, device, return_face=False):
        """Initial points (t = lo_t) and points on the four side faces, drawn on the unit cube and mapped to the
        domain (identical draws to notebook 27 on [0, 1]^3). face: 0 x = lo, 1 x = hi, 2 y = lo, 3 y = hi."""
        ic = torch.rand(n_ic, 3, generator=gen); ic[:, 2] = 0.0
        bc = torch.rand(n_bc, 3, generator=gen)
        face = torch.randint(0, 4, (n_bc,), generator=gen)
        bc[face == 0, 0] = 0.0; bc[face == 1, 0] = 1.0; bc[face == 2, 1] = 0.0; bc[face == 3, 1] = 1.0
        lo, hi = torch.tensor(self.lo), torch.tensor(self.hi)
        ic, bc = lo + (hi - lo) * ic, lo + (hi - lo) * bc
        if return_face:
            return ic.to(device), bc.to(device), face.to(device)
        return ic.to(device), bc.to(device)

    def ic_bc_loss(self, model, n_ic, n_bc, gen, device):
        ic, bc = self.boundary_points(n_ic, n_bc, gen, device)
        l_ic = ((model(ic) - self.exact(ic)) ** 2).sum(-1).mean()
        l_bc = ((model(bc) - self.exact(bc)) ** 2).sum(-1).mean()
        return l_ic, l_bc

    def reference(self, n=(41, 41, 21)):
        """Exact solution on a tensor grid over the domain."""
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


_CH_TABLE: dict = {}
TABLE_SIZE = (4097, 101)                                   # (s nodes, t nodes); tests use a smaller table


def _cole_hopf_torch(nu1, s, t, n_nodes=20001):
    """Same quadrature as reference.solve_burgers_cole_hopf (log-sum-exp trapezoid on a window x +- W), in torch so it
    runs on the GPU when there is one (multi-threaded on CPU). s: (n,) in [-1, 1], t: (m,). Returns (n, m) float64."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s_t = torch.as_tensor(s, dtype=torch.float64, device=dev)
    c = 1.0 / (2.0 * nu1 * math.pi)
    grid = torch.linspace(-1.0, 1.0, n_nodes, dtype=torch.float64, device=dev)
    out = torch.empty(len(s_t), len(t), dtype=torch.float64, device=dev)
    chunk = max(1, 8_000_000 // n_nodes)
    for j, tj in enumerate(np.asarray(t, float)):
        if tj <= 0:
            out[:, j] = -torch.sin(math.pi * s_t)
            continue
        a = 4.0 * nu1 * tj
        W = math.sqrt(a * (2.0 * c + 60.0))
        for k in range(0, len(s_t), chunk):
            xs = s_t[k:k + chunk, None]
            y = xs + W * grid[None, :]
            lg = -((xs - y) ** 2) / a - c * torch.cos(math.pi * y)
            w = torch.exp(lg - lg.max(1, keepdim=True).values)
            out[k:k + chunk, j] = -(w * torch.sin(math.pi * y)).sum(1) / w.sum(1)
    return out.cpu().numpy()


def burgers_table(nu1, n_s=None, n_t=None):
    """Cole-Hopf solution w(s, t) of w_t + w w_s = nu1 w_ss, w(s, 0) = -sin(pi s), w(+-1, t) = 0 on an (s, t) table
    (cached in memory and, if DREIS_REF_CACHE is set, on disk). w is odd in s, so only s >= 0 is computed. Used only
    for the boundary data of the diagonal problem; the error metric uses exact values (Shock3D.reference)."""
    n_s, n_t = n_s or TABLE_SIZE[0], n_t or TABLE_SIZE[1]
    key = (round(nu1, 15), n_s, n_t)
    if key not in _CH_TABLE:
        import os
        path = None
        cache = os.environ.get("DREIS_REF_CACHE")
        if cache:
            path = os.path.join(cache, f"burgers_table_{nu1:.6e}_{n_s}_{n_t}.npz")
        if path and os.path.exists(path):
            z = np.load(path); S, T, W = z["s"], z["t"], z["w"]
        else:
            S, T = np.linspace(-1, 1, n_s), np.linspace(0, 1, n_t)
            half = n_s // 2
            Wp = _cole_hopf_torch(nu1, S[half:], T)                  # s >= 0
            W = np.concatenate([-Wp[:0:-1], Wp])                      # odd extension
            if path:
                os.makedirs(cache, exist_ok=True)
                tmp = f"{path}.{os.getpid()}.tmp.npz"                 # atomic: parallel workers may build it too
                np.savez(tmp, s=S, t=T, w=W); os.replace(tmp, path)
        _CH_TABLE[key] = (S, T, W)
    return _CH_TABLE[key]


class Shock3D(PDEND):
    """Burgers shock in (x, y, t) on [-1, 1]^2 x [0, 1] that forms inside the domain from a smooth start (notebook 28).

    "x":    u_t + u u_x = nu1 (u_xx + u_yy), u(x, y, 0) = -sin(pi x): the solution is the 1-D Burgers solution w(x, t)
            for every y (shock on the plane x = 0 from t ~ 0.3). Faces x = +-1: u = 0 (exact); faces y = +-1: u_y = 0
            (exact, and gives the network no shock data on the boundary).
    "diag": u_t + u (u_x + u_y) = 2 nu1 (u_xx + u_yy), u(x, y, 0) = -sin(pi (x + y) / 2): with s = (x + y) / 2,
            u = w(s, t) solves w_t + w w_s = nu1 w_ss, the same 1-D Burgers problem, so the shock lies on the oblique
            plane x + y = 0. Faces: Dirichlet data w((x + y) / 2, t) from a Cole-Hopf table (the shock meets the side
            faces only at two corners).
    With nu1 = 0.01/pi the shock is that of the standard Burgers benchmark; "diag_sharp" uses 0.005/pi."""
    lo = (-1.0, -1.0, 0.0)
    hi = (1.0, 1.0, 1.0)
    out_dim = 1

    def __init__(self, direction, nu1):
        assert direction in ("x", "diag")
        self.direction, self.nu1 = direction, float(nu1)
        self.ax, self.ay = (1.0, 0.0) if direction == "x" else (1.0, 1.0)
        self.nu = self.nu1 if direction == "x" else 2.0 * self.nu1

    def _s(self, X):
        return X[:, 0] if self.direction == "x" else 0.5 * (X[:, 0] + X[:, 1])

    def residual(self, model, X):
        X = X.requires_grad_(True)
        u = model(X)[:, 0]
        g = _d(u, X)
        uxx = _d(g[:, 0], X)[:, 0]
        uyy = _d(g[:, 1], X)[:, 1]
        r = g[:, 2] + u * (self.ax * g[:, 0] + self.ay * g[:, 1]) - self.nu * (uxx + uyy)
        return r ** 2

    def exact(self, X):
        """Exact u at arbitrary points: analytic at t = 0, else bilinear interpolation in the Cole-Hopf table."""
        s, t = self._s(X), X[:, 2]
        S, T, W = burgers_table(self.nu1)
        Wt = torch.as_tensor(W, dtype=X.dtype, device=X.device)
        fs = (s.clamp(-1, 1) + 1) / 2 * (len(S) - 1); ft = t.clamp(0, 1) * (len(T) - 1)
        i0 = fs.floor().long().clamp(0, len(S) - 2); j0 = ft.floor().long().clamp(0, len(T) - 2)
        a, b = fs - i0, ft - j0
        w = ((1 - a) * (1 - b) * Wt[i0, j0] + a * (1 - b) * Wt[i0 + 1, j0]
             + (1 - a) * b * Wt[i0, j0 + 1] + a * b * Wt[i0 + 1, j0 + 1])
        w = torch.where(t <= 0, -torch.sin(math.pi * s), w)
        return w[:, None]

    def ic_bc_loss(self, model, n_ic, n_bc, gen, device):
        ic, bc, face = self.boundary_points(n_ic, n_bc, gen, device, return_face=True)
        s_ic = self._s(ic)
        l_ic = ((model(ic)[:, 0] + torch.sin(math.pi * s_ic)) ** 2).mean()
        if self.direction == "diag":
            l_bc = ((model(bc) - self.exact(bc)) ** 2).sum(-1).mean()
            return l_ic, l_bc
        xf = face <= 1                                        # x = +-1: u = 0
        e_x = model(bc[xf])[:, 0] ** 2
        yb = bc[~xf].clone().requires_grad_(True)             # y = +-1: u_y = 0
        e_y = _d(model(yb)[:, 0], yb)[:, 1] ** 2
        return l_ic, torch.cat([e_x, e_y]).mean()

    def reference(self, n=(129, 129, 26)):
        """Exact Cole-Hopf values (no interpolation) on a 129 x 129 x 26 grid."""
        from .reference import solve_burgers_cole_hopf
        g = [np.linspace(self.lo[k], self.hi[k], n[k]) for k in range(3)]
        X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        s = X[:, 0] if self.direction == "x" else 0.5 * (X[:, 0] + X[:, 1])
        us, inv = np.unique(np.round(s, 12), return_inverse=True)
        _, tt, W = solve_burgers_cole_hopf(self.nu1, x_eval=us, t_eval=g[2])
        it = np.rint(X[:, 2] * (n[2] - 1)).astype(int)
        return X, W[inv.ravel(), it][:, None]


def make_pde_nd(setting):
    kind, par = ND_SETTINGS_PDE[setting]
    if kind == "shock3d":
        return Shock3D(*par)
    return Burgers2D(par) if kind == "burgers2d" else HeatPeak(par)
