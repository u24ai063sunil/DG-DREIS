"""Reference solvers for the benchmarks without public data (complete_solution.docx Sec. 8)."""
from __future__ import annotations

import math
import os

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

from .pdes import VCMS_PARAMS, vcms_a, vcms_s, vcms_u0

X_EVAL = np.linspace(0.0, 1.0, 256)
T_EVAL = np.linspace(0.0, 1.0, 201)


def solve_burgers_cole_hopf(nu: float, x_eval=None, t_eval=None, n_quad: int | None = None, n_nodes: int = 20001):
    """Cole–Hopf exact solution for Burgers with u0 = −sin(πx) on [−1, 1], u(±1) = 0 (by odd symmetry).

    u(x, t) = −∫ sin(πy) K(x−y) ψ0(y) dy / ∫ K(x−y) ψ0(y) dy, with heat kernel K(d) = exp(−d²/(4νt)) and
    ψ0(y) = exp(−cos(πy)/(2πν)). Evaluated by the trapezoid rule in log-space (log-sum-exp) on a window
    x ± W wide enough that the kernel penalty at the edge exceeds the whole range of log ψ0 (1/(πν)) by 60.
    Gauss–Hermite quadrature is not used: for small ν the integrand's maximum lies far outside the Hermite
    nodes (at ν = 0.0025/π it gave errors up to 0.02 in u). Validated against the Raissi Burgers data
    (ν = 0.01/π) to ~1e-11. `n_quad` is accepted for backward compatibility and ignored.
    """
    if x_eval is None:
        x_eval = np.linspace(-1.0, 1.0, 256)
    if t_eval is None:
        t_eval = np.linspace(0.0, 1.0, 101)
    x_eval = np.asarray(x_eval, dtype=np.float64)
    t_eval = np.asarray(t_eval, dtype=np.float64)
    c = 1.0 / (2.0 * nu * math.pi)
    grid = np.linspace(-1.0, 1.0, n_nodes)
    U = np.empty((len(x_eval), len(t_eval)), dtype=np.float64)
    chunk = max(1, 4_000_000 // n_nodes)
    for j, t in enumerate(t_eval):
        if t <= 0.0:
            U[:, j] = -np.sin(math.pi * x_eval)
            continue
        a = 4.0 * nu * t
        W = math.sqrt(a * (2.0 * c + 60.0))
        for k in range(0, len(x_eval), chunk):
            xs = x_eval[k:k + chunk, None]
            y = xs + W * grid[None, :]
            lg = -((xs - y) ** 2) / a - c * np.cos(math.pi * y)
            w = np.exp(lg - lg.max(axis=1, keepdims=True))
            U[k:k + chunk, j] = -(w * np.sin(math.pi * y)).sum(axis=1) / w.sum(axis=1)
    return x_eval, t_eval, U


def solve_vcms(regime: str, n_nodes: int = 4001, x_eval=X_EVAL, t_eval=T_EVAL):
    """Finite-volume method of lines with face-evaluated a(x), BDF in time. Returns u[x, t]."""
    P = VCMS_PARAMS[regime]
    x = np.linspace(0.0, 1.0, n_nodes)
    h = x[1] - x[0]
    xi = x[1:-1]                                        # interior unknowns, u(0)=u(1)=0
    a_face = vcms_a(0.5 * (x[:-1] + x[1:]), P)         # a at i+1/2, length n-1
    aw, ae = a_face[:-1], a_face[1:]
    A = sp.diags([ae[:-1], -(aw + ae), aw[1:]], [1, 0, -1], format="csc") / h ** 2

    def rhs(t, u):
        return A @ u + vcms_s(xi, t, P)

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), vcms_u0(xi, P), method="BDF", t_eval=t_eval,
                    jac=A, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    U = np.zeros((n_nodes, len(t_eval)))
    U[1:-1] = sol.y
    return np.stack([np.interp(x_eval, x, U[:, k]) for k in range(len(t_eval))], axis=1)


def solve_allen_cahn_paper(n_modes: int = 512, dt: float = 1e-5, t_eval=T_EVAL):
    """ETDRK4 (Kassam-Trefethen) for u_t = 1e-4 u_xx + u - u^3 on [-1,1) periodic, u0 = x^2 cos(pi x)."""
    x = -1.0 + 2.0 * np.arange(n_modes) / n_modes
    k = np.pi * np.fft.fftfreq(n_modes, d=1.0 / n_modes)   # wavenumbers for period 2
    L = -1e-4 * k ** 2 + 1.0                                 # linear part: diffusion + u
    E, E2 = np.exp(dt * L), np.exp(dt * L / 2)
    M = 32
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * L[:, None] + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR ** 2)) / LR ** 3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR ** 3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR ** 2 + np.exp(LR) * (4 - LR)) / LR ** 3, axis=1))
    N = lambda vh: np.fft.fft(-np.real(np.fft.ifft(vh)) ** 3)
    v = np.fft.fft(x ** 2 * np.cos(np.pi * x))
    out = [np.real(np.fft.ifft(v))]
    steps = np.rint(np.diff(t_eval) / dt).astype(int)
    for n in steps:
        for _ in range(n):
            Nv = N(v); a = E2 * v + Q * Nv
            Na = N(a); b = E2 * v + Q * Na
            Nb = N(b); c = E2 * a + Q * (2 * Nb - Nv)
            Nc = N(c)
            v = E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3
        out.append(np.real(np.fft.ifft(v)))
    return x, np.asarray(t_eval), np.stack(out, axis=1)


def build_all(data_dir: str, check: bool = True, log=print) -> dict:
    """Generates vcms_fl.npz, vcms_sd.npz, ac_paper.npz. Returns convergence diagnostics."""
    os.makedirs(data_dir, exist_ok=True)
    report = {}
    for regime in ("vcms_fl", "vcms_sd"):
        u = solve_vcms(regime, 4001)
        if check:
            u2 = solve_vcms(regime, 2001)
            report[f"{regime}_rel_l2_2001_vs_4001"] = float(np.linalg.norm(u - u2) / np.linalg.norm(u))
        np.savez(os.path.join(data_dir, f"{regime}.npz"), x=X_EVAL, t=T_EVAL, u=u, **{f"param_{k}": v for k, v in VCMS_PARAMS[regime].items()})
        log(f"{regime}: saved, |u|max={np.abs(u).max():.4f}")
    x, t, u = solve_allen_cahn_paper()
    if check:
        _, _, u2 = solve_allen_cahn_paper(dt=2e-5)
        report["ac_paper_rel_l2_dt_halving"] = float(np.linalg.norm(u - u2) / np.linalg.norm(u))
    np.savez(os.path.join(data_dir, "ac_paper.npz"), x=x, t=t, u=u)
    log(f"ac_paper: saved, |u|max={np.abs(u).max():.4f}")
    return report
