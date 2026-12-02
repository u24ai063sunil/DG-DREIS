"""Oracle split study (professor's suggestion 1, 2 Dec 2026): on a frozen network, which cells would a split help most,
and how well do the scores the sampler can compute rank them?  CPU only; uses saved runs.

True benefit of splitting leaf c into children (MISER-style variance reduction). With the pointwise loss f = r^2 and a
per-cell density chosen optimally, the variance of the loss estimate is (sum_c A_c sqrt(mean_c f^2))^2 - I^2, so
splitting c lowers the first sum by   B_c = A_c sqrt(mean_c f^2) - sum_children A_ch sqrt(mean_ch f^2)  >= 0.
B is computed for the 2x2 split and for the halvings along x and along t, from `--dense` uniform points per leaf.

Scores compared with B_2x2 over leaves that can still split (depth < D_max):
  energy    the sampler's stored energy E (current rule: hottest first)
  E_dense   exact mean log(1 + r^2) in the leaf (the energy without probe noise)
  hetero    notebook-17 heterogeneity: max over axes of (highest / lowest of 4 strip means of log(1 + r^2))
  B_probe   B_2x2 estimated from as many probe points as the sampler collects between two grid events
  mass      A_c sqrt(mean_c f^2), the leaf's share of the variance term
Reported: Spearman correlation with B, and the share of the achievable benefit captured when the top q of leaves
by each score are split (1.0 = same as the oracle; 'random' = expected for a random choice).

Usage:  .venv/bin/python scripts/oracle_split.py final  [--seeds 2000-2014] [--exp C3q] [--setting burgers]
        .venv/bin/python scripts/oracle_split.py ckpt PATH_TO_ckpt.pt [PATH ...]
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from dreis_lab.model import MLP  # noqa: E402
from dreis_lab.pdes import make_pde  # noqa: E402

D_MAX, K_G, B_P, B_R, XI = 3, 500, 1500, 200, 0.3
torch.set_num_threads(4)


def residual_f(pde, model, x, t, bs=32768):
    out = []
    for i in range(0, len(x), bs):
        xx = torch.tensor(x[i:i + bs], dtype=torch.float32)
        tt = torch.tensor(t[i:i + bs], dtype=torch.float32)
        r2, _ = pde.residual(model, xx, tt)
        out.append(r2.detach().numpy().astype(np.float64))
    return np.concatenate(out)


def sel_prob(sig, rng, k=B_R, draws=2000):
    L = len(sig)
    if L <= k:
        return np.ones(L)
    cnt, ls = np.zeros(L), np.log(np.maximum(sig, 1e-300))
    for _ in range(draws):
        cnt[np.argpartition(-(ls + rng.gumbel(size=L)), k - 1)[:k]] += 1
    return np.maximum(cnt / draws, 0.5 / draws)


def benefits(f, ux, ut, A):
    """B for 2x2, x-halving, t-halving of one leaf, from points with unit coords (ux, ut) and loss values f."""
    def term(mask, a):
        return a * math.sqrt(np.mean(f[mask] ** 2)) if mask.any() else 0.0
    allm = np.ones(len(f), bool)
    base = term(allm, A)
    lx, lt = ux < 0.5, ut < 0.5
    b22 = base - sum(term(mx & mt, A / 4) for mx in (lx, ~lx) for mt in (lt, ~lt))
    bx = base - term(lx, A / 2) - term(~lx, A / 2)
    bt = base - term(lt, A / 2) - term(~lt, A / 2)
    return base, b22, bx, bt


def strips(s, ux, ut, nb=4):
    bx = np.clip((ux * nb).astype(int), 0, nb - 1)
    bt = np.clip((ut * nb).astype(int), 0, nb - 1)
    mx = np.array([s[bx == i].mean() if (bx == i).any() else np.nan for i in range(nb)])
    mt = np.array([s[bt == i].mean() if (bt == i).any() else np.nan for i in range(nb)])
    het = max(np.nanmax(m) / max(np.nanmin(m), 1e-12) for m in (mx, mt))
    V = np.array([np.nanvar(mx), np.nanvar(mt)])
    return het, V


def analyse(tag, pde, model, x0, x1, t0, t1, depth, n, E, p, dense, rng):
    L = len(x0)
    A = (x1 - x0) * (t1 - t0)
    w = A / A.sum()
    ux_all = rng.random((L, dense)); ut_all = rng.random((L, dense))
    X = (x0[:, None] + ux_all * (x1 - x0)[:, None]).ravel()
    T = (t0[:, None] + ut_all * (t1 - t0)[:, None]).ravel()
    F = residual_f(pde, model, X, T).reshape(L, dense)
    # probe budget per leaf between two grid events (allocation m ∝ p sqrt(n) over the selected leaves)
    P = sel_prob((1 - XI) * p + XI * w, rng)
    g = p * np.sqrt(np.maximum(n, 1))
    m_probe = np.minimum(np.maximum((K_G * B_P * P * g / np.sum(P * g)).round().astype(int), 0), 20000)
    # independent probe points (not the dense oracle points), as many as the sampler would collect per leaf
    pid = np.repeat(np.arange(L), m_probe)
    pux, put = rng.random(len(pid)), rng.random(len(pid))
    PF = residual_f(pde, model, x0[pid] + pux * (x1 - x0)[pid], t0[pid] + put * (t1 - t0)[pid])
    starts = np.concatenate([[0], np.cumsum(m_probe)])
    rows = []
    for c in range(L):
        f, ux, ut = F[c], ux_all[c], ut_all[c]
        mass, b22, bx, bt = benefits(f, ux, ut, A[c])
        s = np.log1p(f)
        het, V = strips(s, ux, ut)
        a_, b_ = starts[c], starts[c + 1]
        bp = benefits(PF[a_:b_], pux[a_:b_], put[a_:b_], A[c])[1] if b_ - a_ >= 8 else 0.0
        rows.append((b22, bx, bt, E[c], s.mean(), het, bp, mass, V[0], V[1]))
    R = np.array(rows)
    elig = depth < D_MAX
    B = R[elig, 0]
    names = ["energy", "E_dense", "hetero", "B_probe", "mass"]
    cols = [3, 4, 5, 6, 7]
    out = {"tag": tag, "leaves": L, "eligible": int(elig.sum()), "probes_median": int(np.median(m_probe[elig]))}
    for q in (0.1, 0.25):
        kq = max(1, int(round(q * elig.sum())))
        best = np.sort(B)[::-1][:kq].sum()
        out[f"random@{q}"] = kq / len(B) * B.sum() / best
        for nm, ci in zip(names, cols):
            sc = R[elig, ci]
            out[f"{nm}@{q}"] = B[np.argsort(-sc, kind="stable")[:kq]].sum() / best
    for nm, ci in zip(names, cols):
        out[f"rho_{nm}"] = stats.spearmanr(R[elig, ci], B).correlation
    # direction: oracle best shape by benefit per added cell vs our rule (V_d >= 0.25 max V, dense strips)
    hot = elig & (R[:, 0] >= np.quantile(B, 0.75))
    per = np.stack([R[hot, 0] / 3, R[hot, 1], R[hot, 2]], 1)          # 2x2 adds 3 cells, a halving adds 1
    oracle_shape = per.argmax(1)
    Vx, Vt = R[hot, 8], R[hot, 9]
    use_x, use_t = Vx >= 0.25 * np.maximum(Vx, Vt), Vt >= 0.25 * np.maximum(Vx, Vt)
    ours = np.where(use_x & use_t, 0, np.where(use_x, 1, 2))
    out["dir_agree"] = float(np.mean(ours == oracle_shape))
    out["dir_oracle_share"] = np.bincount(oracle_shape, minlength=3) / len(oracle_shape)
    out["gain_best_shape_vs_2x2"] = float(np.mean(per.max(1) / np.maximum(per[:, 0], 1e-300)))
    return out


def load_final(exp, setting, seed):
    d = os.path.join(ROOT, "results", "v2_all", exp, setting, f"seed{seed}")
    snaps = [f for f in os.listdir(d) if f.startswith("grid_step") and f.endswith(".npz")]
    last = max(snaps, key=lambda f: int(f[len("grid_step"):-4]))          # the snapshot at the final step
    z = np.load(os.path.join(d, last))
    pde = make_pde(setting)
    model = MLP(pde.lo, pde.hi, pde.out_dim)
    model.load_state_dict(torch.load(os.path.join(d, "model_final.pth"), map_location="cpu"))
    return pde, model, z["x0"], z["x1"], z["t0"], z["t1"], z["depth"], z["n"], z["E"], z["p"]


def load_ckpt(path, setting="burgers"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pde = make_pde(setting)
    model = MLP(pde.lo, pde.hi, pde.out_dim)
    model.load_state_dict(ck["model"])
    s = ck["sampler"]; gr = s["grid"]
    n = np.bincount(gr["leaf_of"], minlength=len(gr["x0"]))
    return ck["step"], (pde, model, gr["x0"], gr["x1"], gr["t0"], gr["t1"], gr["depth"], n, s["E"], s["p"])


def summarise(res):
    keys = ["energy", "E_dense", "hetero", "B_probe", "mass"]
    print(f"{'':10s} " + " ".join(f"{k:>8s}" for k in ["random"] + keys))
    for q in (0.1, 0.25):
        print(f"top {int(q * 100):2d}%    " + " ".join(f"{np.mean([r[f'{k}@{q}'] for r in res]):8.2f}"
                                                  for k in ["random"] + keys))
    print("Spearman   " + " " * 9 + " ".join(f"{np.mean([r[f'rho_{k}'] for r in res]):8.2f}" for k in keys))
    sh = np.mean([r["dir_oracle_share"] for r in res], 0)
    print(f"direction (top-25% benefit leaves): oracle best shape 2x2 {sh[0]:.0%}, x-halving {sh[1]:.0%}, "
          f"t-halving {sh[2]:.0%}; our rule agrees on {np.mean([r['dir_agree'] for r in res]):.0%}; best shape gives "
          f"{np.mean([r['gain_best_shape_vs_2x2'] for r in res]):.2f}x the benefit per added cell of 2x2")
    print(f"leaves {np.mean([r['leaves'] for r in res]):.0f}, eligible {np.mean([r['eligible'] for r in res]):.0f}, "
          f"median probes per eligible leaf between grid events {np.median([r['probes_median'] for r in res]):.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["final", "ckpt"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--exp", default="C3q")
    ap.add_argument("--setting", default="burgers")
    ap.add_argument("--seeds", default="2000-2014")
    ap.add_argument("--dense", type=int, default=4096)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = []
    if a.source == "final":
        lo, hi = map(int, a.seeds.split("-"))
        for sd in range(lo, hi + 1):
            try:
                args = load_final(a.exp, a.setting, sd)
            except FileNotFoundError:
                continue
            res.append(analyse(f"{a.exp}/{a.setting}/{sd}", *args, a.dense, rng))
            print(f"  seed {sd}: rho energy {res[-1]['rho_energy']:.2f}, B_probe {res[-1]['rho_B_probe']:.2f}", flush=True)
        print(f"== {a.exp}/{a.setting}, final network with the last grid snapshot, {len(res)} seeds")
        summarise(res)
    else:
        for pth in a.paths:
            step, args = load_ckpt(pth, a.setting)
            r = analyse(f"{pth}@{step}", *args, a.dense, rng)
            print(f"== checkpoint at step {step}: {os.path.basename(pth)}")
            summarise([r])
