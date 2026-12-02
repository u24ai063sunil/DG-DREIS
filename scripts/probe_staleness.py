"""How long do leaves wait between probes? (professor's suggestion 2, 2 Dec 2026). CPU only; uses saved grid snapshots.

Each refresh (every step, K = 1) probes B_R = 200 leaves, drawn without replacement (Gumbel-top-k) with weights
sigma = (1 - xi) p + xi * area, xi = 0.3. The selection probability of every leaf is estimated by Monte Carlo from the
snapshot's p and leaf areas; the expected gap between probes is 1 / probability. An unprobed leaf's energy moves 10%
(1 - beta_E) toward its neighbours' mean per refresh, so after about 10-20 unprobed refreshes it is mostly
neighbour-derived.

Usage: .venv/bin/python scripts/probe_staleness.py [--setting burgers] [--step 20000] [--exps C3q E1 E4 F1 F3 F3m]
"""
import argparse
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def sel_prob(sig, rng, k=200, draws=4000):
    L = len(sig)
    if L <= k:
        return np.ones(L)
    cnt, ls = np.zeros(L), np.log(np.maximum(sig, 1e-300))
    for _ in range(draws):
        cnt[np.argpartition(-(ls + rng.gumbel(size=L)), k - 1)[:k]] += 1
    return np.maximum(cnt / draws, 0.5 / draws)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="burgers")
    ap.add_argument("--step", type=int, default=20000)
    ap.add_argument("--seeds", default="2000-2004")
    ap.add_argument("--exps", nargs="+", default=["C3q", "E1", "E4", "F1", "F3", "F3m"])
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    rng = np.random.default_rng(0)
    print("exp    leaves | median gap (steps) | leaves with gap >10 / >100 / >1000 | sampling mass in leaves with gap >10 / >100")
    for e in a.exps:
        rows = []
        for sd in range(lo, hi + 1):
            f = os.path.join(ROOT, "results", "v2_all", e, a.setting, f"seed{sd}", f"grid_step{a.step}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            w = (z["x1"] - z["x0"]) * (z["t1"] - z["t0"]); w = w / w.sum(); p = z["p"]
            gap = 1 / sel_prob(0.7 * p + 0.3 * w, rng)
            rows.append([len(p), np.median(gap), *(np.mean(gap > t) for t in (10, 100, 1000)),
                         *(p[gap > t].sum() for t in (10, 100))])
        if rows:
            r = np.mean(rows, 0)
            print(f"{e:5s} {r[0]:7.0f} | {r[1]:18.1f} | {r[2]:6.0%} / {r[3]:4.0%} / {r[4]:4.0%}"
                  f"           | {r[5]:6.0%} / {r[6]:4.0%}   ({len(rows)} seeds)")
