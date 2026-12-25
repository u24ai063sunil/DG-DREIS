"""Numbers of the table "Tree-DREIS vs fine fixed grids" (Section 6.3; professor's comments of 25 Dec 2026).

For Burgers (seeds 2000-2009) and Schroedinger (seeds 2000-2004), the seeds on which all compared methods ran:
  accuracy   geometric-mean robust L2RE; paired ratio Tree-DREIS vs the method (>1 = Tree-DREIS better), 95% t-interval
             on the log-ratios, wins of Tree-DREIS
  cost       final number of cells; pool points per cell; residual evaluations (training batch and probes);
             median training clock on the Kaggle T4 GPUs (shared machines, so only indicative)
  sampling   from the grids saved at step 20,000: share of the samples on the shock strip |x| <= 0.05 (Burgers; 5% of
             the domain); effective sample size of the importance weights with tau = 1, ESS/B = 1 / sum_r a_r^2 / p_r;
             median expected wait between two probes of a cell and the share of samples in cells that wait > 10 steps
CPU profiles (one run each, Burgers seed 2000, 40k steps, 4 threads) are read from paper_final/scripts/profile/.

Usage: .venv/bin/python -I paper_journal/scripts/fine_grid_table.py   (from the repository root)
"""
import csv
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "v2_all")
N_POOL = 131_072
NAMES = {"C3q": "Tree-DREIS from 6x6", "E1": "DREIS 25x25 (tuned)", "E4": "DREIS 50x50", "F1": "DREIS 100x100"}
SETS = {"burgers": (["C3q", "E1", "E4", "F1"], range(2000, 2010)),
        "schrodinger": (["C3q", "E1", "E4"], range(2000, 2005))}


def ci(r):
    lr = np.log(r)
    n, m = len(lr), lr.mean()
    h = stats.t.ppf(0.975, n - 1) * lr.std(ddof=1) / np.sqrt(n)
    return np.exp(m), np.exp(m - h), np.exp(m + h), int((r > 1).sum()), n


def sel_prob(sig, rng, k=200, draws=4000):
    """Probability that a leaf is among the B_R = 200 probed leaves (Gumbel-top-k, as in scripts/probe_staleness.py)."""
    if len(sig) <= k:
        return np.ones(len(sig))
    cnt, ls = np.zeros(len(sig)), np.log(np.maximum(sig, 1e-300))
    for _ in range(draws):
        cnt[np.argpartition(-(ls + rng.gumbel(size=len(sig))), k - 1)[:k]] += 1
    return np.maximum(cnt / draws, 0.5 / draws)


def grid_metrics(e, setting, seed, rng):
    z = np.load(os.path.join(RES, e, setting, f"seed{seed}", "grid_step20000.npz"))
    a = (z["x1"] - z["x0"]) * (z["t1"] - z["t0"])
    a = a / a.sum()
    p = z["p"] / z["p"].sum()
    gap = 1 / sel_prob(0.7 * p + 0.3 * a, rng)
    out = dict(ess=1 / np.sum(a ** 2 / p), wait=np.median(gap), stale=p[gap > 10].sum())
    if setting == "burgers":
        ov = np.clip(np.minimum(z["x1"], 0.05) - np.maximum(z["x0"], -0.05), 0, None) / (z["x1"] - z["x0"])
        out["shock"] = (p * ov).sum()
    return out


if __name__ == "__main__":
    runs = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "data", "runs_all.csv"))):
        runs[(r["setting"], r["exp_id"], int(r["seed"]))] = r
    rng = np.random.default_rng(0)
    for setting, (exps, seeds) in SETS.items():
        print(f"\n{setting}, seeds {seeds[0]}-{seeds[-1]}")
        print(f"{'method':22s} {'cells':>6s} {'pts/cell':>8s} {'L2RE':>8s} {'Tree vs method':>26s} {'T4 clock':>9s}"
              f" {'resid (M)':>11s} {'shock':>6s} {'ESS/B':>6s} {'wait':>5s} {'stale':>6s}")
        for e in exps:
            rr = [runs[(setting, e, s)] for s in seeds]
            err = np.array([float(r["l2re"]) for r in rr])
            cells = np.median([float(r["leaf_count"]) for r in rr])
            clock = np.median([float(r["wall_clock_s"]) for r in rr])
            res = (float(rr[0]["train_evals"]) / 1e6, float(rr[0]["probe_evals"]) / 1e6)
            ratio = "" if e == "C3q" else "%.2f [%.2f, %.2f] %d/%d" % ci(
                np.array([float(runs[(setting, e, s)]["l2re"]) / float(runs[(setting, "C3q", s)]["l2re"]) for s in seeds]))
            g = [grid_metrics(e, setting, s, rng) for s in seeds]
            gm = {k: np.mean([x[k] for x in g]) for k in g[0]}
            print(f"{NAMES[e]:22s} {cells:6.0f} {N_POOL / cells:8.0f} {np.exp(np.log(err).mean()):8.5f} {ratio:>26s} {clock:9.0f}"
                  f" {res[0]:5.1f}+{res[1]:4.1f} {gm.get('shock', float('nan')):6.0%} {gm['ess']:6.2f} {gm['wait']:5.1f}"
                  f" {gm['stale']:6.0%}")
    for tag, label in (("", "40k steps"), ("_5k", "5,000 steps")):
      print(f"\nCPU profiles (Burgers, seed 2000, {label}, 4 threads; shares of the clock are comparable, seconds are not)")
      for e in ["C3q", "E1", "E4", "F1"]:
        f = os.path.join(ROOT, "paper_final", "scripts", "profile", f"{e}_burgers_2000{tag}.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        s, c = d["seconds"], d["seconds"]["training_clock"]
        print(f"{NAMES[e]:22s} clock {c:6.0f} s | probing {s['probing'] / c:5.1%} | probe bookkeeping"
              f" {s['probing_bookkeeping'] / c:5.1%} | batch draw {s['batch_sampling'] / c:5.2%}"
              f" | grid events {s['grid_events']:5.2f} s | memory {d['peak_memory_mb']:4.0f} MB")
