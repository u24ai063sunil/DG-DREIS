"""Fig. 'cost of finding a grid' for the DG-DREIS paper (run from the project root).

Post hoc reanalysis of existing runs (no new runs; not covered by a rule fixed in advance).
(a) A DREIS user does not know the best grid. They train on k of the fixed grids and keep the run with the lowest
    held-out residual (no reference solution needed). A DG-DREIS user does the same over its starting grids.
    Wall time per run is the same for every grid size, so k runs = k units of GPU time. Errors are averaged
    (geometrically) over every subset of k grids and over seeds, and shown relative to the best fixed grid
    chosen with hindsight (which needs the reference solution).
(b) Burgers: error during training (geometric mean over seeds) for fixed DREIS on the coarse and the paper grid,
    and DG-DREIS from the coarse grid.
Writes paper_final/figures/fig_budget.pdf and prints the numbers quoted in the text.
"""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from dreis_lab.analysis import load_runs, robust

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "v2_all")
OUT = os.path.join(ROOT, "paper_final", "figures")
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
BLUE, RED, GREY = "#1f4e79", "#c0392b", "#7f8c8d"
runs = load_runs(RES)

# (setting, label, fixed grids, our starting grids, seeds with every run)
CASES = [("burgers", "Burgers", ["C1q", "C1", "E1", "E4", "F1"], ["C3q", "C3", "E3", "F3"], range(2000, 2010)),
         ("schrodinger", "Schrödinger", ["C1q", "C1", "E1", "E4"], ["C3q", "C3", "E3", "F3"], range(2000, 2005))]


def table(s, metric):
    t = {}
    for r in runs:
        if r["setting"] == s:
            v = robust(r, metric)
            if v:
                t.setdefault(r["exp_id"], {})[r["seed"]] = v
    return t


def search(L, V, grids, k, sd):
    """Log error of the run picked by held-out residual, averaged over all subsets of k grids."""
    return np.mean([np.log(L[min(sub, key=lambda e: V[e][sd])][sd]) for sub in itertools.combinations(grids, k)])


def ci(lr):
    n = len(lr); h = stats.t.ppf(0.975, n - 1) * lr.std(ddof=1) / np.sqrt(n)
    return np.exp(lr.mean()), np.exp(lr.mean() - h), np.exp(lr.mean() + h)


fig, (a, b) = plt.subplots(1, 2, figsize=(3.45, 1.95), gridspec_kw=dict(width_ratios=[1, 1.05]))
for (s, lab, fixed, ours, seeds), col in zip(CASES, (BLUE, RED)):
    L, V = table(s, "l2re"), table(s, "val_residual")
    sd = [k for k in seeds if all(k in L.get(e, {}) and k in V.get(e, {}) for e in fixed + ours)]
    best = np.array([np.log(min(L[e][k] for e in fixed)) for k in sd])   # hindsight-best fixed grid per seed
    hit = np.mean([min(fixed, key=lambda e: V[e][k]) == min(fixed, key=lambda e: L[e][k]) for k in sd])
    print(f"== {lab}: {len(sd)} seeds; the residual picks the truly best fixed grid on {hit:.0%} of seeds")
    kk = np.arange(1, len(fixed) + 1)
    dre = np.array([[search(L, V, fixed, k, x) for x in sd] for k in kk])
    our = np.array([[search(L, V, ours, min(k, len(ours)), x) for x in sd] for k in kk])
    for k, d, o in zip(kk, dre, our):
        r, lo, hi = ci(d - o)
        print(f" k={k}: DREIS search {np.exp(d.mean()):.3e}  ours {np.exp(o.mean()):.3e}  DREIS/ours {r:.2f} "
              f"[{lo:.2f}, {hi:.2f}] ours better {(d > o).sum()}/{len(sd)}  rel. to hindsight best: "
              f"DREIS {np.exp((d - best).mean()):.3f} ours {np.exp((o - best).mean()):.3f}")
    c3 = np.array([np.log(L["C3q"][x]) for x in sd])
    # how many DREIS runs does one run of ours from the coarse start match? (linear interpolation in k, log error)
    g = np.exp((dre - best).mean(1)); t1 = np.exp((c3 - best).mean())
    j = np.nonzero(g <= t1)[0]
    match = (kk[j[0] - 1] + (np.log(g[j[0] - 1]) - np.log(t1)) / (np.log(g[j[0] - 1]) - np.log(g[j[0]]))
             if len(j) and j[0] > 0 else (1.0 if len(j) else np.inf))
    print(f" ours from the coarse start, one run: {np.exp(c3.mean()):.3e} (rel. {t1:.3f}); "
          f"a DREIS search needs about {match:.1f} runs to match it")
    a.plot(kk, np.exp((dre - best).mean(1)), "-o", color=col, ms=2.8, lw=0.9)
    a.plot(kk[:len(ours)], np.exp((our - best).mean(1))[:len(ours)], "--s", color=col, ms=2.6, lw=0.9, mfc="white")
    a.annotate(lab, (kk[-1], np.exp((dre - best).mean(1))[-1]), xytext=(0, 5), textcoords="offset points",
               fontsize=5.8, color=col, ha="center")
a.axhline(1, color=GREY, lw=0.6, ls=":")
a.set_xticks(range(1, 6)); a.set_xlabel("GPU time (runs)")
a.set_ylabel("error / best fixed grid\n(chosen with hindsight)", fontsize=6.3, labelpad=1)
from matplotlib.lines import Line2D
a.legend([Line2D([], [], color="k", ls="-", marker="o", ms=2.6, lw=0.9),
          Line2D([], [], color="k", ls="--", marker="s", ms=2.4, lw=0.9, mfc="white")],
         ["DREIS, grid search", "ours"], fontsize=5.6, frameon=False, loc="upper right", handlelength=2.2)
a.set_ylim(0.9, 1.55); a.set_xlim(0.7, 5.5)
a.set_title("(a) cost of finding a grid", fontsize=7)

# (b) error during training, Burgers, all 15 seeds
seeds = range(2000, 2015)
for e, lab_, col, ls in (("C1q", r"fixed $6\times6$", BLUE, "--"), ("E1", r"fixed $25\times25$", BLUE, "-"),
                         ("C3q", r"ours, $6\times6$ start", RED, "-")):
    D = [pd.read_csv(os.path.join(RES, e, "burgers", f"seed{k}", "log.csv")) for k in seeds]
    step = D[0]["step"].values
    curve = np.exp(np.mean([np.log(d["l2re"].values) for d in D], axis=0))
    b.plot(step / 1e3, curve * 1e3, ls, color=col, lw=0.9, label=lab_)
b.set_yscale("log"); b.set_ylim(2.5, 300); b.set_xlim(0, 40)
b.set_yticks([3, 10, 30, 100]); b.set_yticklabels(["3", "10", "30", "100"]); b.minorticks_off()
b.set_xlabel("training step (k)"); b.set_ylabel(r"L2RE ($\times10^{-3}$)")
b.legend(fontsize=5.6, frameon=False, loc="upper right", handlelength=1.8, borderaxespad=0.1)
b.set_title("(b) Burgers training", fontsize=7)
plt.tight_layout(pad=0.2, w_pad=0.6)
plt.savefig(os.path.join(OUT, "fig_budget.pdf"))
print("wrote fig_budget.pdf")
