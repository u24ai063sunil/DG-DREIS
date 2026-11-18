"""Vector figures for the DG-DREIS paper, computed from results/v2_all (run from the project root).

Writes paper_final/figures/{fig_measure,fig_gridsens,fig_grids,fig_ablation}.pdf
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from scipy import stats

from dreis_lab.analysis import load_runs, robust

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "paper_final", "figures")
RES = os.path.join(ROOT, "results", "v2_all")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
W = 3.45                                     # IEEE column width (in)
BLUE, RED, GREEN, GREY = "#1f4e79", "#c0392b", "#1e8449", "#7f8c8d"
runs = load_runs(RES)


def vals(e, s, seeds=None):
    return {r["seed"]: robust(r) for r in runs if r["exp_id"] == e and r["setting"] == s and robust(r)
            and (seeds is None or r["seed"] in seeds)}


def gm_ci(v):
    lv = np.log(list(v)); n = len(lv); m = lv.mean()
    h = stats.t.ppf(0.975, n - 1) * lv.std(ddof=1) / np.sqrt(n) if n > 1 else 0
    return np.exp(m), np.exp(m - h), np.exp(m + h)


def paired(a, b, s, seeds=None):
    va, vb = vals(a, s, seeds), vals(b, s, seeds)
    k = sorted(set(va) & set(vb)); lr = np.log([vb[i] / va[i] for i in k]); n = len(lr)
    h = stats.t.ppf(0.975, n - 1) * lr.std(ddof=1) / np.sqrt(n)
    return np.exp(lr.mean()), np.exp(lr.mean() - h), np.exp(lr.mean() + h), int((lr > 0).sum()), n


# ---- Fig. 1: measure consistency ------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(W, 1.25))
titles = ["before split", "per-cell weight (paper Eq. 5)", "area weight (ours)"]
for k, a in enumerate(ax):
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal"); a.axis("off"); a.set_title(titles[k], fontsize=7)
    for i in range(2):
        for j in range(2):
            if k > 0 and (i, j) == (0, 1):
                for ii in range(2):
                    for jj in range(2):
                        a.add_patch(Rectangle((ii / 4, 0.5 + jj / 4), 0.25, 0.25, fc="#f5b7b1" if k == 1 else "#d5f5e3", ec="k", lw=0.6))
                        a.text(ii / 4 + 0.125, 0.5 + jj / 4 + 0.125, "1/7" if k == 1 else "1/16", ha="center", va="center", fontsize=5.5)
            else:
                a.add_patch(Rectangle((i / 2, j / 2), 0.5, 0.5, fc="#fdebd0" if (k == 0 and (i, j) == (0, 1)) else "#f4f6f7", ec="k", lw=0.6))
                a.text(i / 2 + 0.25, j / 2 + 0.25, "1/4" if k != 1 else "1/7", ha="center", va="center", fontsize=6.5)
ax[1].text(0.5, -0.12, "split region: 4/7 = 57%", ha="center", fontsize=6.5, color=RED)
ax[2].text(0.5, -0.12, "split region: 1/4 = 25%", ha="center", fontsize=6.5, color=GREEN)
plt.tight_layout(pad=0.2); plt.savefig(os.path.join(OUT, "fig_measure.pdf")); plt.close()

# ---- Fig. 2: grid sensitivity ----------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(W, 1.75))
setups = {"burgers": ("Burgers", [("C1q", 36), ("C1", 144), ("E1", 625), ("E4", 2500), ("F1", 10000)],
                      [("C3q", 36), ("C3", 144), ("E3", 625), ("F3", 2500)]),
          "schrodinger": ("Schrödinger", [("C1q", 30), ("C1", 120), ("E1", 500), ("E4", 2000)],
                          [("C3q", 30), ("C3", 120), ("E3", 500), ("F3", 2000)])}
for a, (s, (name, fixed, ours)) in zip(ax, setups.items()):
    for lst, col, mk, lab, off in ((fixed, BLUE, "o", "fixed DREIS", 0.94), (ours, RED, "s", "DG-DREIS (ours)", 1.06)):
        xs, ys, lo, hi = [], [], [], []
        for e, c in lst:
            g, l, h = gm_ci(vals(e, s).values()); xs.append(c * off); ys.append(g * 1e3); lo.append(l * 1e3); hi.append(h * 1e3)
        ys, lo, hi = map(np.array, (ys, lo, hi))
        a.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=col, marker=mk, ms=3, lw=0.9, capsize=1.5, label=lab)
    paper = dict(fixed)["E1"]
    a.axvline(paper, color=GREY, ls=":", lw=0.7); a.text(paper * 1.12, a.get_ylim()[0] + 0.03 * (a.get_ylim()[1] - a.get_ylim()[0]), "paper grid", fontsize=5.5, color=GREY, va="bottom")
    a.set_xscale("log"); a.set_title(name, fontsize=7.5); a.set_xlabel("cells in starting grid")
ax[0].set_ylabel(r"L2RE ($\times 10^{-3}$)")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(pad=0.2, rect=(0, 0, 1, 0.9)); plt.savefig(os.path.join(OUT, "fig_gridsens.pdf")); plt.close()

# ---- Fig. 3: final grids, quadtree vs direction-adaptive (Burgers, seed 2000) ----------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(W, 1.55), sharey=True)
zs = [np.load(os.path.join(RES, e, "burgers", "seed2000", "grid_step40000.npz")) for e in ("C3q", "D3q")]
allE = np.concatenate([z["E"] for z in zs]); norm = LogNorm(vmin=max(allE.min(), 1e-4), vmax=allE.max())
cmap = plt.get_cmap("YlOrRd")
for a, z, t in zip(ax, zs, ("2×2 quadtree", "direction-adaptive")):
    for x0, x1, t0, t1, E in zip(z["x0"], z["x1"], z["t0"], z["t1"], z["E"]):
        a.add_patch(Rectangle((x0, t0), x1 - x0, t1 - t0, fc=cmap(norm(max(E, 1e-4))), ec="#555555", lw=0.12))
    a.set_xlim(-1, 1); a.set_ylim(0, 1); a.set_title(f"{t}: {len(z['E'])} cells", fontsize=7); a.set_xlabel("x", labelpad=1)
    a.set_xticks([-1, 0, 1]); a.set_yticks([0, 0.5, 1])
ax[0].set_ylabel("t", labelpad=1)
plt.tight_layout(pad=0.3, w_pad=1.0); plt.savefig(os.path.join(OUT, "fig_grids.pdf")); plt.close()

# ---- Fig. 4: ablation forest plot -----------------------------------------------------------------------------------
rows = [("A_lit", "per-cell weights (paper formula)"), ("A_b2t", "split along t only"), ("C1q", "no refinement (fixed 6×6)"),
        ("A_KG2000", "grid events every 2000 steps"), ("A_D2", "depth 2 instead of 3"), ("A_th3", r"$\theta_{split}=3$"),
        ("A_adj", "unweighted adjacency"), ("A_b9", "3×3 split"), ("A_th1.5", r"$\theta_{split}=1.5$"),
        ("A_KG100", "grid events every 100 steps"), ("A_cnt", "child mass by point count"), ("A_warm0", "no warm-up"),
        ("A_P1", "no persistence"), ("A_b2x", "split along x only"), ("A_skm", r"$\kappa$ sign flipped")]
fig, a = plt.subplots(figsize=(W, 2.35))
S10 = range(2010, 2015)
for i, (e, lab) in enumerate(rows):
    g, l, h, w, n = paired(e, "C3q", "burgers", S10)
    col = RED if h < 1 / 1.10 or (h < 1 and g < 0.9) else (GREEN if l > 1 else GREY)
    a.errorbar(g, i, xerr=[[g - l], [h - g]], fmt="o", color=col, ms=3, lw=0.9, capsize=1.5)
    a.text(1.27, i, f"{g:.2f} ({w}/{n})", va="center", fontsize=6)
a.axvline(1, color="k", lw=0.6); a.axvspan(1 / 1.1, 1.1, color="#eeeeee", zorder=0)
a.set_yticks(range(len(rows))); a.set_yticklabels([r[1] for r in rows], fontsize=6.3); a.invert_yaxis()
a.set_xlim(0.33, 1.25); a.set_xlabel("error ratio vs. full method (95% CI)", fontsize=6.8)
plt.tight_layout(pad=0.2); plt.savefig(os.path.join(OUT, "fig_ablation.pdf")); plt.close()
print("wrote", sorted(os.listdir(OUT)))

# ---- Fig. 5: inverse Burgers, nu error during Adam and L-BFGS -------------------------------------------------------
import csv
labels = {"I0": ("uniform", GREY, ":"), "I1": ("DREIS, paper grid", BLUE, "-"), "I1q": ("DREIS, 6×6", "#5dade2", "--"),
          "I3q": ("DG-DREIS, 6×6", RED, "-"), "ID3q": ("DG-DREIS dir.-adaptive", "#e67e22", "--")}
fig, ax = plt.subplots(1, 2, figsize=(W, 1.6), gridspec_kw={"width_ratios": [2.2, 1]}, sharey=True)
for e, (lab, col, ls) in labels.items():
    curves = []
    for sd in range(2000, 2005):
        rows = list(csv.DictReader(open(os.path.join(RES, e, "burgers", f"seed{sd}", "log.csv"))))
        curves.append([(int(r["step"]), float(r["param_err"])) for r in rows])
    steps = [s for s, _ in curves[0]]
    g = np.exp(np.mean([np.log([v for _, v in c]) for c in curves], axis=0))
    ax[0].plot(np.array(steps) / 1e3, g * 100, color=col, ls=ls, lw=1.0, label=lab)
    pol = []
    grid_it = np.arange(0, 5001, 250)
    for sd in range(2000, 2005):
        rows = list(csv.DictReader(open(os.path.join(RES, e + "L", "burgers", f"seed{sd}", "log.csv"))))
        it = np.array([int(r["lbfgs_iter"]) for r in rows]); v = np.array([float(r["param_err"]) for r in rows])
        pol.append([v[it <= i][-1] for i in grid_it])
    gp = np.exp(np.mean(np.log(pol), axis=0))
    ax[1].plot(grid_it / 1e3, gp * 100, color=col, ls=ls, lw=1.0)
ax[0].set_yscale("log"); ax[0].set_xlabel("Adam steps (k)"); ax[0].set_ylabel(r"$\nu$ error (%)")
ax[1].set_xlabel("L-BFGS iter. (k)"); ax[0].legend(fontsize=5.6, loc="lower left")
ax[0].set_title("Adam", fontsize=7); ax[1].set_title("after L-BFGS", fontsize=7)
plt.tight_layout(pad=0.2, w_pad=0.4); plt.savefig(os.path.join(OUT, "fig_inverse.pdf")); plt.close()
print("wrote fig_inverse.pdf")
