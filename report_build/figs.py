"""Report figures, regenerated from the saved runs -> report_build/fig/*.png."""
import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report_build", "fig")
os.chdir(ROOT)
D = json.load(open("report_build/metrics.json"))
R = "results/v2_all"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
NAMES = {"allen_cahn": "Allen-Cahn", "burgers": "Burgers", "kdv": "KdV", "schrodinger": "Schrodinger", "vcms_fl": "VCMS-FL", "vcms_sd": "VCMS-SD"}
PATH = {"vcms_fl": (0.12, 0.85), "vcms_sd": (0.18, 0.58)}


def last(e, s, sd=2000):
    fs = sorted(glob.glob(f"{R}/{e}/{s}/seed{sd}/grid_step*.npz"), key=lambda p: int(p.split("step")[1][:-4]))
    return np.load(fs[-1])


def draw(ax, z, edges=False, title=""):
    E = np.log10(z["E"])
    pc = PatchCollection([Rectangle((a, c), b - a, d - c) for a, b, c, d in zip(z["x0"], z["x1"], z["t0"], z["t1"])], cmap="magma",
                         norm=plt.Normalize(np.percentile(E, 5), E.max()), edgecolor=(1, 1, 1, .3) if edges else "none", lw=.3)
    pc.set_array(E)
    ax.add_collection(pc)
    ax.set_xlim(z["x0"].min(), z["x1"].max()); ax.set_ylim(z["t0"].min(), z["t1"].max())
    ax.set_title(title, fontsize=8.5); ax.set_xlabel("x"); ax.set_ylabel("t")


def path(ax, s):
    x0, v = PATH[s]
    tt = np.linspace(0, 1, 20)
    ax.plot(x0 + v * tt, tt, "c--", lw=.8)


# 1 energy fields of the paper method
fig, ax = plt.subplots(1, 6, figsize=(15, 2.9), dpi=170)
for j, s in enumerate(NAMES):
    draw(ax[j], last("E1", s), title=NAMES[s])
    if s in PATH:
        path(ax[j], s)
plt.tight_layout(); plt.savefig(f"{OUT}/energy.png"); plt.close()

# 2 grid sensitivity (Burgers, 10 seeds, notebook 10)
g = D["gridsens"]
pos = {"6x6": 0, "12x12": 1, "25x25": 2, "50x50": 3, "100x100": 4}
key = lambda r: pos[[k for k in pos if r["grid"].split(" ")[-1] == k or r["grid"].startswith(k)][0]]
fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=170)
for meth, mk, col, dx, lab in [("Fixed DREIS", "o-", "#7a7a7a", -.08, "Fixed DREIS (paper method), this grid"),
                               ("Ours (dynamic)", "s-", "#c0392b", .0, "Ours (dynamic grid), starting from this grid"),
                               ("Ours + merging", "D", "#2e86c1", .08, "Ours + merging, starting from this grid")]:
    rr = sorted([r for r in g if r["method"] == meth], key=key)
    ax.errorbar([key(r) + dx for r in rr], [r["mean"] for r in rr], yerr=[r["sd"] for r in rr], fmt=mk, color=col, capsize=3, label=lab, ms=4.5)
best = [r for r in g if r["exp"] == "E1"][0]["mean"]
ax.axhspan(best, best * 1.10, color="#1f6f43", alpha=.08, lw=0, label="within 10% of the paper grid")
ax.set_xticks(range(5)); ax.set_xticklabels(["6x6\n(36 cells)", "12x12\n(144)", "25x25\n(625, paper)", "50x50\n(2,500)", "100x100\n(10,000)"])
ax.set_ylabel("Burgers L2RE (mean +- sd, 10 seeds)"); ax.set_ylim(0, 0.0105); ax.legend(frameon=False, fontsize=7.5, loc="upper right")
plt.tight_layout(); plt.savefig(f"{OUT}/gridsens.png"); plt.close()

# 2b ablation forest plot (notebook 11, vs C3q, seeds 2010-2014)
ab = D["nb11"]
order = [("A_lit", "paper formulas (no area weighting)"), ("A_cnt", "child mass by point count"), ("A_adj", "plain neighbour mean"),
         ("A_P1", "no split persistence"), ("A_warm0", "no warm-up"), ("A_D2", "one level less depth"), ("A_Lfree", "no cell cap"),
         ("A_th1.5", "split threshold 1.5"), ("A_th3", "split threshold 3"), ("A_KG100", "grid decision every 100 steps"),
         ("A_KG2000", "grid decision every 2,000 steps"), ("A_skm", "neighbour-softmax sign -1"),
         ("A_b2x", "2 children, along x"), ("A_b2t", "2 children, along t"), ("A_b9", "9 children (3x3)"), ("C1q", "fixed 6x6 grid (no refinement)")]
fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=170)
for i, (e, lab_) in enumerate(order):
    r = ab[e]
    col = "#c0392b" if (1 / r["ratio"] > 1.10 and r["npair"] - r["wins"] >= 4) else ("#1f6f43" if r["ratio"] > 1.10 and r["wins"] >= 4 else "#555555")
    ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=2); ax.plot(r["ratio"], i, "o", color=col, ms=4)
    ax.text(1.42, i, f"{r['ratio']:.2f} ({r['wins']}/{r['npair']})   {int(round(r['leaves']))} cells", va="center", fontsize=7.5)
for y in (6.5, 11.5, 14.5):
    ax.axhline(y, color="#bbbbbb", lw=.6)
ax.axvline(1, color="k", lw=.8); ax.axvspan(1 / 1.10, 1.10, color="#999999", alpha=.08)
ax.set_xlim(0.33, 1.9); ax.set_yticks(range(len(order))); ax.set_yticklabels([l for _, l in order], fontsize=7.5); ax.invert_yaxis()
ax.set_xlabel("ratio vs our method C3q (>1 = variant better), 95% CI; grey band = within 10%")
plt.tight_layout(); plt.savefig(f"{OUT}/ablation.png"); plt.close()

# 2c split shapes (notebook 11, seed 2010)
fig, ax = plt.subplots(1, 4, figsize=(15, 3.5), dpi=170)
for j, (e, t) in enumerate([("C3q", "4 children (ours)"), ("A_b2x", "2 children along x"), ("A_b2t", "2 children along t"), ("A_lit", "4 children, paper formulas")]):
    z = last(e, "burgers", 2010)
    draw(ax[j], z, True, f"{t}: {len(z['E'])} cells, error ratio {ab[e]['ratio']:.2f}")
plt.tight_layout(); plt.savefig(f"{OUT}/splitshapes.png"); plt.close()

# 2d direction-adaptive splitting (notebook 12): final grids seed 2000 + split shapes over time
n12 = D["nb12"]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6), dpi=170, gridspec_kw={"width_ratios": [1, 1, 0.75]})
for j, (e, t) in enumerate([("C3q", "Quadtree 2x2 from 6x6 (C3q)"), ("D3q", "Direction-adaptive from 6x6 (D3q)")]):
    z = last(e, "burgers")
    draw(ax[j], z, True, f"Burgers seed 2000, {t}: {len(z['E'])} cells")
bars = [("Burgers\nto step 10k", n12["burgers"]["shapes10k"]), ("Burgers\nwhole run", n12["burgers"]["shapes"]["D3q"]),
        ("Schrodinger\nto step 10k", n12["schrodinger"]["shapes10k"]), ("Schrodinger\nwhole run", n12["schrodinger"]["shapes"]["D3q"])]
bot = np.zeros(len(bars))
for k, (lab_, col) in enumerate([("x only", "#c0392b"), ("t only", "#2e86c1"), ("both (2x2)", "#7a7a7a")]):
    v = np.array([b[1][k] for b in bars]) * 100
    ax[2].bar(range(len(bars)), v, bottom=bot, color=col, label=lab_, width=.6)
    for i, (y, h) in enumerate(zip(bot, v)):
        if h > 7:
            ax[2].text(i, y + h / 2, f"{h:.0f}%", ha="center", va="center", fontsize=7.5, color="white")
    bot += v
ax[2].set_xticks(range(len(bars))); ax[2].set_xticklabels([b[0] for b in bars], fontsize=7.5)
ax[2].set_ylabel("share of splits, D3q (%)"); ax[2].set_ylim(0, 100); ax[2].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=3)
ax[2].set_title("Split direction chosen per cell", fontsize=8.5)
plt.tight_layout(); plt.savefig(f"{OUT}/direction.png"); plt.close()

# notebook 14: inverse Burgers, learned nu and u error vs step (geometric mean over seeds 2000-2004)
import csv  # noqa: E402
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
LAB = {"I0": "uniform", "I1": "fixed DREIS 25x25", "I1q": "fixed DREIS 6x6", "I3q": "ours from 6x6", "ID3q": "ours dir.-adaptive"}
COL = {"I0": "#9e9e9e", "I1": "#1f77b4", "I1q": "#ff7f0e", "I3q": "#2ca02c", "ID3q": "#9467bd"}
for e in LAB:
    logs = [list(csv.DictReader(open(f))) for f in sorted(glob.glob(f"{R}/{e}/burgers/seed*/log.csv"))]
    st = np.array([int(r["step"]) for r in logs[0]])
    for ax, k in zip(axs, ("nu", "l2re")):
        v = np.exp(np.mean([np.log([float(r[k]) for r in L]) for L in logs], axis=0))
        ax.plot(st / 1000, v, color=COL[e], lw=1.2, label=LAB[e])
    # notebook 14b: L-BFGS phase (x = 40k + L-BFGS iterations); a run that stopped early keeps its last value
    pl = [list(csv.DictReader(open(f))) for f in sorted(glob.glob(f"{R}/{e}L/burgers/seed*/log.csv"))]
    if pl:
        n = max(len(L) for L in pl)
        st2 = np.array([int(r["step"]) for r in max(pl, key=len)])
        for ax, k in zip(axs, ("nu", "l2re")):
            M = np.array([[float(L[min(i, len(L) - 1)][k]) for i in range(n)] for L in pl])
            ax.plot(st2 / 1000, np.exp(np.log(M).mean(0)), color=COL[e], lw=1.2)
for ax in axs:
    ax.axvspan(40, 45, color="#f3f3f3", zorder=0)
    ax.text(42.5, 0.97, "L-BFGS", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
axs[0].axhline(D["nb14"]["nu_true"], color="k", ls="--", lw=.8, label="true nu")
axs[0].set_yscale("log"); axs[0].set_xlabel("step (thousands)"); axs[0].set_ylabel("learned nu")
axs[1].set_yscale("log"); axs[1].set_xlabel("step (thousands)"); axs[1].set_ylabel("u L2RE")
axs[0].legend(fontsize=6.5, frameon=False)
plt.tight_layout(); plt.savefig(f"{OUT}/inverse.png"); plt.close()

# 3 forest plot vs paper DREIS (Burgers, 10 seeds)
lab = {"M1": "M1   fixed, all regions probed", "C3q": "C3q  ours from 6x6", "C3c": "C3c  ours 6x6 + full coverage", "E4": "E4   fixed, 2x finer grid",
       "C1q": "C1q  fixed, 6x6 grid", "E1R": "E1R  fixed + probe reuse", "M1R": "M1R  full coverage + reuse", "C3cR": "C3cR ours + coverage + reuse"}
fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=170)
for i, e in enumerate(lab):
    r = D["nb09"][e]
    col = "#1f6f43" if r["ratio"] > 1.10 and r["wins"] >= 8 else ("#c0392b" if r["hi"] < 1 else "#555555")
    ax.plot([r["lo"], r["hi"]], [i, i], color=col, lw=2); ax.plot(r["ratio"], i, "o", color=col)
    ax.text(4.2, i, f"{r['ratio']:.2f}  ({r['wins']}/{r['npair']})", va="center", fontsize=8)
ax.axvline(1, color="k", lw=.8); ax.axvspan(1.10, 4, color="#1f6f43", alpha=.07)
ax.set_xscale("log"); ax.set_xlim(0.1, 9); ax.set_yticks(range(len(lab))); ax.set_yticklabels(list(lab.values()), fontsize=8); ax.invert_yaxis()
ax.set_xticks([0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("ratio vs paper DREIS E1 (>1 = better), 95% CI")
plt.tight_layout(); plt.savefig(f"{OUT}/forest.png"); plt.close()

# 4 refinement grids
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), dpi=170)
draw(ax[0], last("C1q", "burgers"), True, "Burgers, fixed 6x6 (C1q): 36 cells")
z = last("C3q", "burgers"); draw(ax[1], z, True, f"Burgers, ours from 6x6 (C3q): {len(z['E'])} leaves, depth {z['depth'].max()}")
z = last("E3", "vcms_sd"); draw(ax[2], z, True, f"VCMS-SD, ours from paper grid (E3): {len(z['E'])} leaves"); path(ax[2], "vcms_sd")
plt.tight_layout(); plt.savefig(f"{OUT}/grids.png"); plt.close()

# 5 Burgers error fields
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), dpi=170)
for j, (e, t) in enumerate([("C1q", "Fixed 6x6 (C1q)"), ("E1", "Fixed 25x25, paper (E1)"), ("C3q", "Ours from 6x6 (C3q)")]):
    p = np.load(f"{R}/{e}/burgers/seed2000/pred_final.npz")
    err = np.sqrt(((p["pred"] - p["ref"]) ** 2).sum(-1))
    nx = len(np.unique(p["x"]))
    im = ax[j].pcolormesh(p["x"].reshape(nx, -1), p["t"].reshape(nx, -1), err.reshape(nx, -1), cmap="viridis", vmax=0.015, shading="auto")
    l2 = np.linalg.norm(err) / np.linalg.norm(np.sqrt((p["ref"] ** 2).sum(-1)))
    ax[j].set_title(f"{t}: L2RE {l2:.2e} (seed 2000)", fontsize=8.5); ax[j].set_xlabel("x"); ax[j].set_ylabel("t")
plt.colorbar(im, ax=ax[-1], label="|error|")
plt.tight_layout(); plt.savefig(f"{OUT}/errors.png"); plt.close()
print("figures written to", OUT)
