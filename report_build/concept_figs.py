"""Simple concept diagrams for explaination_full.docx (written to report_build/fig_concepts/)."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "fig_concepts")
RES = os.path.join(ROOT, "results", "v2_all")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 160})
HOT, COOL, GREY, BLUE = "#c0392b", "#2e86c1", "#7f8c8d", "#1F4E79"

m = scipy.io.loadmat(os.path.join(ROOT, "data", "burgers_shock.mat"))
X, T, U = m["x"].ravel(), m["t"].ravel(), m["usol"]          # U[x, t]


def background(ax, alpha=1.0):
    ax.imshow(U, origin="lower", extent=[T.min(), T.max(), X.min(), X.max()], aspect="auto", cmap="RdBu_r", alpha=alpha)


def burgers_ax(ax, alpha=1.0):
    ax.imshow(U.T, origin="lower", extent=[X.min(), X.max(), T.min(), T.max()], aspect="auto", cmap="RdBu_r",
              vmin=-1, vmax=1, alpha=alpha)
    ax.set_xlabel("x (position)"); ax.set_ylabel("t (time)")


def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(OUT, name)); plt.close()


# 1. the problem: solution, uniform points, DREIS points ------------------------------------------------------------
rng = np.random.default_rng(0)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
burgers_ax(ax[0]); ax[0].set_title("Burgers solution u(x, t)")
ax[0].annotate("shock: u jumps\nfrom +1 to -1", xy=(0.0, 0.7), xytext=(0.25, 0.85), color="k", fontsize=9,
               arrowprops=dict(arrowstyle="->"))
pu = rng.uniform([-1, 0], [1, 1], size=(1500, 2))
burgers_ax(ax[1], 0.25); ax[1].scatter(pu[:, 0], pu[:, 1], s=2, c="k"); ax[1].set_title("Uniform: 1,500 points spread evenly")
z = np.load(os.path.join(RES, "E1", "burgers", "seed2000", "grid_step40000.npz"))
r = rng.choice(len(z["p"]), 1500, p=z["p"] / z["p"].sum())
pd = np.stack([z["x0"][r] + (z["x1"] - z["x0"])[r] * rng.random(1500), z["t0"][r] + (z["t1"] - z["t0"])[r] * rng.random(1500)], 1)
burgers_ax(ax[2], 0.25); ax[2].scatter(pd[:, 0], pd[:, 1], s=2, c="k"); ax[2].set_title("DREIS: same 1,500, more at the shock")
save("problem.png")

# 2. coarse vs fine grids --------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for a, (n, lab) in zip(ax, [(6, "coarse 6×6 = 36 cells"), (25, "paper grid 25×25 = 625 cells"), (50, "fine 50×50 = 2,500 cells")]):
    burgers_ax(a, 0.55)
    for v in np.linspace(-1, 1, n + 1):
        a.axvline(v, color="k", lw=0.35 if n > 6 else 0.9)
    for v in np.linspace(0, 1, n + 1):
        a.axhline(v, color="k", lw=0.35 if n > 6 else 0.9)
    a.set_title(lab)
save("grids.png")


# 3. split shapes ----------------------------------------------------------------------------------------------------
def cell(ax, x0, y0, w, h, fc="#f4f6f7", ec="k", lw=1.5):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=fc, ec=ec, lw=lw))


fig, ax = plt.subplots(1, 5, figsize=(13, 2.9))
titles = ["original cell", "2×2 (quadtree): 4 children", "x-only: 2 children", "t-only: 2 children", "3×3: 9 children"]
cuts = [(1, 1), (2, 2), (2, 1), (1, 2), (3, 3)]
for a, tl, (kx, kt) in zip(ax, titles, cuts):
    for i in range(kx):
        for j in range(kt):
            cell(a, i / kx, j / kt, 1 / kx, 1 / kt)
    a.set_xlim(-0.05, 1.05); a.set_ylim(-0.05, 1.05); a.set_aspect("equal"); a.axis("off"); a.set_title(tl, fontsize=10)
ax[0].annotate("", xy=(0.95, 0.08), xytext=(0.05, 0.08), arrowprops=dict(arrowstyle="->"))
ax[0].annotate("", xy=(0.08, 0.95), xytext=(0.08, 0.05), arrowprops=dict(arrowstyle="->"))
ax[0].text(0.5, 0.13, "x (position)", ha="center", fontsize=9); ax[0].text(0.13, 0.5, "t (time)", va="center", rotation=90, fontsize=9)
save("splits.png")

# 4. merging ---------------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for a in ax:
    a.set_xlim(-0.05, 1.05); a.set_ylim(-0.05, 1.12); a.set_aspect("equal"); a.axis("off")
vals = [[0.3, 0.2], [0.4, 0.3]]
for i in range(2):
    for j in range(2):
        cell(ax[0], i / 2, j / 2, 0.5, 0.5, fc="#d6eaf8")
        ax[0].text(i / 2 + 0.25, j / 2 + 0.25, f"{vals[i][j]}", ha="center", va="center", fontsize=13)
ax[0].set_title("4 sibling cells, all easy\n(every score < 0.5 for 3 decisions)")
cell(ax[1], 0, 0, 1, 1, fc="#d6eaf8"); ax[1].text(0.5, 0.5, "parent\n(probability =\nsum of the 4)", ha="center", va="center", fontsize=11)
ax[1].set_title("merged back into the parent")
vals2 = [[0.3, 2.5], [0.2, 0.4]]
for i in range(2):
    for j in range(2):
        hot = vals2[i][j] >= 2
        cell(ax[2], i / 2, j / 2, 0.5, 0.5, fc="#f5b7b1" if hot else "#d6eaf8")
        ax[2].text(i / 2 + 0.25, j / 2 + 0.25, f"{vals2[i][j]}", ha="center", va="center", fontsize=13)
ax[2].set_title("one child still hard:\nNOT merged")
fig.add_artist(FancyArrowPatch((0.33, 0.5), (0.39, 0.5), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20))
save("merge.png")

# 5. area weighting (measure consistency) ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a in ax:
    a.set_xlim(-0.05, 1.05); a.set_ylim(-0.05, 1.05); a.set_aspect("equal"); a.axis("off")
for i in range(2):
    for j in range(2):
        cell(ax[0], i / 2, j / 2, 0.5, 0.5, fc="#fdebd0" if (i, j) == (0, 1) else "#f4f6f7")
        ax[0].text(i / 2 + 0.25, j / 2 + 0.25, "25%", ha="center", va="center", fontsize=12)
ax[0].set_title("before: 4 cells, equal energy\neach gets 25% of the points")
for k, a in enumerate(ax[1:]):
    for i in range(2):
        for j in range(2):
            if (i, j) == (0, 1):
                for ii in range(2):
                    for jj in range(2):
                        cell(a, ii / 4, 0.5 + jj / 4, 0.25, 0.25, fc="#f5b7b1" if k == 0 else "#d5f5e3")
                        a.text(ii / 4 + 0.125, 0.5 + jj / 4 + 0.125, "14%" if k == 0 else "6.25%", ha="center", va="center", fontsize=9)
            else:
                cell(a, i / 2, j / 2, 0.5, 0.5)
                a.text(i / 2 + 0.25, j / 2 + 0.25, "14%" if k == 0 else "25%", ha="center", va="center", fontsize=12)
ax[1].set_title("paper formula (1 / number of cells):\nsplit region jumps to 4/7 = 57%", color=HOT)
ax[2].set_title("ours (by area): split region\nkeeps its 25% (4 × 6.25%)", color="#1e8449")
save("area.png")

# 6. neighbour propagation with contact weights ----------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
for a in ax:
    a.set_xlim(-0.05, 3.05); a.set_ylim(-0.05, 2.05); a.set_aspect("equal"); a.axis("off")
for i in range(3):
    for j in range(2):
        cell(ax[0], i, j, 1, 1, fc="#f5b7b1" if (i, j) == (1, 1) else "#f4f6f7")
ax[0].text(1.5, 1.5, "hot", ha="center", va="center", fontsize=12)
for (x, y) in [(0.5, 1.5), (2.5, 1.5), (1.5, 0.5)]:
    ax[0].add_patch(FancyArrowPatch((1.5, 1.5), (x, y), arrowstyle="-|>", mutation_scale=15, color=HOT, lw=1.5))
ax[0].set_title("paper grid: a hot cell shares some of its\nenergy equally with its neighbours")
cell(ax[1], 0, 1, 1, 1); cell(ax[1], 1, 1, 1, 1, fc="#f5b7b1"); ax[1].text(1.5, 1.5, "hot", ha="center", va="center", fontsize=12)
for jj in range(4):
    cell(ax[1], 2, 1 + jj / 4, 0.25, 0.25)
cell(ax[1], 2.25, 1, 0.75, 1)
cell(ax[1], 1, 0, 1, 1); cell(ax[1], 0, 0, 1, 1); cell(ax[1], 2, 0, 1, 1)
ax[1].add_patch(FancyArrowPatch((1.5, 1.5), (0.5, 1.5), arrowstyle="-|>", mutation_scale=15, color=HOT, lw=3))
ax[1].add_patch(FancyArrowPatch((1.5, 1.5), (1.5, 0.5), arrowstyle="-|>", mutation_scale=15, color=HOT, lw=3))
for jj in range(4):
    ax[1].add_patch(FancyArrowPatch((1.8, 1.125 + jj / 4), (2.12, 1.125 + jj / 4), arrowstyle="-|>", mutation_scale=8, color=HOT, lw=0.9))
ax[1].set_title("refined grid (ours): each neighbour's share\n∝ length of the shared edge (contact weight)")
save("propagation.png")

# 7. direction rule --------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
xs = np.linspace(0, 1, 200)
Z = np.exp(-((xs[None, :] - 0.55) / 0.08) ** 2) * np.ones((200, 1))
ax[0].imshow(Z, origin="lower", extent=[0, 1, 0, 1], cmap="magma"); ax[0].set_title("residual inside one hot cell\n(bright = large error)")
for v in (0.25, 0.5, 0.75):
    ax[0].axvline(v, color="w", ls="--", lw=0.8)
ax[0].set_xlabel("x"); ax[0].set_ylabel("t")
sx = [Z[:, int(a * 200):int((a + 0.25) * 200)].mean() for a in (0, 0.25, 0.5, 0.75)]
st = [Z[int(a * 200):int((a + 0.25) * 200), :].mean() for a in (0, 0.25, 0.5, 0.75)]
ax[1].bar(range(4), sx, color=HOT); ax[1].set_title("average error in 4 strips along x:\nvery different → split along x")
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["strip 1", "2", "3", "4"])
ax[2].bar(range(4), st, color=COOL); ax[2].set_ylim(ax[1].get_ylim()); ax[2].set_title("average error in 4 strips along t:\nall the same → no need to split in t")
ax[2].set_xticks(range(4)); ax[2].set_xticklabels(["strip 1", "2", "3", "4"])
save("direction_rule.png")

# 8. the training loop -----------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 3.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 3.6)
boxes = [(0.2, "1. Probe\ncheck the error at a\nfew points in some\ncells"), (2.4, "2. Energy\nupdate each cell's\ndifficulty score,\nsmoothed over time"),
         (4.6, "3. Spread\nshare energy with\nneighbouring cells"), (6.8, "4. Probabilities\nharder cell →\nhigher chance of\nbeing sampled"),
         (9.0, "5. Train\ndraw a weighted\nbatch, one\nAdam step")]
for x, t in boxes:
    ax.add_patch(Rectangle((x, 1.7), 1.8, 1.6, fc="#e8f1fa", ec=BLUE, lw=1.4)); ax.text(x + 0.9, 2.5, t, ha="center", va="center", fontsize=9)
for x in (2.0, 4.2, 6.4, 8.6):
    ax.add_patch(FancyArrowPatch((x, 2.5), (x + 0.4, 2.5), arrowstyle="-|>", mutation_scale=14, color=BLUE))
ax.plot([9.9, 9.9, 1.1], [1.7, 1.45, 1.45], color=BLUE, lw=1.2)
ax.add_patch(FancyArrowPatch((1.1, 1.45), (1.1, 1.7), arrowstyle="-|>", mutation_scale=14, color=BLUE))
ax.add_patch(Rectangle((3.6, 0.05), 3.8, 0.75, fc="#e6f4ea", ec="#1e8449", lw=1.4))
ax.text(5.5, 0.43, "ours only, every 500 steps: grid event\nsplit hard cells / merge easy ones", ha="center", va="center", fontsize=9)
ax.text(5.5, 1.1, "repeat at every training step (the paper refreshes the energy every step, K = 1)", ha="center", fontsize=8.5, color=BLUE)
save("loop.png")

# 9. paired seeds (D3 vs E3, 15 seeds) -------------------------------------------------------------------------------
def rob(e, s, sd):
    f = os.path.join(RES, e, s, f"seed{sd}", "final.json")
    return json.load(open(f))["robust_last20"]["l2re"] if os.path.exists(f) else None


seeds = list(range(2000, 2015))
a = [rob("E3", "burgers", s) for s in seeds]; b = [rob("D3", "burgers", s) for s in seeds]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for i, (x, y) in enumerate(zip(a, b)):
    ax[0].plot([0, 1], [x * 1e3, y * 1e3], "-o", color=GREY if y > x else "#1e8449", ms=4, lw=1)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["quadtree (E3)", "direction-adaptive (D3)"]); ax[0].set_ylabel("error (L2RE × 10⁻³)")
ax[0].set_title("same seed = same line: 15 paired runs")
ratios = np.array(a) / np.array(b)
ax[1].bar(range(15), ratios, color=["#1e8449" if r > 1 else HOT for r in ratios]); ax[1].axhline(1, color="k", lw=1)
ax[1].axhline(np.exp(np.log(ratios).mean()), color=BLUE, ls="--", lw=1.2, label=f"geometric mean {np.exp(np.log(ratios).mean()):.3f}")
ax[1].legend(loc="lower right", fontsize=8, framealpha=1)
ax[1].set_ylim(0.95, 1.16); ax[1].set_xticks(range(15)); ax[1].set_xticklabels([str(s)[2:] for s in seeds], fontsize=7)
ax[1].set_xlabel("seed (20xx)"); ax[1].set_ylabel("error ratio E3 / D3"); ax[1].set_title(f"ratio > 1 = D3 better: {int((ratios > 1).sum())} wins of 15")
save("paired.png")
print("wrote", sorted(os.listdir(OUT)))
