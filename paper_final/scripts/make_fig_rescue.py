"""Fig. 'rescue vs grid sensitivity' for the DG-DREIS paper (run from the project root).

For each PDE: x = how much fixed DREIS loses on the coarse grid (paper grid vs coarse grid, paired ratio),
y = how much DG-DREIS from the same coarse grid recovers (DG-DREIS vs fixed coarse grid, paired ratio).
Error bars: 95% t-interval on log-ratios over the seeds common to the three runs.
Writes paper_final/figures/fig_rescue.pdf and prints the numbers quoted in the text.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from dreis_lab.analysis import load_runs, robust

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "paper_final", "figures")
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
BLUE, GREY = "#1f4e79", "#7f8c8d"
runs = load_runs(os.path.join(ROOT, "results", "v2_all"))


def vals(e, s):
    return {r["seed"]: robust(r) for r in runs if r["exp_id"] == e and r["setting"] == s and robust(r)}


def ratio(num, den, seeds):
    lr = np.log([den[i] / num[i] for i in seeds]); n = len(lr); m = lr.mean()
    h = stats.t.ppf(0.975, n - 1) * lr.std(ddof=1) / np.sqrt(n)
    return np.exp(m), np.exp(m - h), np.exp(m + h)


# (setting, label, paper grid, fixed coarse, ours from coarse): 4x coarser start where it exists, else 2x
CASES = [("burgers", "Burgers", "E1", "C1q", "C3q"), ("schrodinger", "Schrödinger", "E1", "C1q", "C3q"),
         ("kdv", "KdV", "E1", "C1q", "C3q"), ("allen_cahn", "Allen–Cahn", "E1", "C1", "C3"),
         ("vcms_fl", "VCMS-FL", "E1", "C1", "C3"), ("vcms_sd", "VCMS-SD", "E1", "C1", "C3")]
pts = []
for s, lab, paper, fc, oc in CASES:
    P, F, O = vals(paper, s), vals(fc, s), vals(oc, s)
    sd = sorted(set(P) & set(F) & set(O))
    gx = ratio(P, F, sd)          # paper grid better than fixed coarse by gx
    gy = ratio(O, F, sd)          # ours better than fixed coarse by gy
    pts.append((lab, gx, gy, len(sd)))
    print(f"{lab:12s} n={len(sd):2d} grid matters {gx[0]:.3f} [{gx[1]:.2f},{gx[2]:.2f}]  rescue {gy[0]:.3f} [{gy[1]:.2f},{gy[2]:.2f}]")
X = np.log([p[1][0] for p in pts]); Y = np.log([p[2][0] for p in pts])
slope, icpt = np.polyfit(X, Y, 1)
print(f"slope {slope:.2f}, intercept {icpt:.3f}, Pearson r {np.corrcoef(X, Y)[0, 1]:.2f} (log scale, {len(pts)} PDEs)")

# Notebook 19 (run after the fit above, not used in it): out-of-sample check, drawn with open markers
NEW = [("burgers_sharp", "Sharp Burgers", "E1", "C1q", "C3q"), ("poisson_peak", "2-D Poisson", "E1", "C1q", "C3q")]
new_pts = []
for s, lab, paper, fc, oc in NEW:
    P, F, O = vals(paper, s), vals(fc, s), vals(oc, s)
    sd = sorted(set(P) & set(F) & set(O))
    if not sd:
        continue
    gx, gy = ratio(P, F, sd), ratio(O, F, sd)
    new_pts.append((lab, gx, gy, len(sd)))
    pred = np.exp(icpt + slope * np.log(gx[0]))
    print(f"{lab:12s} n={len(sd):2d} grid matters {gx[0]:.3f} [{gx[1]:.2f},{gx[2]:.2f}]  rescue {gy[0]:.3f} "
          f"[{gy[1]:.2f},{gy[2]:.2f}]  line predicts {pred:.3f} (not in fit)")

fig, a = plt.subplots(figsize=(3.45, 1.9))
lim = (0.85, 2.0)
a.plot(lim, lim, color=GREY, lw=0.7, ls=":", zorder=0)
a.axhline(1, color=GREY, lw=0.5, zorder=0)
a.axvline(1, color=GREY, lw=0.5, zorder=0)
off = {"Burgers": (-6, 5, "right"), "Schrödinger": (6, 3, "left"), "KdV": (6, -7, "left"), "Allen–Cahn": (-3, -17, "right"),
       "VCMS-FL": (6, -7, "left"), "VCMS-SD": (-5, 6, "right"), "Sharp Burgers": (6, 2, "left"),
       "2-D Poisson": (-6, -8, "right")}
for lab, gx, gy, n in pts + new_pts:
    new = (lab, gx, gy, n) in new_pts
    a.errorbar(gx[0], gy[0], xerr=[[gx[0] - gx[1]], [gx[2] - gx[0]]], yerr=[[gy[0] - gy[1]], [gy[2] - gy[0]]],
               fmt="o", color=BLUE, ms=3.5, lw=0.8, capsize=1.2, elinewidth=0.6,
               mfc="white" if new else BLUE, mec=BLUE if new else "white", mew=0.8 if new else 0.6,
               alpha=0.75 if new else 1.0)
    dx, dy, ha = off[lab]
    a.annotate(f"{lab} ({n})", (gx[0], gy[0]), xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha)
a.set_xscale("log"); a.set_yscale("log")
ticks = [0.7, 1.0, 1.4, 2.0, 3.0]
for ax_ in (a.xaxis, a.yaxis):
    ax_.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax_.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}" for t in ticks]))
    ax_.set_minor_locator(matplotlib.ticker.NullLocator())
a.set_xlim(0.5, 4.2); a.set_ylim(0.75, 3.5)
a.set_xlabel("what the coarse grid costs fixed DREIS\n(paper grid vs. fixed coarse grid)", fontsize=6.6)
a.set_ylabel("what DG-DREIS recovers\n(ours vs. fixed coarse grid)", fontsize=6.6)
plt.tight_layout(pad=0.2)
plt.savefig(os.path.join(OUT, "fig_rescue.pdf"))
print("wrote fig_rescue.pdf")
