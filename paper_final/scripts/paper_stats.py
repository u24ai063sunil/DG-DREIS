"""Paired statistics quoted in the paper (geometric-mean ratio, 95% t-interval on log-ratios, wins, two-sided sign test).
Run from the project root: .venv/bin/python paper_final/scripts/paper_stats.py"""
import json, numpy as np
from scipy import stats
from dreis_lab.analysis import load_runs, robust
runs = load_runs("results/v2_all")
def vals(e, s, metric="l2re"):
    return {r["seed"]: robust(r, metric) for r in runs if r["exp_id"] == e and r["setting"] == s and robust(r, metric)}
def pair(a, b, s, seeds=None, metric="l2re"):
    va, vb = vals(a, s, metric), vals(b, s, metric)
    common = sorted(set(va) & set(vb) & (set(seeds) if seeds else set(va)))
    lr = np.log(np.array([vb[k] / va[k] for k in common]))
    n = len(lr); g = float(np.exp(lr.mean())); wins = int((lr > 0).sum())
    if n > 1:
        h = stats.t.ppf(0.975, n - 1) * lr.std(ddof=1) / np.sqrt(n); lo, hi = float(np.exp(lr.mean() - h)), float(np.exp(lr.mean() + h))
    else: lo = hi = float("nan")
    k = max(wins, n - wins); p_sign = float(min(1.0, 2 * stats.binom.sf(k - 1, n, 0.5)))
    return dict(a=a, b=b, s=s, n=n, ratio=g, wins=wins, lo=lo, hi=hi, p_sign=p_sign)
C = []
B, S = "burgers", "schrodinger"
C += [pair("E1","E0",B), pair("C3q","C1q",B), pair("C3q","C1q",S), pair("C3q","C1q","kdv"), pair("E1","C1q","kdv"), pair("C3q","E1",B), pair("C3q","E1",S)]
for e in ["C1q","C1","E4","F1","C3q","C3","E3","F3","F3m"]: C.append(pair(e,"E1",B))
for e in ["C1q","C1","E4","C3q","C3","E3","F3","F3m"]: C.append(pair(e,"E1",S))
for e in ["A_lit","A_cnt","A_adj","A_P1","A_warm0","A_D2","A_th1.5","A_th3","A_KG100","A_KG2000","A_skm","A_b2x","A_b2t","A_b9","C1q"]: C.append(pair(e,"C3q",B,range(2010,2015)))
C += [pair("D3","E3",B), pair("D3","E3",B,range(2010,2015)), pair("D3q","C3q",B), pair("D3q","C3q",B,range(2010,2015)), pair("D3q","C1q",B), pair("D3q","C3q",S), pair("D3","E3",S), pair("D3q","E1",B)]
C += [pair("C3q","C1q",S,range(2005,2010))]  # notebook 20: fresh Schrodinger block
for s19 in ("burgers_sharp", "poisson_peak"):  # notebook 19
    C += [pair("E1","C1q",s19), pair("C3q","C1q",s19), pair("D3q","C3q",s19), pair("C3q","E1",s19), pair("E1","E0",s19), pair("C3q","E0",s19)]
C += [pair("F3m","F3",B), pair("F3m","F3",S), pair("D3m","F3m",B)]
for m in ["l2re","param_err"]:
    C += [pair("I1","I0",B,metric=m), pair("I3q","I1q",B,metric=m), pair("I3q","I1",B,metric=m), pair("ID3q","I3q",B,metric=m),
          pair("I1L","I0L",B,metric=m), pair("I3qL","I1qL",B,metric=m), pair("I3qL","I1L",B,metric=m)]
for e in ["H_kap0.5","H_kap2","H_bE0.8","H_bE0.95","H_bp0.8","H_bp0.95","H_eta0.02","H_eta0.1","H_B1024","H_B4096","H_w0.3","H_w3"]: C.append(pair(e,"C3q",B,range(2010,2015)))
C += [pair("HWCPU_C3q","HWCPU_C1q",B), pair("HWT4_C3q","HWT4_C1q",B)]
# Section "Uniform difficulty and the choice of sampling signal" (notebooks 17, 17b, 17c)
O, F = range(2000, 2005), range(2005, 2010)
C += [pair("G4q","C3q","kdv",F), pair("G4q","C3q",B,F), pair("G4q","C1q",B,F), pair("G3q","C3q",S,O), pair("G3q","C1q",S,O),
      pair("G3q","C3q","kdv",O), pair("L3q","C3q",B,O), pair("L3q","C3q",S,O), pair("N3q","C3q",B,O), pair("N3q","C3q",S,O)]
# notebook 21: shifted / stretched starting grids (Burgers, seeds 2000-2004)
from dreis_lab.experiments import NB21_FAMILY
for f21, o21 in NB21_FAMILY.values(): C.append(pair(o21, f21, B, O))
def _family(agg):
    lf = np.array([[np.log(vals(f, B)[k]) for k in O] for f, _ in NB21_FAMILY.values()])
    lo_ = np.array([[np.log(vals(o, B)[k]) for k in O] for _, o in NB21_FAMILY.values()])
    lr = agg(lf, 0) - agg(lo_, 0); n = len(lr); h = stats.t.ppf(0.975, n - 1) * lr.std(ddof=1) / np.sqrt(n)
    return float(np.exp(lr.mean())), int((lr > 0).sum()), float(np.exp(lr.mean() - h)), float(np.exp(lr.mean() + h))
C += [dict(a="ours", b="fixed", s="nb21 random grid", n=5, ratio=_family(np.mean)[0], wins=_family(np.mean)[1], lo=_family(np.mean)[2], hi=_family(np.mean)[3], p_sign=float("nan")),
      dict(a="ours", b="fixed", s="nb21 worst grid", n=5, ratio=_family(np.max)[0], wins=_family(np.max)[1], lo=_family(np.max)[2], hi=_family(np.max)[3], p_sign=float("nan"))]
# notebooks 22 / 22b: samplers without a grid (seeds 2000-2004)
for s22 in ("burgers", "burgers_sharp", "schrodinger"):
    C += [pair("BQ","E0",s22,O), pair("BR","E0",s22,O), pair("BRs","E0",s22,O), pair("BQ","C3q",s22,O), pair("BRs","C3q",s22,O)]
# notebook 23: benefit-ranked splits (C3b) and the probe-staleness bonus (Xs)
for s23 in ("burgers", "burgers_sharp", "schrodinger"):
    C += [pair("C3q","C3b",s23,O), pair("D3q","C3b",s23,O)]
for e23, s23 in (("E4","burgers"),("F1","burgers"),("F3","burgers"),("E4","schrodinger"),("F3","schrodinger")):
    C.append(pair(e23, e23 + "s", s23, O))
# Table tab:repro: DREIS vs uniform on Schrodinger, 5 seeds (was seed 2000 only before the uniform runs on 2001-2004)
C.append(pair("E1","E0",S,O))
# notebook 25: Table tab:repro on KdV, Allen-Cahn and VCMS-FL, 5 seeds (were seed 2000 only)
for s25 in ("kdv", "allen_cahn", "vcms_fl"):
    C.append(pair("E1","E0",s25,O))
# notebook 24: h-adaptive collocation (Trynda et al. 2025), as published (BH) and with a fresh batch (BHs)
for s24 in ("burgers", "burgers_sharp", "schrodinger"):
    C += [pair("BH","E0",s24,O), pair("BHs","E0",s24,O), pair("BH","C3q",s24,O), pair("BHs","C3q",s24,O)]
# notebook 27: (x, y, t) Burgers front R = 1000, seeds 2000-2004 (no-harm mode; selection pilot on seed 1999 excluded)
for a27, b27 in (("T1","T1c"),("T3o","T1c"),("T3k","T1c"),("T3k","T3o"),("T3o","T1"),("T3k","T1"),("T1","T0")):
    C.append(pair(a27, b27, "burgers2d_R1000", O))
# notebook 26: Sharp Burgers on the 10 fresh seeds 2015-2024 (the notebook 19 rows above now use all 15 seeds)
for a26, b26 in (("E1","C1q"),("C3q","C1q"),("C3q","E1")):
    c = pair(a26, b26, "burgers_sharp", range(2015, 2025)); c["s"] = "burgers_sharp fresh"; C.append(c)
json.dump(C, open("paper_final/scripts/paper_stats.json","w"), indent=1)
for c in C:
    tag = "" if c["n"] > 1 else " (n=1)"
    print(f"{c['a']:>10s} vs {c['b']:<9s} {c['s'][:5]:5s} n={c['n']:2d} ratio {c['ratio']:.3f} [{c['lo']:.3f},{c['hi']:.3f}] wins {c['wins']}/{c['n']} p_sign {c['p_sign']:.2g}")
