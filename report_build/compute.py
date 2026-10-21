"""Computes every number used in the project report from the saved runs -> report_build/metrics.json."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from dreis_lab.analysis import converged_mean, load_runs, region_metrics, robust  # noqa: E402
from dreis_lab.config import PAPER_ISO, PAPER_TABLE2, PAPER_TABLE3  # noqa: E402

V2 = load_runs("results/v2_all")
P3 = load_runs("results/P3")
P3B = load_runs("results/P3b/v2")
S6 = ["allen_cahn", "burgers", "kdv", "schrodinger", "vcms_fl", "vcms_sd"]
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}


def get(runs, e, s, seeds=None):
    return {r["seed"]: r for r in runs if r["exp_id"] == e and r["setting"] == s and (seeds is None or r["seed"] in seeds)}


def metric(r, m):
    if m == "l2re_med":
        return robust(r)
    if m in ("mae", "me"):
        return r["final"][m]
    return region_metrics(r).get(m)


def summ(runs, e, s, m="l2re_med", seeds=None, ref=None):
    a = get(runs, e, s, seeds)
    v = np.array([metric(r, m) for r in a.values() if metric(r, m) is not None])
    out = dict(n=int(len(v)), mean=float(v.mean()) if len(v) else None, sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0)
    lv = [r["grid"].get("leaf_count") for r in a.values() if (r.get("grid") or {}).get("leaf_count")]
    out["leaves"] = float(np.mean(lv)) if lv else None
    if ref:
        b = get(runs, ref, s, seeds)
        common = [k for k in sorted(set(a) & set(b)) if metric(a[k], m) and metric(b[k], m)]
        if common:
            lr = np.log([metric(b[k], m) / metric(a[k], m) for k in common])
            se = lr.std(ddof=1) / np.sqrt(len(lr)) if len(lr) > 1 else 0.0
            t = T95.get(len(lr), 2.0)
            out.update(ratio=float(np.exp(lr.mean())), wins=int((lr > 0).sum()), npair=len(lr),
                       lo=float(np.exp(lr.mean() - t * se)), hi=float(np.exp(lr.mean() + t * se)))
    return out


O = {}
# P3 v1 protocol (seed 2000): final and median of last 20 %
O["p3v1"] = {}
for s in S6:
    O["p3v1"][s] = {}
    for e in ("E0", "E1", "E12a"):
        r = get(P3, e, s)[2000]
        L = [x["l2re"] for x in r["log"]]
        O["p3v1"][s][e] = dict(final=r["final"]["l2re"], med=float(np.median(L[-max(1, len(L) // 5):])))
# P3b tuning (seed 1999)
O["p3b"] = {}
for e in ["T_uniform"] + [f"T_a{a}_t{t}" for a in (1, 2, 3) for t in (0.5, 1.0)]:
    O["p3b"][e] = {}
    for s in ("burgers", "vcms_sd"):
        r = get(P3B, e, s)[1999]
        O["p3b"][e][s] = dict(val=(r.get("robust_last20") or {}).get("val_residual"), l2=robust(r), top10=converged_mean(r["log"], "top10_share"))
# v2 baseline (seed 2000) vs paper
O["v2base"] = {}
for s in S6:
    d = {e: get(V2, e, s)[2000] for e in ("E0", "E1", "E12a")}
    O["v2base"][s] = dict({e: dict(med=robust(d[e]), final=d[e]["final"]["l2re"], mae=d[e]["final"]["mae"], me=d[e]["final"]["me"]) for e in d},
                          paper_u=PAPER_TABLE2["Uniform"][s], paper_d=PAPER_TABLE2["DREIS"][s],
                          rps=converged_mean(d["E1"]["log"], "r_pS"), top10=converged_mean(d["E1"]["log"], "top10_share"), paper_t3=PAPER_TABLE3[s],
                          E1_ms=summ(V2, "E1", s, seeds=range(2000, 2010)), E0_ms=summ(V2, "E0", s, seeds=range(2000, 2005)))
O["iso"] = {}
for (s, k), (pT, pN) in PAPER_ISO.items():
    r = get(V2, "E1" if k == "K1" else "E12a", s)[2000]
    O["iso"][f"{s} {k}"] = [dict(eps=eps, ours=r["iso_loss"].get(eps), paperT=pT[i], paperN=pN[i]) for i, eps in enumerate(("0.01", "0.001", "0.0001"))]
# P4 first test (seed 2000)
O["p4"] = {}
for s in ("vcms_sd", "burgers"):
    O["p4"][s] = {}
    for e in ("E0", "E1", "E2", "E3", "E4", "E5"):
        r = get(V2, e, s)[2000]
        g = r.get("grid") or {}
        O["p4"][s][e] = dict(final=r["final"]["l2re"], med=robust(r), mae=r["final"]["mae"], me=r["final"]["me"], **region_metrics(r),
                             leaves=g.get("leaf_count"), depth=g.get("max_depth"), mass_ref=g.get("mass_refined"))
# 05 multi-seed (5 seeds)
MS = {"vcms_sd": ["l2re_med", "l2re_t05", "band_rmse", "mae_t05"], "burgers": ["l2re_med", "shock_rmse", "outside_rmse", "mae"]}
O["ms05"] = {s: {e: {m: summ(V2, e, s, m, range(2000, 2005), "E1") for m in MS[s]} for e in ("E0", "E1", "E3", "E4", "E5")} for s in MS}
# 06 option 1
O["opt1"] = {s: {e: summ(V2, e, s, "l2re_med", range(2000, 2005), "E1") for e in ("C1", "C3", "E1", "E3", "E5", "E6")} for s in ("vcms_sd", "burgers")}
O["opt1_c3_vs_c1"] = {s: summ(V2, "C3", s, "l2re_med", range(2000, 2005), "C1") for s in ("vcms_sd", "burgers")}
O["opt1_e6_vs_e5"] = {s: summ(V2, "E6", s, "l2re_med", range(2000, 2005), "E5") for s in ("vcms_sd", "burgers")}
# 07 coarse start on the other settings (3 seeds) and Burgers 4x
O["nb07"] = {s: dict(C1=summ(V2, "C1", s, seeds=range(2000, 2003)), C3=summ(V2, "C3", s, seeds=range(2000, 2003), ref="C1"),
                     E1=summ(V2, "E1", s, seeds=range(2000, 2003), ref="C1"), C3vsE1=summ(V2, "C3", s, seeds=range(2000, 2003), ref="E1"))
             for s in ("allen_cahn", "schrodinger", "vcms_fl", "kdv")}
O["nb07_bq"] = dict(C1q=summ(V2, "C1q", "burgers", seeds=range(2000, 2005)),
                    C3q_vs_C1q=summ(V2, "C3q", "burgers", seeds=range(2000, 2005), ref="C1q"),
                    C3q_vs_E1=summ(V2, "C3q", "burgers", seeds=range(2000, 2005), ref="E1"))
# 08 confirmation / mechanism / Schrodinger
F = range(2005, 2010)
O["nb08"] = dict(fresh={e: summ(V2, e, "burgers", seeds=F, ref="E1") for e in ("C1q", "C3q", "E4", "E1")},
                 M1_old=summ(V2, "M1", "burgers", seeds=range(2000, 2005), ref="E1"),
                 schr={e: summ(V2, e, "schrodinger", seeds=range(2000, 2003), ref="E1") for e in ("C1q", "C3q", "C1", "C3", "E1")})
# 09 + pooled 10 seeds
A = range(2000, 2010)
O["nb09"] = {e: summ(V2, e, "burgers", seeds=A, ref="E1") for e in ("E1", "M1", "E1R", "M1R", "C3q", "C3c", "C3cR", "E4", "C1q")}
O["M1_fresh"] = summ(V2, "M1", "burgers", seeds=F, ref="E1")
O["C3q_vs_C1q_all"] = summ(V2, "C3q", "burgers", seeds=A, ref="C1q")
O["E1_vs_E0_burgers"] = summ(V2, "E1", "burgers", seeds=range(2000, 2005), ref="E0")
O["gridsens"] = [dict(method=m, exp=e, grid=g, **summ(V2, e, "burgers", seeds=A)) for m, e, g in
                 [("Fixed DREIS", "C1q", "6x6 (36 cells)"), ("Fixed DREIS", "C1", "12x12 (144)"), ("Fixed DREIS", "E1", "25x25 (625, paper)"),
                  ("Fixed DREIS", "E4", "50x50 (2,500)"), ("Fixed DREIS", "F1", "100x100 (10,000)"), ("Ours (dynamic)", "C3q", "start 6x6"),
                  ("Ours (dynamic)", "C3", "start 12x12"), ("Ours (dynamic)", "E3", "start 25x25"), ("Ours (dynamic)", "F3", "start 50x50"),
                  ("Ours + merging", "F3m", "start 50x50")]]


def gm(e, s, seeds):
    v = [robust(r) for r in get(V2, e, s, seeds).values() if robust(r)]
    return float(np.exp(np.mean(np.log(v)))) if v else None


def gstat(e, s, seeds, k):
    v = [(r.get("grid") or {}).get(k) for r in get(V2, e, s, seeds).values()]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


# 10 grid-sensitivity study (Burgers, seeds 2000-2009; rules S1-S4 fixed 2026-10-12)
O["nb10"] = {e: dict(summ(V2, e, "burgers", seeds=A, ref="E1"), gm=gm(e, "burgers", A))
             for e in ("C1q", "C1", "E1", "E4", "F1", "C3q", "C3", "E3", "F3", "F3m")}
O["nb10_F3_vs_E4"] = summ(V2, "F3", "burgers", seeds=A, ref="E4")
O["nb10_F3m_vs_F3"] = summ(V2, "F3m", "burgers", seeds=A, ref="F3")
O["nb10_C3_vs_C1"] = summ(V2, "C3", "burgers", seeds=A, ref="C1")
O["nb10_merge"] = dict(merges=gstat("F3m", "burgers", A, "merge_total"), refined=gstat("F3m", "burgers", A, "refined_area_frac"))
# 10b grid-sensitivity study on Schrodinger (seeds 2000-2004)
B5 = range(2000, 2005)
O["nb10b"] = {e: dict(summ(V2, e, "schrodinger", seeds=B5, ref="E1"), gm=gm(e, "schrodinger", B5))
              for e in ("C1q", "C1", "E1", "E4", "C3q", "C3", "E3", "F3", "F3m")}
O["nb10b_pairs"] = dict(C3q_C1q=summ(V2, "C3q", "schrodinger", seeds=B5, ref="C1q"), C3_C1=summ(V2, "C3", "schrodinger", seeds=B5, ref="C1"),
                        F3_E4=summ(V2, "F3", "schrodinger", seeds=B5, ref="E4"), F3m_F3=summ(V2, "F3m", "schrodinger", seeds=B5, ref="F3"))
# 11 ablation of C3q (Burgers, new seeds 2010-2014)
from dreis_lab.experiments import ABLATIONS, DESCRIPTIONS  # noqa: E402
AB = range(2010, 2015)
_rc = summ(V2, "C3q", "burgers", seeds=AB, ref="C1q")["ratio"]
O["nb11"] = {}
for e in ["C1q", "C3q"] + list(ABLATIONS):
    d = summ(V2, e, "burgers", seeds=AB, ref="C3q")
    rv = summ(V2, e, "burgers", seeds=AB, ref="C1q").get("ratio") if e != "C1q" else 1.0
    reg = [region_metrics(r) for r in get(V2, e, "burgers", AB).values()]
    O["nb11"][e] = dict(d, gm=gm(e, "burgers", AB), desc=DESCRIPTIONS.get(e, ""), kept=float(np.log(rv) / np.log(_rc)),
                        mass_ref=gstat(e, "burgers", AB, "mass_refined"), refined=gstat(e, "burgers", AB, "refined_area_frac"),
                        shock=float(np.mean([x["shock_rmse"] for x in reg])), outside=float(np.mean([x["outside_rmse"] for x in reg])))
# 12 direction-adaptive splitting (D = per-cell x / t / both split; rules R1-R3 fixed 2026-10-14)
def shapes(e, s, seeds, upto=None):
    tot = np.zeros(3)
    for r in get(V2, e, s, seeds).values():
        if upto is None:
            g = r["grid"]; tot += [g["split_x"], g["split_t"], g["split_xt"]]
        else:
            row = [x for x in r["log"] if x["step"] <= upto][-1]; tot += [row["split_x"], row["split_t"], row["split_xt"]]
    return (tot / tot.sum()).tolist()


def added(e, s, seeds):
    return float(np.mean([r["grid"]["leaf_count"] - r["log"][0]["leaf_count"] for r in get(V2, e, s, seeds).values()]))


def t_at_full_x(e, s, seeds, dmax=3):
    n = k = 0
    for sd in seeds:
        z = np.load(f"results/v2_all/{e}/{s}/seed{sd}/grid_step40000.npz" if s == "burgers" else
                    sorted(glob.glob(f"results/v2_all/{e}/{s}/seed{sd}/grid_step*.npz"), key=lambda p: int(p.split("step")[1][:-4]))[-1])
        m = z["lt"] > 0; n += m.sum(); k += (m & (z["lx"] >= dmax)).sum()
    return float(k / n)


import glob  # noqa: E402
O["nb12"] = {}
for s, sds in (("burgers", A), ("schrodinger", B5)):
    O["nb12"][s] = dict(
        pairs=dict(D3q_C3q=summ(V2, "D3q", s, seeds=sds, ref="C3q"), D3q_C1q=summ(V2, "D3q", s, seeds=sds, ref="C1q"),
                   D3_E3=summ(V2, "D3", s, seeds=sds, ref="E3"), C3q_C1q=summ(V2, "C3q", s, seeds=sds, ref="C1q"),
                   D3q_E1=summ(V2, "D3q", s, seeds=sds, ref="E1")),
        gm={e: gm(e, s, sds) for e in ("C1q", "C3q", "D3q", "E1", "E3", "D3")},
        cells={e: gstat(e, s, sds, "leaf_count") for e in ("C1q", "C3q", "D3q", "E1", "E3", "D3")},
        added={e: added(e, s, sds) for e in ("C3q", "D3q", "E3", "D3")},
        shapes={e: shapes(e, s, sds) for e in ("D3q", "D3")}, shapes10k=shapes("D3q", s, sds, 10000),
        t_full_x=t_at_full_x("D3q", s, sds))
# 13 fresh-seed confirmation of direction-adaptive splitting + merging (rules C1-C3, M1-M2 fixed 2026-10-14)
FR, ALL15 = range(2010, 2015), range(2000, 2015)
O["nb13"] = dict(
    pairs={f"{a}_{b}": dict(old=summ(V2, a, "burgers", seeds=A, ref=b), fresh=summ(V2, a, "burgers", seeds=FR, ref=b),
                            pooled=summ(V2, a, "burgers", seeds=ALL15, ref=b))
           for a, b in (("D3q", "C3q"), ("D3", "E3"), ("D3q", "E1"), ("C3q", "E1"), ("D3", "E1"), ("D3q", "C1q"))},
    cells_fresh={e: gstat(e, "burgers", FR, "leaf_count") for e in ("C1q", "C3q", "D3q", "E1", "E3", "D3")},
    merge={e: dict(summ(V2, e, "burgers", seeds=B5, ref="F3m"), cells=gstat(e, "burgers", B5, "leaf_count"),
                   splits=gstat(e, "burgers", B5, "split_total"), merges=gstat(e, "burgers", B5, "merge_total"))
           for e in ("F3", "F3m", "D3m")},
    d3m_shapes=shapes("D3m", "burgers", B5))
# 14 inverse Burgers (nu learned; rules J1-J3 fixed 2026-10-14)
INV = ("I0", "I1", "I1q", "I3q", "ID3q")
NU_TRUE = 0.01 / np.pi


def inv_stats(e):
    rr = list(get(V2, e, "burgers", B5).values())
    pe = [r["robust_last20"]["param_err"] for r in rr]
    return dict(n=len(rr), gm_u=gm(e, "burgers", B5), gm_nu_err=float(np.exp(np.mean(np.log(pe)))),
                nu=[r["inverse"]["final"] for r in rr], nu_med=float(np.median([r["inverse"]["final"] for r in rr])),
                cells=gstat(e, "burgers", B5, "leaf_count"), wall=float(np.mean([r["wall_clock_s"] for r in rr])),
                obs_loss=float(np.mean([r["log"][-1]["obs_loss"] for r in rr])))


def pair_nu(a, b):
    va = {r["seed"]: r["robust_last20"]["param_err"] for r in get(V2, a, "burgers", B5).values()}
    vb = {r["seed"]: r["robust_last20"]["param_err"] for r in get(V2, b, "burgers", B5).values()}
    k = sorted(set(va) & set(vb)); lr = np.log([vb[i] / va[i] for i in k])
    return dict(ratio=float(np.exp(lr.mean())), wins=int((lr > 0).sum()), npair=len(k))


import scipy.io  # noqa: E402
O["nb14"] = dict(stats={e: inv_stats(e) for e in INV}, nu_true=NU_TRUE,
                 noise_floor=float((0.01 * scipy.io.loadmat("data/burgers_shock.mat")["usol"].std()) ** 2),
                 pairs={f"{a}_{b}": dict(u=summ(V2, a, "burgers", seeds=B5, ref=b), nu=pair_nu(a, b))
                        for a, b in (("I1", "I0"), ("I3q", "I1q"), ("I3q", "I1"), ("ID3q", "I3q"), ("ID3q", "I1q"))})
# 14b L-BFGS polishing of the notebook-14 runs (rules P1, P2, J1L-J3L fixed 2026-10-15)
def pol_stats(e):
    st = inv_stats(e)
    rr = sorted(get(V2, e, "burgers", B5).values(), key=lambda r: r["seed"])
    st.update(nu_err_seed=[r["robust_last20"]["param_err"] for r in rr], nu_err_max=max(r["robust_last20"]["param_err"] for r in rr),
              iters=float(np.mean([r["polish"]["lbfgs_iters"] for r in rr])), stops=sorted({r["polish"]["stop"] for r in rr}))
    return st


O["nb14b"] = dict(stats={e + "L": pol_stats(e + "L") for e in INV},
                  pairs={f"{a}_{b}": dict(u=summ(V2, a, "burgers", seeds=B5, ref=b), nu=pair_nu(a, b))
                         for a, b in [(e + "L", e) for e in INV] + [("I1L", "I0L"), ("I3qL", "I1qL"), ("I3qL", "I1L"),
                                                                    ("ID3qL", "I3qL")]})
# 13b KdV from the 4x coarser start (rules K1-K3 fixed 2026-10-14)
K5, K3S = range(2000, 2005), range(2000, 2003)
O["nb13b"] = dict(
    gm={e: gm(e, "kdv", K5) for e in ("C1q", "C3q", "D3q", "C1", "C3", "E1")},
    n={e: len(get(V2, e, "kdv", K5)) for e in ("C1q", "C3q", "D3q", "C1", "C3", "E1")},
    cells={e: gstat(e, "kdv", K5, "leaf_count") for e in ("C1q", "C3q", "D3q", "C1", "C3", "E1")},
    cells_rng={e: [min(r["grid"]["leaf_count"] for r in get(V2, e, "kdv", K5).values()),
                   max(r["grid"]["leaf_count"] for r in get(V2, e, "kdv", K5).values())] for e in ("C3q", "D3q")},
    splits_rng={e: [min(r["grid"]["split_total"] for r in get(V2, e, "kdv", K5).values()),
                    max(r["grid"]["split_total"] for r in get(V2, e, "kdv", K5).values())] for e in ("C3q", "D3q")},
    seed={e: {r["seed"]: robust(r) for r in get(V2, e, "kdv", K5).values()} for e in ("C1q", "C3q", "D3q", "C1", "C3", "E1")},
    pairs={f"{a}_{b}": summ(V2, a, "kdv", seeds=K5, ref=b)
           for a, b in (("E1", "C1q"), ("C3q", "C1q"), ("D3q", "C3q"), ("D3q", "C1q"), ("C3q", "E1"), ("D3q", "E1"), ("C1", "C1q"))})
# 15 sensitivity of the untuned settings on C3q (Burgers, seeds 2010-2014; rules fixed 2026-10-17)
from dreis_lab.experiments import SENSITIVITY  # noqa: E402
S15 = range(2010, 2015)


def sens_verdict(st):
    r, w, n = st["ratio"], st["wins"], st["npair"]
    if 1 / 1.10 <= r <= 1.10:
        return "insensitive"
    if r < 1 / 1.10 and n - w >= n - n // 5:
        return "MATTERS"
    if r > 1.10 and w >= n - n // 5:
        return "BETTER"
    return "unclear"


O["nb15"] = {}
for e in SENSITIVITY:
    st = summ(V2, e, "burgers", seeds=S15, ref="C3q")
    base, var = get(V2, "C3q", "burgers", S15), get(V2, e, "burgers", S15)
    st.update(verdict=sens_verdict(st), seed_ratio=[robust(base[k]) / robust(var[k]) for k in sorted(var)],
              wall=float(np.mean([r["wall_clock_s"] for r in var.values()])))
    O["nb15"][e] = st
O["nb15_base"] = dict(wall=float(np.mean([r["wall_clock_s"] for r in get(V2, "C3q", "burgers", S15).values()])),
                      seed={r["seed"]: robust(r) for r in get(V2, "C3q", "burgers", S15).values()},
                      gm_2000_04=gm("C3q", "burgers", range(2000, 2005)))
# 16 hardware check: the session got a T4 (HWT4_*); compared run by run with the originals (seeds 2000-2004)
H16 = {}
for e in ("C1q", "C3q"):
    o, h = get(V2, e, "burgers", range(2000, 2005)), get(V2, "HWT4_" + e, "burgers", range(2000, 2005))
    rows = []
    for k in sorted(set(o) & set(h)):
        lo = [r for r in o[k]["log"]]
        lh = [r for r in h[k]["log"]]
        keys = [c for c in (lo[0] if lo else {}) if c != "wall_clock_s"]
        same_log = len(lo) == len(lh) and all(a.get(c) == b.get(c) for a, b in zip(lo, lh) for c in keys)
        rows.append(dict(seed=k, orig=robust(o[k]), rerun=robust(h[k]), same=bool(o[k]["final"]["l2re"] == h[k]["final"]["l2re"]
                    and robust(o[k]) == robust(h[k])), same_log=bool(same_log), n_eval=len(lo),
                    wall_o=o[k]["wall_clock_s"], wall_h=h[k]["wall_clock_s"], code_o=o[k].get("code_version"),
                    code_h=h[k].get("code_version"), gpu_h=h[k].get("gpu")))
    H16[e] = rows
O["nb16"] = dict(rows=H16, n_ident=sum(r["same"] and r["same_log"] for v in H16.values() for r in v),
                 n=sum(len(v) for v in H16.values()),
                 hw3=summ(V2, "HWT4_C3q", "burgers", seeds=range(2000, 2005), ref="HWT4_C1q"),
                 orig=summ(V2, "C3q", "burgers", seeds=range(2000, 2005), ref="C1q"))
# 16 HW2: the different-hardware check ran on the laptop CPU (HWCPU_*, seeds 2000-2002; Kaggle offered no P100)
S16C = range(2000, 2003)
C16 = {}
for e in ("C1q", "C3q"):
    o, h = get(V2, e, "burgers", S16C), get(V2, "HWCPU_" + e, "burgers", S16C)
    C16[e] = [dict(seed=k, t4=robust(o[k]), cpu=robust(h[k]), ratio=robust(h[k]) / robust(o[k]),
                   same=bool(o[k]["final"]["l2re"] == h[k]["final"]["l2re"]), wall_t4=o[k]["wall_clock_s"],
                   wall_cpu=h[k]["wall_clock_s"]) for k in sorted(set(o) & set(h))]
_d = [abs(r["ratio"] - 1) for v in C16.values() for r in v]
_drift = []
if C16["C1q"]:
    lo = get(V2, "C1q", "burgers", [2000])[2000]["log"]; lh = get(V2, "HWCPU_C1q", "burgers", [2000])[2000]["log"]
    for a_, b_ in zip(lo, lh):
        if int(a_["step"]) in (500, 1000, 2500, 5000):
            _drift.append(dict(step=int(a_["step"]), diff=abs(b_["l2re"] - a_["l2re"]) / a_["l2re"]))
O["nb16cpu"] = dict(rows=C16, n=len(_d), n_ident=sum(r["same"] for v in C16.values() for r in v),
                    med=float(np.median(_d)) if _d else None, max=float(max(_d)) if _d else None,
                    n_worse=sum(r["ratio"] > 1 for v in C16.values() for r in v), drift=_drift,
                    hw3=summ(V2, "HWCPU_C3q", "burgers", seeds=S16C, ref="HWCPU_C1q"),
                    t4=summ(V2, "C3q", "burgers", seeds=S16C, ref="C1q"),
                    wall_cpu=[min(r["wall_cpu"] for v in C16.values() for r in v) / 3600, max(r["wall_cpu"] for v in C16.values() for r in v) / 3600] if _d else None,
                    wall_t4=[min(r["wall_t4"] for v in C16.values() for r in v) / 60, max(r["wall_t4"] for v in C16.values() for r in v) / 60] if _d else None)
# answers of 14 Oct, Q5: per-PDE summary (DREIS vs uniform; ours vs fixed from 2x and 4x coarser starts)
O["q5"] = {s: dict(E1_E0=summ(V2, "E1", s, ref="E0"), C3_C1=summ(V2, "C3", s, ref="C1"), C3q_C1q=summ(V2, "C3q", s, ref="C1q"))
           for s in S6}
O["n_runs"] = len(V2) + len(P3) + len(P3B)
O["n_v2"] = len(V2)
O["n_cpu"] = sum(r["exp_id"].startswith("HWCPU_") for r in V2)
O["run_hours"] = sum(r["wall_clock_s"] for r in V2 + P3 + P3B if not r["exp_id"].startswith("HWCPU_")) / 3600   # GPU hours only
json.dump(O, open(os.path.join(ROOT, "report_build", "metrics.json"), "w"), indent=1, default=float)
print("runs", O["n_runs"], "run-hours", round(O["run_hours"], 1))
