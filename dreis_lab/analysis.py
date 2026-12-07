"""Aggregation of finished runs and paper comparisons (used by the notebooks' REPORT cells and locally)."""
from __future__ import annotations

import csv
import glob
import json
import math
import os

from .config import PAPER_ISO, PAPER_TABLE2, PAPER_TABLE3


def _num(v):
    try:
        f = float(v)
        return f
    except (TypeError, ValueError):
        return v


def load_runs(root="results"):
    runs = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "seed*", "final.json"))):
        d = os.path.dirname(f)
        with open(f) as fh:
            r = json.load(fh)
        log = []
        if os.path.exists(os.path.join(d, "log.csv")):
            with open(os.path.join(d, "log.csv")) as fh:
                log = [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(fh)]
        r["log"], r["dir"] = log, d
        runs.append(r)
    return runs


def converged_mean(log, key, frac=0.2):
    vals = [row[key] for row in log[-max(1, int(len(log) * frac)):] if isinstance(row.get(key), float) and not math.isnan(row[key])]
    return sum(vals) / len(vals) if vals else None


def _get(runs, exp, setting, seed=None):
    for r in runs:
        if r["exp_id"] == exp and r["setting"] == setting and (seed is None or r["seed"] == seed):
            return r
    return None


def fmt(x, spec=".3e"):
    return "-" if x is None else (format(x, spec) if isinstance(x, (int, float)) else str(x))


def p3_tables(runs, seed=2000, settings=("allen_cahn", "burgers", "kdv", "schrodinger", "vcms_fl", "vcms_sd")):
    lines = ["## A. Accuracy vs paper Table 2 (L2RE / MAE / ME)",
             "setting | Uniform ours | Uniform paper | DREIS ours | DREIS paper | gain ours (U/D, medians) | gain paper (U/D) | DREIS K20 ours"]
    for s in settings:
        u, d, d20 = _get(runs, "E0", s, seed), _get(runs, "E1", s, seed), _get(runs, "E12a", s, seed)
        pu, pd = PAPER_TABLE2["Uniform"][s], PAPER_TABLE2["DREIS"][s]
        tri = lambda r: (f"{fmt(r['final']['l2re'], '.2e')} (med {fmt(robust(r), '.2e')})/" +
                         "/".join(fmt(r["final"][k], ".2e") for k in ("mae", "me"))) if r else "-"
        g_ours = robust(u) / robust(d) if u and d and robust(u) and robust(d) else (u["final"]["l2re"] / d["final"]["l2re"] if u and d else None)
        lines.append(f"{s} | {tri(u)} | {pu[0]:.2e}/{pu[1]:.2e}/{pu[2]:.2e} | {tri(d)} | {pd[0]:.2e}/{pd[1]:.2e}/{pd[2]:.2e} | "
                     f"{fmt(g_ours, '.2f')} | {pu[0] / pd[0]:.2f} | {tri(d20)}")
    lines += ["", "## B. Mechanism vs paper Table 3 (E1, mean over last 20% of training)",
              "setting | r_pS ours | r_pS paper | top10 ours | top10 paper | leaves"]
    for s in settings:
        d = _get(runs, "E1", s, seed)
        if d:
            lines.append(f"{s} | {fmt(converged_mean(d['log'], 'r_pS'), '.3f')} | {PAPER_TABLE3[s][0]:.3f} | "
                         f"{fmt(converged_mean(d['log'], 'top10_share'), '.2f')} | {PAPER_TABLE3[s][1]:.2f} | {d['grid'].get('leaf_count')}")
    lines += ["", "## C. Iso-accuracy vs paper Tables 4-5 (training loss < eps for 90/100 steps): T seconds / N iters",
              "setting K | eps | ours T/N | paper T/N"]
    for (s, k), (pT, pN) in PAPER_ISO.items():
        r = _get(runs, "E1" if k == "K1" else "E12a", s, seed)
        for i, eps in enumerate(("0.01", "0.001", "0.0001")):
            o = (r or {}).get("iso_loss", {}).get(eps) if r else None
            ours = f"{o['seconds']:.0f}/{o['iters']}" if o else (">max" if r else "-")
            paper = f"{pT[i]:.0f}/{pN[i]}" if pT[i] is not None else ">max"
            lines.append(f"{s} {k} | {eps} | {ours} | {paper}")
    lines += ["", "## D. Cost (E1): wall-clock s, probe residual evals, train residual evals, final val_residual"]
    for s in settings:
        d = _get(runs, "E1", s, seed)
        if d:
            lines.append(f"{s} | {d['wall_clock_s']:.0f} | {d['probe_evals']} | {d['train_evals']} | {fmt(d['final'].get('val_residual'))}")
    return "\n".join(lines)


def tune_table(runs, settings=("burgers", "vcms_sd"), seed=1999):
    """P3b: ranks the tuning grid by held-out residual (median over the last 20%); L2RE shown for information only."""
    from .experiments import TUNE_IDS
    ids = ["T_uniform"] + TUNE_IDS
    lines = ["## P3b tuning (seed %d). Selection criterion: val_residual (median last 20%%), lower is better" % seed,
             "config | " + " | ".join(f"{s} val_res / L2RE med / top10" for s in settings) + " | geo-mean val_res ratio vs best"]
    table = {}
    for i in ids:
        row = []
        for s in settings:
            r = _get(runs, i, s, seed)
            if r:
                rb = r.get("robust_last20") or {}
                row.append((rb.get("val_residual"), rb.get("l2re"), converged_mean(r["log"], "top10_share")))
            else:
                row.append((None, None, None))
        table[i] = row
    best = [min((table[i][k][0] for i in TUNE_IDS if table[i][k][0] is not None), default=None) for k in range(len(settings))]
    scores = {}
    for i in ids:
        vals = [table[i][k][0] / best[k] for k in range(len(settings)) if table[i][k][0] is not None and best[k]]
        scores[i] = math.exp(sum(math.log(v) for v in vals) / len(vals)) if len(vals) == len(settings) else None
    for i in ids:
        cells = " | ".join(f"{fmt(v)} / {fmt(l)} / {fmt(t, '.2f')}" for v, l, t in table[i])
        lines.append(f"{i} | {cells} | {fmt(scores[i], '.3f')}")
    ranked = sorted((v, i) for i, v in scores.items() if v is not None and i != "T_uniform")
    if ranked:
        lines.append(f"SELECTED (lowest geo-mean held-out residual): {ranked[0][1]}")
    return "\n".join(lines)


def me_interior(run, t_min=0.05):
    """Max error excluding the initial layer t < t_min (VCMS: IC perturbation / source onset dominate ME)."""
    import numpy as np
    f = os.path.join(run["dir"], "pred_final.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    err = np.sqrt(((z["pred"].astype(float) - z["ref"].astype(float)) ** 2).sum(-1))
    m = z["t"] >= t_min
    return float(err[m].max())


def robust(run, key="l2re"):
    return (run.get("robust_last20") or {}).get(key)


def p4_table(runs, settings=("vcms_sd", "burgers"), seed=2000, exps=("E0", "E1", "E2", "E3", "E4", "E5")):
    lines = ["## P4 main comparison (seed %d). L2RE final / median-last-20%%, MAE, ME, ME(t>=0.05), grid and cost" % seed,
             "setting | exp | L2RE final | L2RE med | MAE | ME | ME t>=.05 | gain vs E1 (med) | leaves | depth | refined area | mass refined | top10 | band P/R | centroid err | time s"]
    for s in settings:
        base = _get(runs, "E1", s, seed)
        for e in exps:
            r = _get(runs, e, s, seed)
            if not r:
                continue
            g = r.get("grid") or {}
            gain = robust(base) / robust(r) if base and robust(r) else None
            bp = f"{fmt(g.get('band_precision'), '.2f')}/{fmt(g.get('band_recall'), '.2f')}" if g.get("band_precision") is not None else "-"
            lines.append(f"{s} | {e} | {fmt(r['final']['l2re'])} | {fmt(robust(r))} | {fmt(r['final']['mae'])} | {fmt(r['final']['me'])} | "
                         f"{fmt(me_interior(r))} | {fmt(gain, '.2f')} | {g.get('leaf_count', '-')} | {g.get('max_depth', '-')} | "
                         f"{fmt(g.get('refined_area_frac'), '.3f')} | {fmt(g.get('mass_refined'), '.3f')} | {fmt(g.get('top10_share'), '.2f')} | "
                         f"{bp} | {fmt(g.get('centroid_err'), '.3f')} | {r['wall_clock_s']:.0f}")
    return "\n".join(lines)


def region_metrics(run):
    """Pre-registered region metrics (decided before the multi-seed runs).
    VCMS: L2RE and MAE on t >= 0.05 (excludes the initial layer), RMSE inside the 3-sigma source band (t >= 0.05).
    Burgers: RMSE at the shock (|x| <= 0.05) and outside it."""
    import numpy as np
    from .pdes import VCMS_PARAMS
    f = os.path.join(run["dir"], "pred_final.npz")
    if not os.path.exists(f):
        return {}
    z = np.load(f)
    err = np.sqrt(((z["pred"].astype(float) - z["ref"].astype(float)) ** 2).sum(-1))
    mag = np.sqrt((z["ref"].astype(float) ** 2).sum(-1))
    s = run["setting"]
    if s in VCMS_PARAMS:
        P = VCMS_PARAMS[s]
        m = z["t"] >= 0.05
        band = m & (np.abs(z["x"] - (P["x0"] + P["v"] * z["t"])) <= 3 * P["sigma"])
        return {"l2re_t05": float(np.linalg.norm(err[m]) / np.linalg.norm(mag[m])), "mae_t05": float(err[m].mean()),
                "band_rmse": float(np.sqrt((err[band] ** 2).mean()))}
    if s in ("burgers", "burgers_sharp"):
        sh = np.abs(z["x"]) <= 0.05
        return {"shock_rmse": float(np.sqrt((err[sh] ** 2).mean())), "outside_rmse": float(np.sqrt((err[~sh] ** 2).mean()))}
    return {}


def multiseed_table(runs, settings=("vcms_sd", "burgers"), exps=("E0", "E1", "E3", "E4", "E5"), ref="E1"):
    """Mean +- sd over seeds, paired geometric-mean ratio vs `ref` (>1 = better than ref) and win count."""
    import numpy as np
    metrics = {"vcms_sd": ["l2re_med", "l2re_t05", "band_rmse", "mae_t05"], "vcms_fl": ["l2re_med", "l2re_t05", "band_rmse", "mae_t05"],
               "burgers": ["l2re_med", "shock_rmse", "outside_rmse", "mae"]}
    lines = ["## Multi-seed comparison. cell = mean +- sd over seeds [paired ratio vs %s (geo-mean, >1 better), wins/n]" % ref]
    for s in settings:
        ms = metrics.get(s, ["l2re_med", "mae"])
        lines.append(f"### {s}")
        lines.append("exp | n seeds | mean leaves | " + " | ".join(ms))
        vals = {}
        for e in exps:
            for r in runs:
                if r["exp_id"] == e and r["setting"] == s:
                    rm = region_metrics(r)
                    v = {"l2re_med": robust(r), "mae": r["final"]["mae"], **rm}
                    vals.setdefault(e, {})[r["seed"]] = v
        for e in exps:
            if e not in vals:
                continue
            seeds = sorted(vals[e])
            cells = []
            for m in ms:
                x = np.array([vals[e][sd].get(m) for sd in seeds if vals[e][sd].get(m) is not None], float)
                cell = f"{x.mean():.3e} +- {x.std(ddof=1) if len(x) > 1 else 0:.1e}" if len(x) else "-"
                if e != ref and ref in vals:
                    common = [sd for sd in seeds if sd in vals[ref] and vals[ref][sd].get(m) and vals[e][sd].get(m)]
                    if common:
                        rat = np.array([vals[ref][sd][m] / vals[e][sd][m] for sd in common])
                        cell += f" [{np.exp(np.log(rat).mean()):.2f}, {int((rat > 1).sum())}/{len(common)}]"
                cells.append(cell)
            lv = [r["grid"].get("leaf_count") for r in runs if r["exp_id"] == e and r["setting"] == s and (r.get("grid") or {}).get("leaf_count")]
            lines.append(f"{e} | {len(seeds)} | {sum(lv) / len(lv) if lv else 0:.0f} | " + " | ".join(cells))
    lines.append("Decision rule (pre-registered): improvement claimed only if geo-mean ratio > 1.10 AND wins >= 4 of 5 seeds.")
    return "\n".join(lines)


def option1_report(runs, settings=("vcms_sd", "burgers")):
    """Coarse-grid test + E6 control with the decision rules fixed before the runs (2026-09-30)."""
    parts = ["# Option 1: coarse-start test and concentration control (E6)",
             multiseed_table(runs, settings, exps=("C1", "C3", "E1", "E3", "E4"), ref="C1").replace("## Multi-seed", "## (a) vs C1 (fixed, coarse)"),
             multiseed_table(runs, settings, exps=("C1", "C3", "E1", "E3"), ref="E1").replace("## Multi-seed", "## (b) vs E1 (fixed, paper grid)"),
             multiseed_table(runs, settings, exps=("E5", "E6", "E1"), ref="E5").replace("## Multi-seed", "## (c) vs E5 (literal V1)"),
             """## Pre-registered decision rules
R1 coarse grid hurts fixed DREIS: C1 worse than E1 on l2re_med (ratio vs E1 < 0.90, >= 4/5 seeds).
R2 our method rescues the coarse start: C3 better than C1 (ratio vs C1 > 1.10, >= 4/5) AND C3 within 10% of E1
   (ratio vs E1 >= 0.90) with mean leaves <= paper-grid cell count.
   R1 and R2 true  -> method useful (no need to hand-tune the grid).  R1 false -> resolution irrelevant here.
R3 E5's gain is concentration: E6 within 10% of E5 on l2re_med (ratio vs E5 in [0.90, 1.10]) on Burgers."""]
    return "\n\n".join(parts)


def _paired(runs, s, a, b, metric="l2re_med"):
    """Geo-mean over common seeds of metric(b)/metric(a) (>1 means a is better), wins of a, n."""
    import numpy as np

    def get(e):
        out = {}
        for r in runs:
            if r["exp_id"] == e and r["setting"] == s:
                v = (robust(r) if metric == "l2re_med" else robust(r, metric) if metric == "param_err"
                     else region_metrics(r).get(metric))
                if v:
                    out[r["seed"]] = v
        return out

    va, vb = get(a), get(b)
    common = sorted(set(va) & set(vb))
    if not common:
        return None, 0, 0
    rat = np.array([vb[k] / va[k] for k in common])
    return float(np.exp(np.log(rat).mean())), int((rat > 1).sum()), len(common)


def coarse_verdict(runs, s, coarse="C1", ours="C3", ref="E1", paper_cells=None):
    """Pre-registered R1/R2 on l2re_med. Wins needed: all seeds when n <= 3, else n - 1."""
    need = lambda n: n if n <= 3 else n - 1
    r1, w1, n1 = _paired(runs, s, ref, coarse)       # >1: paper grid better than coarse fixed
    r2, w2, n2 = _paired(runs, s, ours, coarse)      # >1: ours better than coarse fixed
    r3, _, _ = _paired(runs, s, ours, ref)           # >1: ours better than paper grid
    lv = [r["grid"].get("leaf_count") for r in runs if r["exp_id"] == ours and r["setting"] == s and (r.get("grid") or {}).get("leaf_count")]
    leaves = sum(lv) / len(lv) if lv else None
    if None in (r1, r2, r3):
        return f"{s} [{coarse}->{ours}]: incomplete data"
    R1 = r1 > 1 / 0.9 and w1 >= need(n1)
    R2 = r2 > 1.10 and w2 >= need(n2) and r3 >= 0.90 and (paper_cells is None or (leaves or 0) <= paper_cells)
    verdict = "METHOD USEFUL (R1 and R2)" if R1 and R2 else ("resolution irrelevant here (R1 false)" if not R1 else "no rescue (R1 true, R2 false)")
    return (f"{s} [{coarse}->{ours}]: paper grid vs coarse fixed {r1:.2f} ({w1}/{n1}) R1={R1} | ours vs coarse fixed {r2:.2f} ({w2}/{n2}) | "
            f"ours vs paper grid {r3:.2f} | leaves {leaves:.0f} of paper {paper_cells} | R2={R2} -> {verdict}")


def option2_report(runs):
    from .config import SETTINGS
    four = ("allen_cahn", "schrodinger", "vcms_fl", "kdv")
    parts = ["# Notebook 07: coarse-start test on the remaining settings + 4x-coarser Burgers",
             multiseed_table(runs, four, exps=("C1", "C3", "E1"), ref="C1").replace("## Multi-seed", "## (a) 2x coarser start, vs C1"),
             multiseed_table(runs, ("burgers",), exps=("C1q", "C3q", "C1", "C3", "E1"), ref="C1q").replace("## Multi-seed", "## (b) Burgers 4x coarser start, vs C1q")]
    v = ["## Automatic verdicts (pre-registered rules R1/R2 on l2re_med; ratio > 1 = first-named is better)"]
    for s in four + ("burgers",):
        v.append(coarse_verdict(runs, s, "C1", "C3", "E1", SETTINGS[s]["grid_nx"] * SETTINGS[s]["grid_nt"]))
    v.append(coarse_verdict(runs, "burgers", "C1q", "C3q", "E1", 625))
    v.append("Predictions registered before running: rescue expected where difficulty is localized (Schrodinger, Allen-Cahn "
             "interfaces, Burgers 4x); no rescue expected where error is diffuse or initial-layer dominated (KdV, VCMS-FL).")
    parts.append("\n".join(v))
    return "\n\n".join(parts)


def option3_report(runs):
    """Notebook 08: confirmation on fresh seeds, probe-coverage mechanism test, Schrodinger 4x-coarse start."""
    import math
    fresh = [r for r in runs if r["seed"] >= 2005]
    old = [r for r in runs if 2000 <= r["seed"] <= 2004]
    parts = ["# Notebook 08: confirmation, mechanism, generality",
             multiseed_table(fresh, ("burgers",), exps=("C1q", "C3q", "E4", "E1"), ref="E1").replace("## Multi-seed", "## (a) Burgers, FRESH seeds 2005-2009, vs E1"),
             multiseed_table(old, ("burgers",), exps=("E1", "M1", "C3q"), ref="E1").replace("## Multi-seed", "## (b) Burgers seeds 2000-2004: probe-coverage test, vs E1"),
             multiseed_table(runs, ("schrodinger",), exps=("C1q", "C3q", "C1", "C3", "E1"), ref="E1").replace("## Multi-seed", "## (c) Schrodinger 4x coarser start, vs E1")]
    v = ["## Automatic verdicts (pre-registered 2026-10-01)"]
    r, w, n = _paired(fresh, "burgers", "C3q", "E1")
    if r:
        v.append(f"V1 confirmation: C3q vs E1 on fresh seeds {r:.2f} ({w}/{n}) -> "
                 + ("CONFIRMED (>1.10 and >= 4/5)" if r > 1.10 and w >= max(1, n - 1) else "NOT confirmed"))
    rm, wm, nm = _paired(old, "burgers", "M1", "E1")
    rc, _, _ = _paired(old, "burgers", "C3q", "E1")
    if rm and rc:
        closed = math.log(rm) / math.log(rc) if rc > 1 else float("nan")
        v.append(f"V2 mechanism: M1 (probe all regions) vs E1 {rm:.2f} ({wm}/{nm}); C3q vs E1 {rc:.2f}; share of C3q gain "
                 f"reproduced by full probe coverage = {closed:.0%} -> "
                 + ("coverage explains most of it (>= 50%)" if closed >= 0.5 else "geometry matters beyond coverage (< 50%)"))
    rs, ws, ns = _paired(runs, "schrodinger", "C3q", "E1")
    if rs:
        v.append(f"V3 Schrodinger: C3q vs E1 {rs:.2f} ({ws}/{ns}) -> "
                 + ("generalises (>1.10 and all seeds)" if rs > 1.10 and ws == ns else "does not meet the bar"))
    parts.append("\n".join(v))
    return "\n\n".join(parts)


def option4_report(runs):
    """Notebook 09: probe coverage and probe reuse on Burgers, seeds 2000-2009 (rules fixed 2026-10-04)."""
    b = [r for r in runs if r["setting"] == "burgers" and 2000 <= r["seed"] <= 2009]
    fresh = [r for r in b if r["seed"] >= 2005]
    exps = ("E1", "M1", "E1R", "M1R", "C3q", "C3c", "C3cR")
    parts = ["# Notebook 09: probe coverage and probe reuse (Burgers, 10 seeds)",
             multiseed_table(b, ("burgers",), exps=exps, ref="E1").replace("## Multi-seed", "## (a) all seeds 2000-2009, vs E1 (paper)"),
             multiseed_table(b, ("burgers",), exps=("M1", "M1R", "C3c", "C3cR"), ref="M1").replace("## Multi-seed", "## (b) vs M1 (full-coverage fixed DREIS)")]
    v = ["## Automatic verdicts (pre-registered: ratio vs E1 > 1.10 AND wins >= 8/10 on l2re_med)"]
    r, w, n = _paired(fresh, "burgers", "M1", "E1")
    if r:
        v.append(f"M1 confirmation on fresh seeds 2005-2009: {r:.2f} ({w}/{n}) -> " + ("CONFIRMED" if r > 1.10 and w >= 4 else "NOT confirmed"))
    for e in exps[1:]:
        r, w, n = _paired(b, "burgers", e, "E1")
        if r:
            ok = r > 1.10 and w >= max(1, n - 2) and n >= 10
            v.append(f"{e} vs E1 (all seeds): {r:.2f} ({w}/{n}) -> " + ("IMPROVEMENT" if ok else ("not enough seeds" if n < 10 else "no improvement")))
    parts.append("\n".join(v))
    return "\n\n".join(parts)


# Notebook 10 grid-sensitivity study: grid factor relative to the paper grid for every config in the sweep.
GRID_SWEEP = {"fixed": {"C1q": 0.25, "C1": 0.5, "E1": 1, "E4": 2, "F1": 4},
              "ours": {"C3q": 0.25, "C3": 0.5, "E3": 1, "F3": 2, "F3m": 2}}


def _need(n):
    """Wins required with n seeds: all when n <= 3, else 4/5, 8/10."""
    return n if n <= 3 else n - n // 5


def grid_sensitivity_report(runs, settings=("burgers", "schrodinger")):
    """Notebook 10 (rules fixed 2026-10-12, before any run), on l2re_med.
    S1 fixed DREIS is grid-sensitive: over the fixed grids at 1/4, 1/2, 1, 2x the paper grid, the worst geometric-mean
       error is >= 1.30x the best.
    S2 ours is robust: from EVERY start (1/4, 1/2, 1, 2x; split only), ours is within 10% of the best fixed grid
       (paired geo-mean ratio best_fixed/ours >= 1/1.10).
    S3 too-fine start: F3m (merging) beats F3 (split only) by > 1.10 with _need(n) wins -> merging rescues it.
    S4 too-fine fixed grid (Burgers): E1 beats F1 by > 1/0.90 with _need(n) wins -> an over-fine fixed grid hurts."""
    import numpy as np
    from .config import SETTINGS
    parts = ["# Notebook 10: grid-sensitivity study (fixed DREIS vs ours, coarse to fine)"]
    verdicts = ["## Automatic verdicts (pre-registered 2026-10-12; ratio > 1 = first-named is better)"]
    for s in settings:
        rs = [r for r in runs if r["setting"] == s and r["seed"] >= 2000 and robust(r)]
        nx, nt = SETTINGS[s]["grid_nx"], SETTINGS[s]["grid_nt"]
        stats = {}
        for fam, cfgs in GRID_SWEEP.items():
            for e, f in cfgs.items():
                v = {r["seed"]: robust(r) for r in rs if r["exp_id"] == e}
                if v:
                    lv = [(r.get("grid") or {}).get("leaf_count") for r in rs if r["exp_id"] == e]
                    lv = [x for x in lv if x]
                    x = np.array(list(v.values()))
                    stats[e] = dict(fam=fam, f=f, n=len(v), gm=float(np.exp(np.log(x).mean())), mean=float(x.mean()),
                                    sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0, leaves=sum(lv) / len(lv) if lv else None)
        if not stats:
            continue
        core = lambda fam: {e: st for e, st in stats.items() if st["fam"] == fam and st["f"] <= 2 and e != "F3m"}
        fixed = core("fixed")
        best = min(fixed, key=lambda e: fixed[e]["gm"]) if fixed else None
        lines = [f"## {s} (paper grid {nx}x{nt}; best fixed grid = {best})",
                 "method | grid / start | seeds | geo-mean L2RE | mean +- sd | final cells | vs best fixed [paired ratio, wins/n]"]
        for e, st in sorted(stats.items(), key=lambda kv: (kv[1]["fam"] != "fixed", kv[1]["f"], kv[0])):
            g = f"{max(1, int(nx * st['f']))}x{max(1, int(nt * st['f']))}"
            g = g if st["fam"] == "fixed" else "from " + g + (" + merge" if e == "F3m" else "")
            r, w, n = _paired(rs, s, e, best) if best and e != best else (None, 0, 0)
            lines.append(f"{e} ({st['fam']}) | {g} | {st['n']} | {st['gm']:.3e} | {st['mean']:.3e} +- {st['sd']:.1e} | "
                         f"{fmt(st['leaves'], '.0f')} | " + (f"[{r:.2f}, {w}/{n}]" if r else "-"))
        parts.append("\n".join(lines))
        ours = core("ours")
        if len(fixed) < 4 or len(ours) < 4 or min(st["n"] for st in {**fixed, **ours}.values()) < 5:
            verdicts.append(f"{s}: incomplete (need all 4 fixed grids and 4 starts with >= 5 seeds each)")
        else:
            worst = max(fixed, key=lambda e: fixed[e]["gm"])
            spread = fixed[worst]["gm"] / fixed[best]["gm"]
            S1 = spread >= 1.30
            rat = {e: _paired(rs, s, e, best)[0] for e in ours}
            fails = [e for e, r in rat.items() if r is None or r < 1 / 1.10]
            S2 = not fails
            verdicts.append(f"{s} S1: fixed worst ({worst}) / best ({best}) = {spread:.2f} -> " + ("grid-sensitive (>= 1.30)" if S1 else "NOT grid-sensitive"))
            verdicts.append(f"{s} S2: ours vs best fixed per start: " + ", ".join(f"{e} {r:.2f}" for e, r in rat.items())
                            + " -> " + ("all within 10%" if S2 else f"outside 10%: {', '.join(fails)}"))
            verdicts.append(f"{s} => " + ("ROBUSTNESS CLAIM SUPPORTED (S1 and S2)" if S1 and S2 else
                                          ("fixed DREIS is not grid-sensitive here (S1 false)" if not S1 else "robustness NOT supported (S2 false)")))
        r, w, n = _paired(rs, s, "F3", "E4")
        if r:
            verdicts.append(f"{s} too-fine start: ours from 2x finer (F3) vs fixed 2x finer (E4) {r:.2f} ({w}/{n})")
        r, w, n = _paired(rs, s, "F3m", "F3")
        if r:
            ok = r > 1.10 and w >= _need(n)
            verdicts.append(f"{s} S3: merging F3m vs F3 {r:.2f} ({w}/{n}) -> " + ("merging RESCUES the too-fine start" if ok else "merging does not help (rule not met)"))
        r, w, n = _paired(rs, s, "E1", "F1")
        if r:
            ok = r > 1 / 0.90 and w >= _need(n)
            verdicts.append(f"{s} S4: paper grid E1 vs 4x finer fixed F1 {r:.2f} ({w}/{n}) -> " + ("over-fine fixed grid HURTS" if ok else "over-fine fixed grid does not clearly hurt"))
    parts.append("\n".join(verdicts))
    parts.append("Predictions registered before running: S1 true on Burgers (6x6 is 1.77x worse than 25x25 so far), uncertain on "
                 "Schrodinger (spread only 1.12 on 3 seeds so far); S2 true "
                 "for the 1/4-1 starts, uncertain from 2x finer (fixed 50x50 was 0.86x of the paper grid and split-only "
                 "cannot coarsen); merging (F3m) expected to coarsen smooth regions back toward the paper grid.")
    return "\n\n".join(parts)


def ablation_report(runs, seeds=range(2010, 2015)):
    """Notebook 11 (rules fixed 2026-10-12, before any run): ablation of C3q (ours from 6x6) on Burgers, l2re_med.
    New seeds 2010-2014 for every variant AND for C3q/C1q: C3q was lucky on 2000-2004 (the retracted 1.19x) and
    unlucky on 2005-2009, so either old block would bias the paired comparisons.
    Per variant v, paired over seeds:
      MATTERS      C3q beats v by > 1.10 with _need(n) wins (4/5): the removed/changed piece contributes.
      BETTER       v beats C3q by > 1.10 with _need(n) wins: candidate improvement, must be confirmed on fresh seeds.
      no effect    otherwise (with 5 seeds, effects below ~20% are not detectable).
    'rescue kept' = log(v vs C1q) / log(C3q vs C1q): 100% = full 6x6 rescue, 0% = no better than fixed 6x6."""
    import math

    import numpy as np
    from .experiments import ABLATIONS, DESCRIPTIONS
    rs = [r for r in runs if r["setting"] == "burgers" and r["seed"] in set(seeds) and robust(r)]
    rc, _, _ = _paired(rs, "burgers", "C3q", "C1q")
    lines = ["# Notebook 11: ablation of our method from the 6x6 start (Burgers, seeds %d-%d)" % (min(seeds), max(seeds)),
             "variant | change | seeds | geo-mean L2RE | final cells | vs C3q [ratio > 1 = variant better, wins/n] | rescue kept"]
    verdicts = ["## Automatic verdicts (pre-registered 2026-10-12)"]
    groups = {"(a) components": [], "(b) settings": [], "(c) children per split": []}
    for e in ["C1q", "C3q"] + list(ABLATIONS):
        v = [robust(r) for r in rs if r["exp_id"] == e]
        if not v:
            continue
        lv = [(r.get("grid") or {}).get("leaf_count") for r in rs if r["exp_id"] == e]
        lv = [x for x in lv if x]
        r, w, n = _paired(rs, "burgers", e, "C3q") if e != "C3q" else (None, 0, 0)
        rv, _, _ = _paired(rs, "burgers", e, "C1q") if e != "C1q" else (1.0, 0, 0)
        kept = math.log(rv) / math.log(rc) if rc and rc > 1 and rv else None
        lines.append(f"{e} | {DESCRIPTIONS.get(e, '')} | {len(v)} | {np.exp(np.log(v).mean()):.3e} | {fmt(sum(lv) / len(lv) if lv else None, '.0f')} | "
                     + (f"[{r:.2f}, {w}/{n}]" if r else "-") + f" | {fmt(kept, '.0%')}")
        if e in ABLATIONS and r:
            if 1 / r > 1.10 and (n - w) >= _need(n):
                tag = "MATTERS (this change hurts)"
            elif r > 1.10 and w >= _need(n):
                tag = "BETTER than ours -> confirm on fresh seeds before claiming"
            else:
                tag = "no measurable effect"
            g = "(c) children per split" if e.startswith("A_b") else ("(b) settings" if e in ("A_th1.5", "A_th3", "A_KG100", "A_KG2000", "A_skm") else "(a) components")
            groups[g].append(f"{e} {r:.2f} ({w}/{n}) -> {tag}")
    for g, items in groups.items():
        if items:
            verdicts.append(f"{g}:\n  " + "\n  ".join(items))
    verdicts.append("Predictions registered before running: A_lit hurts (mass amplification compounds over 3 levels); A_b2t "
                    "hurts (refines time, but the Burgers shock is a static line in x); A_b2x matches the quadtree with fewer "
                    "cells; contact weights, persistence and the settings in (b) have no measurable effect at 5 seeds.")
    return "\n".join(lines) + "\n\n" + "\n".join(verdicts)


DIRECTION_PAIRS = {"D3q": ("C3q", "C1q", 0.25), "D3": ("E3", "E1", 1)}     # adaptive: (quadtree, fixed same start, factor)


def direction_report(runs, settings=("burgers", "schrodinger")):
    """Notebook 12 (rules fixed 2026-10-14, before any run): direction-adaptive splitting (D) vs the quadtree (Q) from
    the same start, on l2re_med. Ratios > 1 = first-named better. Burgers seeds 2000-2009, Schrodinger 2000-2004.
    R1 accuracy kept:  D vs Q paired geo-mean ratio >= 1/1.10 (D at most 10% worse), on every PDE and start.
    R2 fewer cells:    cells added by refinement (final - start) of D <= 0.60 x those of Q, on every PDE and start.
    R3 rescue kept:    D3q beats fixed same start (C1q) by > 1.10 with _need(n) wins, on every PDE.
    BETTER:            D beats Q by > 1.10 with _need(n) wins (not predicted; would need fresh seeds to confirm).
    ADOPT direction-adaptive splitting as the default iff R1, R2 and R3 all hold."""
    import numpy as np
    from .config import SETTINGS
    parts = ["# Notebook 12: direction-adaptive splitting (D) vs quadtree 2x2 (Q)"]
    verdicts = ["## Automatic verdicts (pre-registered 2026-10-14; ratio > 1 = first-named is better)"]
    ok_all, complete = True, True
    for s in settings:
        rs = [r for r in runs if r["setting"] == s and r["seed"] >= 2000 and robust(r)]
        nx, nt = SETTINGS[s]["grid_nx"], SETTINGS[s]["grid_nt"]
        lines = [f"## {s}", "method | start | seeds | geo-mean L2RE | final cells | cells added | splits x / t / both "
                 "| wall s | vs quadtree [ratio, wins/n]"]
        for d, (q, fx, f) in DIRECTION_PAIRS.items():
            start = max(1, int(nx * f)) * max(1, int(nt * f))
            st = {}
            for e in (fx, q, d):
                rr = [r for r in rs if r["exp_id"] == e]
                if not rr:
                    continue
                g = [r.get("grid") or {} for r in rr]
                lv = [x.get("leaf_count") for x in g if x.get("leaf_count")]
                sh = np.array([[x.get(k) or 0 for k in ("split_x", "split_t", "split_xt")] for x in g]).sum(0)
                st[e] = dict(n=len(rr), gm=float(np.exp(np.mean(np.log([robust(r) for r in rr])))),
                             cells=float(np.mean(lv)) if lv else None, wall=float(np.mean([r["wall_clock_s"] for r in rr])),
                             shapes=sh if e == d and sh.sum() else None)
                st[e]["added"] = st[e]["cells"] - start if st[e]["cells"] is not None else None
                r_, w_, n_ = _paired(rs, s, e, q) if e != q else (None, 0, 0)
                shp = "-" if st[e]["shapes"] is None else " / ".join(f"{v / sh.sum():.0%}" for v in sh)
                lines.append(f"{e} | {max(1, int(nx * f))}x{max(1, int(nt * f))} | {len(rr)} | {st[e]['gm']:.3e} | "
                             f"{fmt(st[e]['cells'], '.0f')} | {fmt(st[e]['added'], '.0f')} | {shp} | {st[e]['wall']:.0f} | "
                             + (f"[{r_:.2f}, {w_}/{n_}]" if r_ else "-"))
            if d not in st or q not in st:
                verdicts.append(f"{s} {d}: incomplete"); complete = False
                continue
            r1, w1, n1 = _paired(rs, s, d, q)
            R1 = r1 is not None and r1 >= 1 / 1.10
            R2 = st[d]["added"] is not None and st[q]["added"] and st[d]["added"] <= 0.60 * st[q]["added"]
            better = r1 is not None and r1 > 1.10 and w1 >= _need(n1)
            verdicts.append(f"{s} {d} vs {q}: R1 {r1:.2f} ({w1}/{n1}) -> " + ("accuracy kept" if R1 else "WORSE by > 10%")
                            + f"; R2 cells added {st[d]['added']:.0f} vs {st[q]['added']:.0f} "
                            f"({st[d]['added'] / st[q]['added']:.2f}x) -> " + ("fewer cells" if R2 else "NOT <= 0.60x")
                            + ("; BETTER than quadtree -> confirm on fresh seeds" if better else ""))
            ok_all &= R1 and R2
            if d == "D3q":
                r3, w3, n3 = _paired(rs, s, d, fx)
                R3 = r3 is not None and r3 > 1.10 and w3 >= _need(n3)
                verdicts.append(f"{s} {d} vs fixed {fx}: R3 {fmt(r3, '.2f')} ({w3}/{n3}) -> " + ("coarse-grid rescue kept" if R3 else "rescue NOT kept"))
                ok_all &= R3
        parts.append("\n".join(lines))
    verdicts.append("=> " + ("incomplete data" if not complete else
                             "ADOPT direction-adaptive splitting (R1, R2, R3 hold)" if ok_all else "do NOT adopt (a rule failed)"))
    verdicts.append("Predictions registered before running (from an offline check of the rule on the trained C3q models): "
                    "Burgers splits mostly along x (>= 60% x-only, <= 5% t-only) and R1-R3 hold with roughly half the added "
                    "cells; Schrodinger splits are mixed (about 60% x-only, 35% both), R1 and R3 hold, R2 is uncertain. "
                    "Not predicted: an accuracy gain over the quadtree (A_b2x matched it with fewer cells on Burgers).")
    parts.append("\n".join(verdicts))
    return "\n\n".join(parts)


def _subset(runs, s, seeds):
    return [r for r in runs if r["setting"] == s and r["seed"] in set(seeds) and robust(r)]


def _cells(runs, e, s, seeds):
    import numpy as np
    v = [(r.get("grid") or {}).get("leaf_count") for r in _subset(runs, s, seeds) if r["exp_id"] == e]
    v = [x for x in v if x]
    return float(np.mean(v)) if v else None


def _pair_line(runs, s, a, b, seeds, metric="l2re_med"):
    r, w, n = _paired(_subset(runs, s, seeds), s, a, b, metric)
    return (r, w, n), (f"{fmt(r, '.3f')} ({w}/{n})" if r else "no common seeds")


def confirm_report(runs):
    """Notebook 13 (rules fixed 2026-10-14, after notebook 12 and before any notebook-13 run), Burgers, on l2re_med.
    Ratios > 1 = first-named better. Fresh seeds 2010-2014 were never used for direction-adaptive runs.
    C1 gain from the coarse start confirmed:   D3q vs C3q > 1.05 with >= 4/5 wins on seeds 2010-2014.
    C2 gain at equal cell budget confirmed:    D3 vs E3 > 1.05 with >= 4/5 wins on seeds 2010-2014 (both hit the cap).
    C3 ours beats the paper method (stretch):  D3q vs E1 > 1.10 with _need(n) wins over all seeds 2000-2014.
    M1 merging + direction-adaptive keeps accuracy: D3m vs F3m >= 1/1.10 (seeds 2000-2004).
    M2 ... with fewer cells: final cells of D3m <= 0.85 x F3m's."""
    import numpy as np
    s, fresh, old, allsd, mseeds = "burgers", range(2010, 2015), range(2000, 2010), range(2000, 2015), range(2000, 2005)
    out = ["# Notebook 13: direction-adaptive splitting, fresh Burgers seeds + merging", "",
           "comparison | seeds 2000-2009 (nb12) | fresh seeds 2010-2014 | pooled 2000-2014 | final cells (fresh)"]
    res = {}
    for a, b in (("D3q", "C3q"), ("D3", "E3"), ("D3q", "E1"), ("C3q", "E1"), ("D3", "E1"), ("D3q", "C1q")):
        _, t_old = _pair_line(runs, s, a, b, old)
        res[(a, b)], t_new = _pair_line(runs, s, a, b, fresh)
        res[(a, b, "all")], t_all = _pair_line(runs, s, a, b, allsd)
        out.append(f"{a} vs {b} | {t_old} | {t_new} | {t_all} | {fmt(_cells(runs, a, s, fresh), '.0f')} vs "
                   f"{fmt(_cells(runs, b, s, fresh), '.0f')}")
    (rm, wm, nm), t_m = _pair_line(runs, s, "D3m", "F3m", mseeds)
    cm, cf = _cells(runs, "D3m", s, mseeds), _cells(runs, "F3m", s, mseeds)
    out += ["", "merging (2x finer pre-split start, seeds 2000-2004) | ratio (wins) | final cells | splits / merges"]
    for e in ("F3", "F3m", "D3m"):
        g = [(r.get("grid") or {}) for r in _subset(runs, s, mseeds) if r["exp_id"] == e]
        sm = (f"{np.mean([x.get('split_total') or 0 for x in g]):.0f} / {np.mean([x.get('merge_total') or 0 for x in g]):.0f}"
              if g else "-")
        rr = _pair_line(runs, s, e, "F3m", mseeds)[1] if e != "F3m" else "-"
        out.append(f"{e} vs F3m | {rr} | {fmt(_cells(runs, e, s, mseeds), '.0f')} | {sm}")
    v = ["", "## Automatic verdicts (pre-registered 2026-10-14; ratio > 1 = first-named is better)"]
    ok = lambda t, thr, need: t[0] is not None and t[0] > thr and t[1] >= need
    r1, r2, r3 = res[("D3q", "C3q")], res[("D3", "E3")], res[("D3q", "E1", "all")]
    v.append(f"C1 D3q vs C3q fresh seeds: {fmt(r1[0], '.3f')} ({r1[1]}/{r1[2]}) -> "
             + ("CONFIRMED (> 1.05, >= 4/5)" if r1[2] == 5 and ok(r1, 1.05, 4) else "not confirmed" if r1[2] == 5 else "incomplete"))
    v.append(f"C2 D3 vs E3 fresh seeds (equal cell budget): {fmt(r2[0], '.3f')} ({r2[1]}/{r2[2]}) -> "
             + ("CONFIRMED (> 1.05, >= 4/5)" if r2[2] == 5 and ok(r2, 1.05, 4) else "not confirmed" if r2[2] == 5 else "incomplete"))
    v.append(f"C3 D3q vs paper DREIS E1, seeds 2000-2014: {fmt(r3[0], '.3f')} ({r3[1]}/{r3[2]}) -> "
             + ("BETTER than the paper method" if ok(r3, 1.10, _need(r3[2])) else "not better (rule > 1.10 with "
                f"{_need(r3[2])}/{r3[2]} wins)"))
    if rm is None or cm is None or cf is None:
        v.append("M1/M2 D3m vs F3m: incomplete")
    else:
        v.append(f"M1 D3m vs F3m: {rm:.3f} ({wm}/{nm}) -> " + ("accuracy kept" if rm >= 1 / 1.10 else "WORSE by > 10%"))
        v.append(f"M2 final cells D3m {cm:.0f} vs F3m {cf:.0f} ({cm / cf:.2f}x) -> " + ("fewer cells (<= 0.85x)" if cm <= 0.85 * cf
                                                                                         else "NOT <= 0.85x"))
    v.append("Predictions registered before running: C1 and C2 hold (nb12: 1.096 and 1.094, 10/10 each) but the true gain "
             "is likely smaller than on the selection seeds; C3 fails (nb12: 1.085, 6/10; seed spread of E1 is large); "
             "M1 holds; M2 holds (F3m adds ~900 cells by ~300 2x2 splits, direction-adaptive splits add fewer).")
    return "\n".join(out + v)


def kdv_report(runs, seeds=range(2000, 2005)):
    """Notebook 13b (rules fixed 2026-10-14, before any run): KdV from the 4x coarser start (9x7), on l2re_med.
    K1 resolution matters here: paper grid E1 beats fixed 9x7 C1q by > 1.10 on all common seeds (E1 has 2000-2002).
    K2 rescue: C3q (ours, quadtree) beats C1q by > 1.10 with >= 4/5 wins.
    K3 direction-adaptive: D3q vs C3q >= 1/1.10 and D3q beats C1q by > 1.10 with >= 4/5 wins.
    If K1 fails, KdV is insensitive to the grid at this scale and K2/K3 are reported as 'no harm' checks only."""
    s = "kdv"
    out = ["# Notebook 13b: KdV from the 4x coarser start (9x7 = 63 cells; paper grid 36x30 = 1,080)", "",
           "method | seeds | geo-mean L2RE | final cells"]
    import numpy as np
    for e in ("C1q", "C3q", "D3q", "C1", "C3", "E1"):
        rr = [r for r in _subset(runs, s, seeds) if r["exp_id"] == e]
        if rr:
            out.append(f"{e} | {len(rr)} | {np.exp(np.mean(np.log([robust(r) for r in rr]))):.3e} | "
                       f"{fmt(_cells(runs, e, s, seeds), '.0f')}")
    out += ["", "comparison | ratio (wins/n)"]
    res = {}
    for a, b in (("E1", "C1q"), ("C3q", "C1q"), ("D3q", "C3q"), ("D3q", "C1q"), ("C3q", "E1"), ("D3q", "E1")):
        res[(a, b)], t = _pair_line(runs, s, a, b, seeds)
        out.append(f"{a} vs {b} | {t}")
    v = ["", "## Automatic verdicts (pre-registered 2026-10-14; ratio > 1 = first-named is better)"]
    k1, k2, k3, k3b = res[("E1", "C1q")], res[("C3q", "C1q")], res[("D3q", "C3q")], res[("D3q", "C1q")]
    if not (k1[2] and k2[2] == 5 and k3[2] == 5):
        v.append("incomplete data")
    else:
        K1 = k1[0] > 1.10 and k1[1] == k1[2]
        v.append(f"K1 E1 vs C1q: {k1[0]:.3f} ({k1[1]}/{k1[2]}) -> " + ("resolution matters" if K1 else
                 "KdV NOT grid-sensitive at this scale (K2/K3 are no-harm checks only)"))
        v.append(f"K2 C3q vs C1q: {k2[0]:.3f} ({k2[1]}/5) -> " + ("rescue" if k2[0] > 1.10 and k2[1] >= 4 else "no rescue"))
        K3 = k3[0] >= 1 / 1.10 and k3b[0] is not None and k3b[0] > 1.10 and k3b[1] >= 4
        v.append(f"K3 D3q vs C3q {k3[0]:.3f} ({k3[1]}/5), vs C1q {fmt(k3b[0], '.3f')} ({k3b[1]}/5) -> "
                 + ("direction-adaptive rescue" if K3 else "not met"))
    v.append("Predictions registered before running: K1 holds (the 2x coarser C1 was already 1.25x worse than E1 on "
             "seeds 2000-2002); K2 uncertain (C3 vs C1 from the 2x coarser start was only 1.09, 2/3); K3: D3q within 10% "
             "of C3q.")
    return "\n".join(out + v)


INVERSE_IDS = ("I0", "I1", "I1q", "I3q", "ID3q")


def inverse_report(runs, seeds=range(2000, 2005)):
    """Notebook 14 (rules fixed 2026-10-14, before any run): inverse Burgers (nu learned from 2,000 noisy observations).
    Metrics (median of the last 20% of evaluations): u L2RE and the relative error of nu. Ratios > 1 = first better.
    J1 DREIS helps the inverse problem: I1 vs uniform I0 > 1.10 with >= 4/5 wins (u and nu reported separately).
    J2 coarse-start rescue: I3q vs fixed I1q > 1.10 with >= 4/5 wins (u and nu separately).
    J3 parity with the paper grid: I3q vs I1 >= 1/1.10 on u and on nu.
    Reported only: ID3q vs I3q."""
    import numpy as np
    s = "burgers"
    rs = _subset(runs, s, seeds)
    out = ["# Notebook 14: inverse Burgers (nu unknown; initial guess 0.05, true 0.01/pi = 3.183e-3)", "",
           "method | seeds | geo-mean u L2RE | geo-mean |nu error| | median learned nu | final cells"]
    for e in INVERSE_IDS:
        rr = [r for r in rs if r["exp_id"] == e]
        if rr:
            pe = [robust(r, "param_err") for r in rr]
            nu = [(r.get("inverse") or {}).get("final") for r in rr]
            out.append(f"{e} | {len(rr)} | {np.exp(np.mean(np.log([robust(r) for r in rr]))):.3e} | "
                       f"{np.exp(np.mean(np.log(np.maximum(pe, 1e-12)))):.2%} | {fmt(float(np.median(nu)), '.4e')} | "
                       f"{fmt(_cells(runs, e, s, seeds), '.0f')}")
    out += ["", "comparison | u L2RE ratio (wins) | nu error ratio (wins)"]
    res = {}
    for a, b in (("I1", "I0"), ("I3q", "I1q"), ("I3q", "I1"), ("ID3q", "I3q"), ("ID3q", "I1q"), ("I3q", "I0")):
        res[(a, b, "u")], tu = _pair_line(runs, s, a, b, seeds)
        res[(a, b, "nu")], tn = _pair_line(runs, s, a, b, seeds, "param_err")
        out.append(f"{a} vs {b} | {tu} | {tn}")
    v = ["", "## Automatic verdicts (pre-registered 2026-10-14; ratio > 1 = first-named is better)"]
    full = all(res[(a, b, "u")][2] == 5 for a, b in (("I1", "I0"), ("I3q", "I1q"), ("I3q", "I1")))
    if not full:
        v.append("incomplete data")
    else:
        for lab, (a, b), txt in (("J1", ("I1", "I0"), "DREIS helps"), ("J2", ("I3q", "I1q"), "coarse-start rescue")):
            for m in ("u", "nu"):
                r_, w_, _ = res[(a, b, m)]
                v.append(f"{lab}-{m} {a} vs {b}: {r_:.3f} ({w_}/5) -> " + (txt if r_ > 1.10 and w_ >= 4 else "not met"))
        for m in ("u", "nu"):
            r_, w_, _ = res[("I3q", "I1", m)]
            v.append(f"J3-{m} I3q vs I1: {r_:.3f} ({w_}/5) -> " + ("parity kept" if r_ >= 1 / 1.10 else "WORSE by > 10%"))
    v.append("Predictions registered before running: the observations carry the shock, so sampling matters less than in "
             "the forward problem: J1-u holds but well below the forward 3.1x; J1-nu uncertain; J2-u holds, J2-nu "
             "uncertain; J3 holds. Risk being tested: a wrong early nu spreads the residual and misleads the sampler. "
             "CPU check (seed 2000, I1/I3q): nu fell from 0.05 to ~0.012 by step 6,000 together with the u error, so the nu "
             "error mainly measures how sharply the shock is resolved; nu may not be fully identified by step 40,000.")
    return "\n".join(out + v)



def polish_report(runs, seeds=range(2000, 2005)):
    """Notebook 14b (rules fixed 2026-10-15, before any run): L-BFGS polishing of the notebook-14 inverse runs.
    X = Adam-only run (notebook 14), XL = the same run after L-BFGS on a fixed collocation set drawn from X's final
    sampling distribution. Metrics as in notebook 14 (u L2RE, relative error of nu). Ratios > 1 = first-named better.
    P1 polishing helps: XL vs X on the nu error > 1.10 with >= 4/5 wins, for every method.
    P2 nu identified: geo-mean nu error <= 5% for both I1L (paper) and I3qL (ours).
    J1L / J2L / J3L: notebook 14's J1-J3 repeated on the polished runs (same thresholds)."""
    import numpy as np
    s = "burgers"
    rs = _subset(runs, s, seeds)
    gm = lambda v: float(np.exp(np.mean(np.log(np.maximum(v, 1e-12))))) if v else None
    out = ["# Notebook 14b: inverse Burgers after L-BFGS polishing (true nu = 3.183e-3)", "",
           "method | seeds | u L2RE Adam -> +L-BFGS | nu error Adam -> +L-BFGS | median learned nu | L-BFGS iterations | stops"]
    for e in INVERSE_IDS:
        a = [r for r in rs if r["exp_id"] == e]
        b = [r for r in rs if r["exp_id"] == e + "L"]
        if not b:
            continue
        nu = [(r.get("inverse") or {}).get("final") for r in b]
        it = [(r.get("polish") or {}).get("lbfgs_iters") or 0 for r in b]
        stops = sorted({(r.get("polish") or {}).get("stop", "-") for r in b})
        out.append(f"{e}L | {len(b)} | {fmt(gm([robust(r) for r in a]))} -> {fmt(gm([robust(r) for r in b]))} | "
                   f"{fmt(gm([robust(r, 'param_err') for r in a]), '.2%')} -> {fmt(gm([robust(r, 'param_err') for r in b]), '.2%')} | "
                   f"{fmt(float(np.median(nu)), '.4e')} | {np.mean(it):.0f} | {'; '.join(stops)}")
    out += ["", "comparison | u L2RE ratio (wins) | nu error ratio (wins)"]
    res = {}
    pairs = [(e + "L", e) for e in INVERSE_IDS] + [("I1L", "I0L"), ("I3qL", "I1qL"), ("I3qL", "I1L"), ("ID3qL", "I3qL")]
    for a, b in pairs:
        res[(a, b, "u")], tu = _pair_line(runs, s, a, b, seeds)
        res[(a, b, "nu")], tn = _pair_line(runs, s, a, b, seeds, "param_err")
        out.append(f"{a} vs {b} | {tu} | {tn}")
    v = ["", "## Automatic verdicts (pre-registered 2026-10-15; ratio > 1 = first-named is better)"]
    if not all(res[(a, b, "u")][2] == 5 for a, b in pairs):
        v.append("incomplete data")
    else:
        p1 = [(e, res[(e + "L", e, "nu")]) for e in INVERSE_IDS]
        ok1 = all(r_[0] > 1.10 and r_[1] >= 4 for _, r_ in p1)
        v.append("P1 polishing reduces the nu error: " + ", ".join(f"{e} {r_[0]:.2f} ({r_[1]}/5)" for e, r_ in p1)
                 + (" -> holds for every method" if ok1 else " -> NOT for every method"))
        e1, e3 = (gm([robust(r, "param_err") for r in rs if r["exp_id"] == x]) for x in ("I1L", "I3qL"))
        v.append(f"P2 nu identified (<= 5%): paper I1L {e1:.2%}, ours I3qL {e3:.2%} -> "
                 + ("IDENTIFIED" if max(e1, e3) <= 0.05 else "not identified to 5%"))
        for lab, (a, b), txt in (("J1L", ("I1L", "I0L"), "DREIS helps"), ("J2L", ("I3qL", "I1qL"), "coarse-start rescue")):
            for m in ("u", "nu"):
                r_, w_, _ = res[(a, b, m)]
                v.append(f"{lab}-{m} {a} vs {b}: {r_:.3f} ({w_}/5) -> " + (txt if r_ > 1.10 and w_ >= 4 else "not met"))
        for m in ("u", "nu"):
            r_, w_, _ = res[("I3qL", "I1L", m)]
            v.append(f"J3L-{m} I3qL vs I1L: {r_:.3f} ({w_}/5) -> " + ("parity kept" if r_ >= 1 / 1.10 else "WORSE by > 10%"))
    v.append("Predictions registered before running: P1 holds (CPU check, seed 2000, I1: nu error 47% -> 21% and u L2RE "
             "2.07e-2 -> 1.06e-2 in the first 250 L-BFGS iterations; after 1,000: I1 5%, I3q 4%, u L2RE 2.5e-3, data loss "
             "at the noise level, still falling); P2 likely holds; the polished runs share the optimiser and "
             "differ only in where the fixed residual points lie, so the gaps between samplers shrink: J1L and J2L "
             "uncertain, J3L holds.")
    return "\n".join(out + v)


def sensitivity_report(runs, seeds=range(2010, 2015)):
    """Notebook 15 (rules fixed 2026-10-17, before any run): one-at-a-time sensitivity of the untuned defaults on C3q
    (Burgers from 6x6, seeds 2010-2014; C3q itself from notebook 11). Ratio = l2re_med(variant) / l2re_med(C3q) inverted
    as usual: > 1 means the VARIANT is better.
    INSENSITIVE: ratio within [1/1.10, 1.10].   MATTERS: ratio < 1/1.10 with >= 4/5 losses (the default is better).
    BETTER: ratio > 1.10 with >= 4/5 wins (the default could be improved; would need fresh seeds before adopting).
    Otherwise: 'unclear' (outside 10% but not consistent across seeds)."""
    from .experiments import SENSITIVITY
    s = "burgers"
    rs = _subset(runs, s, seeds)
    out = ["# Notebook 15: sensitivity of the untuned settings (C3q, Burgers from 6x6, seeds 2010-2014)", "",
           "variant | setting changed | ratio vs default (wins/n) | verdict"]
    base = {r["seed"]: r for r in rs if r["exp_id"] == "C3q"}
    counts, done = {}, 0
    for e, ovr in SENSITIVITY.items():
        changed = ", ".join(f"{k} {v}" for k, v in ovr.items() if _c3q_default(k) != v)
        r_, w_, n_ = _paired(rs, s, e, "C3q")
        if not n_:
            out.append(f"{e} | {changed} | no runs | -")
            continue
        done += n_ == len(base) == len(list(seeds))
        if 1 / 1.10 <= r_ <= 1.10:
            v = "insensitive"
        elif r_ < 1 / 1.10 and n_ - w_ >= _need(n_):
            v = "MATTERS (default better)"
        elif r_ > 1.10 and w_ >= _need(n_):
            v = "BETTER than default (confirm on fresh seeds)"
        else:
            v = "unclear (outside 10%, not consistent)"
        counts[v] = counts.get(v, 0) + 1
        out.append(f"{e} | {changed} | {r_:.3f} ({w_}/{n_}) | {v}")
    out += ["", "## Automatic verdicts (pre-registered 2026-10-17; ratio > 1 = variant better)"]
    if done < len(SENSITIVITY):
        out.append(f"incomplete data ({done}/{len(SENSITIVITY)} variants complete)")
    out.append("summary: " + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    out.append("Predictions registered before running: most variants are insensitive (within 10%); the batch size and the "
               "IC/BC weights are the most likely to matter (they change the loss itself, not only the sampler); no variant "
               "is BETTER by > 10% on 4/5 seeds.")
    return "\n".join(out)


def _c3q_default(key):
    from .config import RunConfig
    from .experiments import EXPERIMENTS
    return EXPERIMENTS["C3q"].get(key, getattr(RunConfig(), key, None))


def hardware_report(runs, seeds=range(2000, 2005)):
    """Notebook 16 (rules fixed 2026-10-17, before any run): the same C1q/C3q Burgers runs (seeds 2000-2004) repeated on
    other hardware (exp IDs HW<tag>_C1q / HW<tag>_C3q); the originals all ran on Tesla T4.
    HW1 same GPU type (tag T4): every repeated run is bit-identical to the original (same final and median L2RE).
    HW2 other GPU type: per-run difference |error(HW) / error(T4) - 1| reported (median, max); no pass/fail.
    HW3 conclusion stable: on the new hardware C3q beats C1q by > 1.10 with >= 4/5 wins (on T4: 1.69x, 10/10 seeds)."""
    import numpy as np
    s = "burgers"
    rs = _subset(runs, s, seeds)
    tags = sorted({r["exp_id"][2:].split("_")[0] for r in rs if r["exp_id"].startswith("HW")})
    out = ["# Notebook 16: hardware check (originals: Tesla T4)"]
    if not tags:
        return "\n".join(out + ["no hardware-check runs found"])
    v = ["", "## Automatic verdicts (pre-registered 2026-10-17)"]
    for tag in tags:
        out += ["", f"## {tag}", "run | seed | L2RE on T4 | L2RE on " + tag + " | ratio | identical? | wall s T4 -> " + tag]
        diffs, ident, n = [], 0, 0
        for e in ("C1q", "C3q"):
            orig = {r["seed"]: r for r in rs if r["exp_id"] == e}
            new = {r["seed"]: r for r in rs if r["exp_id"] == f"HW{tag}_{e}"}
            for sd in sorted(set(orig) & set(new)):
                a, b = orig[sd], new[sd]
                same = a["final"]["l2re"] == b["final"]["l2re"] and robust(a) == robust(b)
                ratio = robust(b) / robust(a)
                diffs.append(abs(ratio - 1)); ident += same; n += 1
                out.append(f"{e} | {sd} | {robust(a):.4e} | {robust(b):.4e} | {ratio:.4f} | {'yes' if same else 'no'} | "
                           f"{a['wall_clock_s']:.0f} -> {b['wall_clock_s']:.0f}")
        r3, w3, n3 = _paired(rs, s, f"HW{tag}_C3q", f"HW{tag}_C1q")
        rt, wt, nt = _paired(rs, s, "C3q", "C1q")
        out.append(f"C3q vs C1q on {tag}: {fmt(r3, '.3f')} ({w3}/{n3}); on T4, same seeds: {fmt(rt, '.3f')} ({wt}/{nt})")
        if n < 2 * len(list(seeds)):
            v.append(f"{tag}: incomplete data ({n}/{2 * len(list(seeds))} runs)")
            continue
        if tag == "T4":
            v.append(f"HW1 T4 repeat: {ident}/{n} runs bit-identical -> " + ("REPRODUCED EXACTLY" if ident == n else "NOT all identical"))
        else:
            v.append(f"HW2 {tag} vs T4: {ident}/{n} identical; per-run difference median {np.median(diffs):.1%}, max {max(diffs):.1%}")
        v.append(f"HW3 conclusion on {tag}: C3q vs C1q {r3:.3f} ({w3}/{n3}) -> "
                 + ("coarse-start rescue HOLDS" if r3 > 1.10 and w3 >= _need(n3) else "NOT reproduced"))
    v.append("Predictions registered before running: a T4 repeat is bit-identical (HW1); on a P100 no run is bit-identical, "
             "with per-run differences of a few percent up to about 25% (seed-like scatter, HW2); the rescue holds on every "
             "GPU (HW3).")
    return "\n".join(out + v)


def refine_rules_report(runs, seeds=range(2000, 2005)):
    """Notebook 17 (rules fixed 2026-11-02, before any run), on l2re_med; ratio > 1 = first-named better.
    Q2 rule G3q = C3q + heterogeneity gate + similarity merge; Q4 rule L3q = C3q + learning-progress energy.
    H1 (KdV, where 99% of C3q's sibling families had equal energies): G3q ends with <= 0.60x C3q's cells AND
       G3q vs C3q >= 1/1.10 (no accuracy loss).
    H2 (Burgers, Schrodinger, where refinement helps): G3q vs C3q >= 1/1.10 AND G3q still beats fixed C1q by > 1.10
       with >= 4/5 wins (coarse-start rescue kept).
    P1 (Q4, exploratory): L3q vs C3q on Burgers and Schrodinger: BETTER if > 1.10 with >= 4/5 wins; no harm if
       >= 1/1.10; otherwise WORSE."""
    import numpy as np
    out = ["# Notebook 17: refinement rules from the professor's questions (Q2 gate + similarity merge, Q4 progress energy)"]
    v = ["", "## Automatic verdicts (pre-registered 2026-11-02; ratio > 1 = first-named is better)"]
    complete = True
    for s in ("kdv", "burgers", "schrodinger"):
        rs = _subset(runs, s, seeds)
        out += ["", f"## {s}", "method | seeds | geo-mean L2RE | cells | splits | blocked by gate | similar merges"]
        for e in ("C1q", "C3q", "G3q", "L3q"):
            rr = [r for r in rs if r["exp_id"] == e]
            if not rr:
                continue
            g = [r.get("grid") or {} for r in rr]
            m = lambda k: np.mean([x.get(k) or 0 for x in g])
            out.append(f"{e} | {len(rr)} | {np.exp(np.mean(np.log([robust(r) for r in rr]))):.3e} | {m('leaf_count'):.0f} | "
                       f"{m('split_total'):.0f} | {m('gate_blocked'):.0f} | {m('merge_similar_total'):.0f}")
        rg, wg, ng = _paired(rs, s, "G3q", "C3q")
        if ng < len(list(seeds)):
            complete = False
            continue
        if s == "kdv":
            cg, cc = _cells(runs, "G3q", s, seeds), _cells(runs, "C3q", s, seeds)
            ok = cg <= 0.60 * cc and rg >= 1 / 1.10
            v.append(f"H1 KdV: cells {cg:.0f} vs {cc:.0f} ({cg / cc:.2f}x), accuracy {rg:.3f} ({wg}/{ng}) -> "
                     + ("HOLDS (fewer cells, no loss)" if ok else "NOT met"))
        else:
            rr_, wr, nr = _paired(rs, s, "G3q", "C1q")
            ok = rg >= 1 / 1.10 and rr_ > 1.10 and wr >= _need(nr)
            v.append(f"H2 {s}: G3q vs C3q {rg:.3f} ({wg}/{ng}), rescue vs C1q {rr_:.3f} ({wr}/{nr}) -> "
                     + ("HOLDS (no harm, rescue kept)" if ok else "NOT met"))
            rl, wl, nl = _paired(rs, s, "L3q", "C3q")
            if nl < len(list(seeds)):
                complete = False
                continue
            verdict = ("BETTER" if rl > 1.10 and wl >= _need(nl) else "no harm" if rl >= 1 / 1.10 else "WORSE")
            v.append(f"P1 {s}: L3q vs C3q {rl:.3f} ({wl}/{nl}) -> {verdict}")
    if not complete:
        v.append("incomplete data")
    v.append("Predictions registered before running: H1 holds (KdV ends near 60-120 cells instead of ~258, same accuracy); "
             "H2 holds on both PDEs (few Burgers/Schrodinger families are uniform: 3% / 8%; offline check on the trained C3q "
             "models: the gate would block 0% of hot Burgers cells and 27% of hot Schrodinger cells); P1 'no harm' on both, with no "
             "clear gain on Burgers, because its hardest cells keep improving as fast as the rest (energy left 0.07 vs 0.08).")
    return "\n".join(out + v)


def churn_report(runs, fresh=range(2005, 2010)):
    """Notebook 17b (rules fixed 2026-11-03, before any run): G4q = G3q + 20-event cooldown after similarity merges,
    on FRESH seeds 2005-2009 (never used for these rules). Ratio > 1 = first-named better.
    C1 churn fixed: on KdV, G4q's similarity merges per run <= 0.25 x G3q's on seeds 2000-2004.
    C2 cell economy confirmed: on KdV, G4q cells <= 0.60 x C3q cells and G4q vs C3q >= 1/1.10.
    C3 no harm (Burgers): G4q vs C3q >= 1/1.10 and G4q beats fixed C1q by > 1.10 with >= 4/5 wins."""
    import numpy as np
    out = ["# Notebook 17b: churn fix (cooldown) confirmed on fresh seeds 2005-2009"]
    old = range(2000, 2005)
    def gm(e, s, sd, k):
        v = [(r.get("grid") or {}).get(k) or 0 for r in _subset(runs, s, sd) if r["exp_id"] == e]
        return (float(np.mean(v)), len(v)) if v else (None, 0)
    for s in ("kdv", "burgers"):
        out += ["", f"## {s}", "method | seeds | geo-mean L2RE | cells | splits | similar merges | blocked"]
        for e, sd in (("C1q", fresh), ("C3q", fresh), ("G4q", fresh), ("G3q", old)):
            rr = [r for r in _subset(runs, s, sd) if r["exp_id"] == e]
            if rr:
                g = [r.get("grid") or {} for r in rr]
                m = lambda k: np.mean([x.get(k) or 0 for x in g])
                out.append(f"{e} ({min(sd)}-{max(sd)}) | {len(rr)} | {np.exp(np.mean(np.log([robust(r) for r in rr]))):.3e} | "
                           f"{m('leaf_count'):.0f} | {m('split_total'):.0f} | {m('merge_similar_total'):.0f} | {m('gate_blocked'):.0f}")
    v = ["", "## Automatic verdicts (pre-registered 2026-11-03; ratio > 1 = first-named is better)"]
    rs_k, rs_b = _subset(runs, "kdv", fresh), _subset(runs, "burgers", fresh)
    r2, w2, n2 = _paired(rs_k, "kdv", "G4q", "C3q")
    r3, w3, n3 = _paired(rs_b, "burgers", "G4q", "C3q")
    r4, w4, n4 = _paired(rs_b, "burgers", "G4q", "C1q")
    mg4, n_g4 = gm("G4q", "kdv", fresh, "merge_similar_total"); mg3, n_g3 = gm("G3q", "kdv", old, "merge_similar_total")
    if min(n2, n3, n4, n_g4) < len(list(fresh)) or not n_g3:
        return "\n".join(out + v + ["incomplete data"])
    cg, cc = _cells(runs, "G4q", "kdv", fresh), _cells(runs, "C3q", "kdv", fresh)
    v.append(f"C1 churn: similarity merges per run G4q {mg4:.0f} vs G3q {mg3:.0f} ({mg4 / max(mg3, 1e-9):.2f}x) -> "
             + ("FIXED (<= 0.25x)" if mg4 <= 0.25 * mg3 else "NOT fixed"))
    v.append(f"C2 KdV fresh seeds: cells {cg:.0f} vs {cc:.0f} ({cg / cc:.2f}x), accuracy {r2:.3f} ({w2}/{n2}) -> "
             + ("CONFIRMED (fewer cells, no loss)" if cg <= 0.60 * cc and r2 >= 1 / 1.10 else "NOT confirmed"))
    v.append(f"C3 Burgers fresh seeds: G4q vs C3q {r3:.3f} ({w3}/{n3}), rescue vs C1q {r4:.3f} ({w4}/{n4}) -> "
             + ("HOLDS (no harm, rescue kept)" if r3 >= 1 / 1.10 and r4 > 1.10 and w4 >= _need(n4) else "NOT met"))
    v.append("Predictions registered before running: C1, C2 and C3 hold (CPU check on seed 2000 to step 20k: see the "
             "notebook text).")
    return "\n".join(out + v)


def gradnorm_report(runs, seeds=range(2000, 2005)):
    """Notebook 17c (rules fixed 2026-11-03, before any run): N3q = C3q with cells sampled by the estimated
    loss-gradient norm (Katharopoulos & Fleuret) instead of the residual energy (Q4). Ratio > 1 = first-named better.
    P2 (Burgers, Schrodinger): BETTER if N3q vs C3q > 1.10 with >= 4/5 wins; no harm if >= 1/1.10; otherwise WORSE.
    Also reported: wall-clock ratio N3q / C3q (extra cost of the gradient estimate)."""
    import numpy as np
    out = ["# Notebook 17c: sampling by the loss-gradient norm (Q4)"]
    v = ["", "## Automatic verdicts (pre-registered 2026-11-03; ratio > 1 = first-named is better)"]
    complete = True
    for s in ("burgers", "schrodinger"):
        rs = _subset(runs, s, seeds)
        out += ["", f"## {s}", "method | seeds | geo-mean L2RE | cells | top-10% share | wall s"]
        for e in ("C1q", "C3q", "L3q", "N3q"):
            rr = [r for r in rs if r["exp_id"] == e]
            if rr:
                g = [r.get("grid") or {} for r in rr]
                out.append(f"{e} | {len(rr)} | {np.exp(np.mean(np.log([robust(r) for r in rr]))):.3e} | "
                           f"{np.mean([x.get('leaf_count') or 0 for x in g]):.0f} | {np.mean([x.get('top10_share') or 0 for x in g]):.2f} | "
                           f"{np.mean([r['wall_clock_s'] for r in rr]):.0f}")
        r_, w_, n_ = _paired(rs, s, "N3q", "C3q")
        if n_ < len(list(seeds)):
            complete = False
            continue
        verdict = "BETTER" if r_ > 1.10 and w_ >= _need(n_) else "no harm" if r_ >= 1 / 1.10 else "WORSE"
        v.append(f"P2 {s}: N3q vs C3q {r_:.3f} ({w_}/{n_}) -> {verdict}")
    if not complete:
        v.append("incomplete data")
    v.append("Predictions registered before running: 'no harm' on both PDEs (0.95-1.05). Unlike the learning-progress "
             "rule, the gradient norm keeps the residual factor |rho|, so samples stay on the shock; extra time +20-40%.")
    return "\n".join(out + v)


# ---------------------------------------------------------------------------
# Notebooks 18–20 (rules fixed in REPORT before any run; see docs/RULE_REGISTRY.md)
# ---------------------------------------------------------------------------

BETTER_SETTINGS_RULES = """# Notebook 18 rules (fixed before any run; seeds 2015–2019)
Ratio > 1 = first-named better. Narrow misses stay misses. Registered defaults are NOT changed even if A1 passes.

A1 setting confirmed: variant vs C3q > 1.05 with >= 4/5 wins on seeds 2015–2019 → recommended for future work only.
A2 rescue kept: C3q+ vs C1q+ > 1.10 with >= 4/5 wins (+ = only settings that passed A1).
A3 direction-adaptive not worse: D3q+ vs C3q+ >= 1/1.10 (size reported; earlier gain ~1.05–1.10).
A4 size of the improvement: C3q+ vs C3q (default), reported as absolute gain from better settings.

Candidates (κ=2 omitted as noise): H_B4096, H_bE0.95, H_bp0.8.
Predictions: batch confirms; β_E/β_p may shrink and fail A1; rescue holds but smaller than 1.6–1.7×; D3q+ non-inferior.
"""

SHARP_PDE_RULES = """# Notebook 19 rules (fixed before any run; seeds 2000–2004; per PDE)
Ratio > 1 = first-named better. Prefer direction-adaptive narrative on 2D so splits stay binary when one axis dominates.

B1 resolution matters: E1 vs C1q > 1.10 with >= 4/5. If not, B2/B3 become no-harm checks (as with KdV).
B2 rescue: C3q vs C1q > 1.10 with >= 4/5.
B3 bigger than standard Burgers (Sharp Burgers only): C3q vs C1q ratio exceeds the standard-Burgers 1.63×.
B4 direction: D3q vs C3q > 1.05 with >= 4/5 on Sharp Burgers; on Poisson only non-inferior (>= 1/1.10).
B5 against the paper-size grid: C3q vs E1, reported (honest headline; not spun as a win if below threshold).

Predictions: B1–B2 hold on both; B3 and B4 (Sharp Burgers) hold; Poisson mostly 2×2 so D3q ≈ C3q; B5 uncertain.
"""

SEED_HYGIENE_RULES = """# Notebook 20 / Phase C seed hygiene (archived before any extension run)

## Archived direction-adaptive confirmation (do NOT move these goalposts)
Source: notebook 13, rules fixed 2026-10-14, Burgers fresh seeds 2010–2014.
  C1: D3q vs C3q > 1.05 with >= 4/5 wins.
  C2: D3 vs E3 > 1.05 with >= 4/5 wins (equal cell budget).
  C3: D3q vs E1 > 1.10 with _need(n) wins over seeds 2000–2014 (stretch).
Historical outcome: C1 narrowly missed (~1.045 vs 1.05) on the confirmation cohort — stays a MISS.
If a new primary metric is desired (e.g. equal-error cell efficiency), register it as a NEW rule ID with
justification before any re-run; never relabel the failed 1.05 threshold after the fact.

## Schrödinger coarse-start rescue → 10 seeds
Existing claim: C3q vs C1q on Schrödinger ≈ 1.16× on seeds 2000–2004 (5/5).
Extension (this notebook): run C1q and C3q on Schrödinger seeds 2005–2009 (never used for this pair).
  S1 (frozen): on the pooled 10 seeds 2000–2009, C3q vs C1q > 1.10 with >= 8/10 wins.
  S2 (frozen): on the fresh block 2005–2009 alone, C3q vs C1q > 1.10 with >= 4/5 wins (replication).
Narrow misses stay misses. Do not drop seeds post hoc.
"""


def better_settings_rules():
    return BETTER_SETTINGS_RULES.strip()


def sharp_pde_rules():
    return SHARP_PDE_RULES.strip()


def seed_hygiene_rules():
    return SEED_HYGIENE_RULES.strip()


def decide_confirmed(runs, seeds=range(2015, 2020), threshold=1.05):
    """Notebook 18 part 1 → list of H_* keys that pass A1 (variant vs C3q)."""
    from .experiments import NB18_CANDIDATES
    s = "burgers"
    rs = _subset(runs, s, seeds)
    confirmed = []
    for e in NB18_CANDIDATES:
        r, w, n = _paired(rs, s, e, "C3q")
        if r is not None and r > threshold and w >= _need(n) and n >= len(list(seeds)):
            confirmed.append(e)
    return confirmed


def better_settings_report(runs, seeds=range(2015, 2020), confirmed=None):
    """Notebook 18 automatic verdicts for A1–A4."""
    from .experiments import NB18_CANDIDATES, NB18_CANDIDATE_OVR
    s = "burgers"
    rs = _subset(runs, s, seeds)
    if confirmed is None:
        confirmed = decide_confirmed(runs, seeds)
    out = [better_settings_rules(), "",
           "## Part 1: setting confirmation (A1)",
           "variant | change | vs C3q (wins/n) | A1"]
    v = ["", "## Automatic verdicts (rules fixed before run; ratio > 1 = first-named better)"]
    for e in NB18_CANDIDATES:
        changed = ", ".join(f"{k}={val}" for k, val in NB18_CANDIDATE_OVR[e].items())
        r, w, n = _paired(rs, s, e, "C3q")
        if not n:
            out.append(f"{e} | {changed} | no runs | -")
            continue
        ok = r > 1.05 and w >= _need(n)
        out.append(f"{e} | {changed} | {r:.3f} ({w}/{n}) | " + ("CONFIRMED" if ok else "not confirmed"))
        v.append(f"A1 {e}: {r:.3f} ({w}/{n}) -> " + ("CONFIRMED" if ok else "not confirmed"))
    out += ["", f"confirmed settings for '+': {confirmed or '(none — + identical to defaults)'}", "",
            "## Part 2: rescue under improved settings (A2–A4)",
            "comparison | ratio (wins/n) | verdict"]
    for lab, a, b, rule in (
        ("A2 rescue", "C3q+", "C1q+", "C3q+ vs C1q+ > 1.10 with >= 4/5"),
        ("A3 dir non-inferior", "D3q+", "C3q+", "D3q+ vs C3q+ >= 1/1.10"),
        ("A4 improvement size", "C3q+", "C3q", "report C3q+ vs C3q"),
    ):
        r, w, n = _paired(rs, s, a, b)
        if not n:
            out.append(f"{lab} ({a} vs {b}) | no runs | -")
            v.append(f"{lab}: incomplete data")
            continue
        if lab.startswith("A2"):
            ok = r > 1.10 and w >= _need(n)
            verdict = "rescue KEPT" if ok else "rescue NOT kept"
        elif lab.startswith("A3"):
            ok = r >= 1 / 1.10
            verdict = "non-inferior" if ok else "WORSE than C3q+"
        else:
            ok, verdict = True, f"reported ({r:.3f})"
        out.append(f"{lab} ({a} vs {b}) | {r:.3f} ({w}/{n}) | {verdict}")
        v.append(f"{lab}: {r:.3f} ({w}/{n}) -> {verdict}  [{rule}]")
    v.append("Predictions registered before running: batch confirms; β effects may fail A1; rescue holds but smaller "
             "than 1.6–1.7×; direction-adaptive stays non-inferior.")
    return "\n".join(out + v)


def sharp_pde_report(runs, seeds=range(2000, 2005), burgers_rescue_ref=1.63):
    """Notebook 19 automatic verdicts B1–B5 for burgers_sharp and poisson_peak."""
    out = [sharp_pde_rules()]
    v = ["", "## Automatic verdicts (rules fixed before run; ratio > 1 = first-named better)"]
    complete = True
    for s in ("burgers_sharp", "poisson_peak"):
        rs = _subset(runs, s, seeds)
        out += ["", f"## {s}", "method | seeds | geo-mean L2RE | cells | wall s"]
        import numpy as np
        for e in ("E0", "E1", "C1q", "C3q", "D3q"):
            rr = [r for r in rs if r["exp_id"] == e]
            if not rr:
                continue
            g = [r.get("grid") or {} for r in rr]
            out.append(f"{e} | {len(rr)} | {np.exp(np.mean(np.log([robust(r) for r in rr]))):.3e} | "
                       f"{np.mean([x.get('leaf_count') or 0 for x in g]):.0f} | "
                       f"{np.mean([r['wall_clock_s'] for r in rr]):.0f}")
        r_res, w_res, n_res = _paired(rs, s, "E1", "C1q")
        r_r, w_r, n_r = _paired(rs, s, "C3q", "C1q")
        r_d, w_d, n_d = _paired(rs, s, "D3q", "C3q")
        r_p, w_p, n_p = _paired(rs, s, "C3q", "E1")
        need = len(list(seeds))
        if min(n_res, n_r, n_d, n_p) < need:
            complete = False
            v.append(f"{s}: incomplete data")
            continue
        b1 = r_res > 1.10 and w_res >= _need(n_res)
        v.append(f"B1 {s} resolution E1 vs C1q: {r_res:.3f} ({w_res}/{n_res}) -> "
                 + ("MATTERS" if b1 else "does NOT matter (B2/B3 become no-harm)"))
        if b1:
            b2 = r_r > 1.10 and w_r >= _need(n_r)
            v.append(f"B2 {s} rescue C3q vs C1q: {r_r:.3f} ({w_r}/{n_r}) -> " + ("rescue" if b2 else "no rescue"))
        else:
            ok = r_r >= 1 / 1.10
            v.append(f"B2 {s} no-harm C3q vs C1q: {r_r:.3f} ({w_r}/{n_r}) -> " + ("no harm" if ok else "HARMS"))
        if s == "burgers_sharp":
            if b1:
                b3 = r_r > burgers_rescue_ref
                v.append(f"B3 Sharp Burgers vs standard 1.63×: {r_r:.3f} -> "
                         + ("BIGGER" if b3 else "NOT bigger"))
            else:
                v.append("B3 skipped (resolution does not matter)")
            b4 = r_d > 1.05 and w_d >= _need(n_d)
            v.append(f"B4 {s} D3q vs C3q: {r_d:.3f} ({w_d}/{n_d}) -> "
                     + ("direction HELPS" if b4 else "not confirmed"))
        else:
            ok = r_d >= 1 / 1.10
            v.append(f"B4 {s} D3q vs C3q non-inferior: {r_d:.3f} ({w_d}/{n_d}) -> "
                     + ("non-inferior" if ok else "WORSE"))
        v.append(f"B5 {s} C3q vs E1: {r_p:.3f} ({w_p}/{n_p}) (reported)")
    if not complete:
        v.append("incomplete data")
    v.append("Predictions registered before running: B1–B2 hold on both; B3 and B4 (Sharp Burgers) hold; "
             "Poisson D3q ≈ C3q; B5 uncertain.")
    return "\n".join(out + v)


def seed_hygiene_report(runs, old=range(2000, 2005), fresh=range(2005, 2010)):
    """Notebook 20: Schrödinger rescue on 10 seeds + archived direction-adaptive reminder."""
    out = [seed_hygiene_rules(), "", "## Schrödinger C3q vs C1q"]
    v = ["", "## Automatic verdicts (rules fixed before run)"]
    s = "schrodinger"
    pooled = list(old) + list(fresh)
    rs_all = _subset(runs, s, pooled)
    rs_f = _subset(runs, s, fresh)
    rs_o = _subset(runs, s, old)
    import numpy as np
    out.append("block | C1q geo L2RE | C3q geo L2RE | C3q vs C1q (wins/n)")
    for lab, rs, sd in (("old 2000-04", rs_o, old), ("fresh 2005-09", rs_f, fresh), ("pooled 2000-09", rs_all, pooled)):
        r, w, n = _paired(rs, s, "C3q", "C1q")
        def geo(e):
            vals = [robust(x) for x in rs if x["exp_id"] == e]
            return np.exp(np.mean(np.log(vals))) if vals else None
        out.append(f"{lab} | {fmt(geo('C1q'))} | {fmt(geo('C3q'))} | "
                   + (f"{r:.3f} ({w}/{n})" if r else "no runs"))
    r1, w1, n1 = _paired(rs_all, s, "C3q", "C1q")
    r2, w2, n2 = _paired(rs_f, s, "C3q", "C1q")
    if n1 < 10:
        v.append(f"S1 pooled 10 seeds: incomplete ({n1}/10)")
    else:
        ok = r1 > 1.10 and w1 >= 8
        v.append(f"S1 pooled 2000-2009: C3q vs C1q {r1:.3f} ({w1}/{n1}) -> "
                 + ("HOLDS (>= 8/10)" if ok else "NOT met"))
    if n2 < 5:
        v.append(f"S2 fresh 2005-2009: incomplete ({n2}/5)")
    else:
        ok = r2 > 1.10 and w2 >= _need(n2)
        v.append(f"S2 fresh 2005-2009: C3q vs C1q {r2:.3f} ({w2}/{n2}) -> "
                 + ("HOLDS" if ok else "NOT met"))
    v.append("Direction-adaptive archive: C1 threshold remains 1.05; the historical ~1.045 confirmation miss stays a miss. "
             "Any new primary metric must be registered separately before a re-run.")
    return "\n".join(out + v)


# ---------------------------------------------------------------------------------------------------------------------
# Notebook 21: many starting grids (professor's suggestion 3, 2 Dec 2026)
GRID_FAMILY_RULES = """# Notebook 21 rules (fixed before any run; Burgers, seeds 2000–2004; ratio > 1 = ours better)
Grid family (8 grids): 6x6, 12x12, 25x25 (existing runs) + shifted 6x6, 12x12, 25x25 (grid lines moved by half a cell
in x and t) + stretched 16x8, 8x16. Each grid: fixed DREIS and ours (DG-DREIS) on the same seeds.
"Spread" = worst / best geometric-mean error over the 8 grids.

GF1 fixed DREIS is grid-sensitive: its spread >= 1.30.
GF2 ours is more robust: fixed spread / ours spread >= 1.15.
GF3 grid chosen at random (= a DREIS search of one run): per seed, mean log error over the 8 grids;
    ours vs fixed > 1.10 with >= 4/5 wins.
GF4 worst grid: per seed, the worst of the 8 grids; ours vs fixed > 1.20 with >= 4/5 wins.
GF5 cost of a grid search (confirms the post hoc nb 10 reanalysis on new grids): a DREIS user tries k of the 8 grids
    and keeps the lowest held-out residual; one run of ours (random start, same selection) is matched only at k >= 2.
    The matching k is reported.
Reported (no rule): shift effect per grid size (shifted vs unshifted) for both methods; 16x8 vs 8x16; cells.

Predictions: GF1, GF2, GF3, GF4 hold; GF5 matching k about 3; shifting changes fixed DREIS at 6x6 by more than 10% and
ours by less than 10%; fixed DREIS is better on 16x8 (fine in x, across the shock) than on 8x16."""


def grid_family_rules():
    return GRID_FAMILY_RULES.strip()


def grid_family_report(runs, seeds=range(2000, 2005), s="burgers"):
    """Notebook 21 automatic verdicts GF1–GF5 over the grid family NB21_FAMILY."""
    import itertools
    import numpy as np
    from .experiments import NB21_FAMILY
    seeds = list(seeds)
    runs = [r for r in runs if r["setting"] == s and r["seed"] in seeds]
    out = [grid_family_rules(), "", "## Burgers grid family (geo-mean L2RE over seeds)",
           "grid | fixed DREIS | ours | ours vs fixed (wins/n) | cells fixed / ours"]
    L, V, C = {}, {}, {}
    for r in runs:
        if r["setting"] == s and r["seed"] in seeds:
            e = robust(r)
            if e:
                L.setdefault(r["exp_id"], {})[r["seed"]] = e
                V.setdefault(r["exp_id"], {})[r["seed"]] = robust(r, "val_residual")
                C.setdefault(r["exp_id"], []).append((r.get("grid") or {}).get("leaf_count") or 0)
    ids = [x for pair in NB21_FAMILY.values() for x in pair]
    sd = [k for k in seeds if all(k in L.get(e, {}) and V.get(e, {}).get(k) for e in ids)]
    gm = lambda e: float(np.exp(np.mean([np.log(L[e][k]) for k in sd]))) if sd else float("nan")
    for g, (f, o) in NB21_FAMILY.items():
        if f in L and o in L:
            r_, w_, n_ = _paired(runs, s, o, f)
            both = [k for k in L[f] if k in L[o]]
            g_ = lambda e: float(np.exp(np.mean([np.log(L[e][k]) for k in both])))
            out.append(f"{g} | {g_(f):.3e} | {g_(o):.3e} | {r_:.3f} ({w_}/{n_}) | "
                       f"{np.mean(C.get(f, [0])):.0f} / {np.mean(C.get(o, [0])):.0f}")
        else:
            out.append(f"{g} | missing runs")
    v = ["", "## Automatic verdicts (rules fixed before run)"]
    if len(sd) < len(seeds):
        v.append(f"incomplete data: {len(sd)} of {len(seeds)} seeds have all {len(ids)} runs")
        return "\n".join(out + v)
    fixed = [f for f, _ in NB21_FAMILY.values()]
    ours = [o for _, o in NB21_FAMILY.values()]
    sp_f = max(map(gm, fixed)) / min(map(gm, fixed))
    sp_o = max(map(gm, ours)) / min(map(gm, ours))
    v.append(f"GF1 fixed spread {sp_f:.3f} -> " + ("HOLDS (grid-sensitive)" if sp_f >= 1.30 else "NOT met"))
    v.append(f"GF2 fixed spread / ours spread = {sp_f:.3f} / {sp_o:.3f} = {sp_f / sp_o:.3f} -> "
             + ("HOLDS" if sp_f / sp_o >= 1.15 else "NOT met"))
    lr3 = np.array([np.mean([np.log(L[f][k]) for f in fixed]) - np.mean([np.log(L[o][k]) for o in ours]) for k in sd])
    r3, w3 = float(np.exp(lr3.mean())), int((lr3 > 0).sum())
    v.append(f"GF3 random grid: ours vs fixed {r3:.3f} ({w3}/{len(sd)}) -> "
             + ("HOLDS" if r3 > 1.10 and w3 >= _need(len(sd)) else "NOT met"))
    lr4 = np.array([np.log(max(L[f][k] for f in fixed)) - np.log(max(L[o][k] for o in ours)) for k in sd])
    r4, w4 = float(np.exp(lr4.mean())), int((lr4 > 0).sum())
    v.append(f"GF4 worst grid: ours vs fixed {r4:.3f} ({w4}/{len(sd)}) -> "
             + ("HOLDS" if r4 > 1.20 and w4 >= _need(len(sd)) else "NOT met"))

    def search(grids, k, x):
        return np.mean([np.log(L[min(sub, key=lambda e: V[e][x])][x]) for sub in itertools.combinations(grids, k)])
    ours1 = np.mean([search(ours, 1, x) for x in sd])
    curve = [np.mean([search(fixed, k, x) for x in sd]) for k in range(1, len(fixed) + 1)]
    match = next((k for k, c in enumerate(curve, 1) if c <= ours1), None)
    v.append("GF5 DREIS search, geo-mean error by number of runs k: "
             + ", ".join(f"k={k} {np.exp(c):.3e}" for k, c in enumerate(curve, 1))
             + f"; ours, one run {np.exp(ours1):.3e}")
    v.append(f"GF5 a DREIS search first matches one run of ours at k = {match if match else '> ' + str(len(fixed))} -> "
             + ("HOLDS (k >= 2)" if match is None or match >= 2 else "NOT met"))
    v.append("## Reported (no rule)")
    for base, sh in (("6x6", "G6s"), ("12x12", "G12s"), ("25x25", "G25s")):
        (f0, o0), (f1, o1) = NB21_FAMILY[base], NB21_FAMILY[sh]
        rf, wf, nf = _paired(runs, s, f1, f0)
        ro, wo, no = _paired(runs, s, o1, o0)
        v.append(f"shift {base}: fixed shifted vs unshifted {rf:.3f} ({wf}/{nf}); ours {ro:.3f} ({wo}/{no})")
    rs, ws, ns = _paired(runs, s, "G16x8_1", "G8x16_1")
    v.append(f"stretched: fixed 16x8 vs 8x16 {rs:.3f} ({ws}/{ns})")
    return "\n".join(out + v)


# ---------------------------------------------------------------------------------------------------------------------
# Notebook 22: baselines beyond DREIS (professor's suggestion 4, 2 Dec 2026)
BASELINE_RULES = """# Notebook 22 rules (fixed before any run; seeds 2000–2004; ratio > 1 = first-named better)
PDEs: Burgers, Sharp Burgers (nu/2), Schrödinger. New runs: BQ = quasi-random Hammersley points fixed for the whole run,
BR = RAD (Wu et al. 2023; k = c = 1, 2,048 points resampled every 2,000 steps). Existing runs: E0 uniform,
E1 fixed DREIS on the paper grid, C1q fixed DREIS on the 4x coarser grid, C3q ours from that coarse grid.

BL1 ours vs fixed quasi-random points: C3q vs BQ > 1.10 with >= 4/5, on each PDE.
BL2 ours vs RAD, non-inferiority: C3q vs BR >= 1/1.10 on each PDE (ratio and wins reported either way).
Reported (no rule): every method vs uniform E0; fixed DREIS E1 vs BR; BQ vs E0 (fixed vs resampled uniform points).

Predictions: BL1 holds on all three PDEs. BL2 uncertain: RAD needs no grid either, and Wu et al. report it as the best
of their samplers on Burgers."""


def baseline_rules():
    return BASELINE_RULES.strip()


def baseline_report(runs, seeds=range(2000, 2005), settings=("burgers", "burgers_sharp", "schrodinger")):
    """Notebook 22 automatic verdicts BL1–BL2, plus a table of every method per PDE."""
    import numpy as np
    seeds = list(seeds)
    methods = ["E0", "BQ", "BR", "E1", "C1q", "C3q", "BH"]
    out = [baseline_rules()]
    v = ["", "## Automatic verdicts (rules fixed before run)"]
    for s in settings:
        rs = _subset(runs, s, seeds)
        out += ["", f"## {s}", "method | seeds | geo-mean L2RE | vs uniform E0 (wins/n) | ours C3q vs method (wins/n)"]
        for e in methods:
            rr = [r for r in rs if r["exp_id"] == e and robust(r)]
            if not rr:
                continue
            gm = np.exp(np.mean([np.log(robust(r)) for r in rr]))
            f_ = lambda t: "-" if t[0] is None or not t[2] else f"{t[0]:.3f} ({t[1]}/{t[2]})"
            c0 = f_(_paired(rs, s, e, "E0")) if e != "E0" else "-"
            co = f_(_paired(rs, s, "C3q", e)) if e != "C3q" else "-"
            out.append(f"{e} | {len(rr)} | {gm:.3e} | {c0} | {co}")
        need = len(seeds)
        r1, w1, n1 = _paired(rs, s, "C3q", "BQ")
        r2, w2, n2 = _paired(rs, s, "C3q", "BR")
        if r1 is None or r2 is None or min(n1, n2) < need:
            v.append(f"{s}: incomplete data")
            continue
        v.append(f"BL1 {s} C3q vs BQ: {r1:.3f} ({w1}/{n1}) -> " + ("HOLDS" if r1 > 1.10 and w1 >= _need(n1) else "NOT met"))
        v.append(f"BL2 {s} C3q vs BR: {r2:.3f} ({w2}/{n2}) -> " + ("non-inferior" if r2 >= 1 / 1.10 else "WORSE than RAD"))
        r3, w3, n3 = _paired(rs, s, "E1", "BR")
        if r3 is not None:
            v.append(f"   reported: fixed DREIS E1 vs BR {r3:.3f} ({w3}/{n3})")
    return "\n".join(out + v)


RAD_STREAM_RULES = """# Notebook 22b rules (fixed before any run; seeds 2000–2004; ratio > 1 = first-named better)
Why: notebook 22's RAD (BR) copied Wu et al.'s density (k = c = 1) and their 2,000-step resampling period, but not
their training: they enforce initial/boundary conditions exactly and run 1,000 L-BFGS steps after each resampling.
In our Adam-only protocol with soft IC/BC terms, BR was 6x worse than uniform sampling on Burgers, so BL2 compared
ours with a baseline that did not work. BRs adapts RAD to our protocol: the same density, recomputed on the 131k pool
every 100 steps (~1,300 residual evaluations per step; DREIS probes 1,500), and a fresh batch of 2,048 points drawn
from it at every step, plain mean (no weights). PDEs: Burgers, Sharp Burgers (nu/2), Schrödinger.
Existing runs: E0 uniform, E1 fixed DREIS on the paper grid, C1q fixed DREIS 6x6, C3q ours from 6x6, BR (notebook 22).

RB0 the baseline works: BRs vs uniform E0 > 1.10 with >= 4/5 (per PDE; where it fails, the RAD comparison on that
    PDE is reported but not called fair).
RB1 ours vs RAD, non-inferiority: C3q vs BRs >= 1/1.10 on each PDE.
RB2 ours vs RAD, superiority: C3q vs BRs > 1.10 with >= 4/5 on each PDE.
Reported (no rule): fixed DREIS E1 vs BRs; BRs vs BR (held set vs fresh batch); probe evaluations and wall clock.

Predictions: RB0 holds on Burgers and Sharp Burgers, uncertain on Schrödinger. RB1 holds on Schrödinger and is
uncertain on the two Burgers problems. RB2 holds on none."""


def rad_stream_rules():
    return RAD_STREAM_RULES.strip()


def rad_stream_report(runs, seeds=range(2000, 2005), settings=("burgers", "burgers_sharp", "schrodinger")):
    """Notebook 22b automatic verdicts RB0–RB2, plus a table of every method per PDE."""
    import numpy as np
    seeds = list(seeds)
    methods = ["E0", "BR", "BRs", "E1", "C1q", "C3q"]
    out = [rad_stream_rules()]
    v = ["", "## Automatic verdicts (rules fixed before run)"]
    f_ = lambda t: "-" if t[0] is None or not t[2] else f"{t[0]:.3f} ({t[1]}/{t[2]})"
    for s in settings:
        rs = _subset(runs, s, seeds)
        out += ["", f"## {s}", "method | seeds | geo-mean L2RE | vs uniform E0 (wins/n) | ours C3q vs method (wins/n) | probe evals/step | wall s"]
        for e in methods:
            rr = [r for r in rs if r["exp_id"] == e and robust(r)]
            if not rr:
                continue
            gm = np.exp(np.mean([np.log(robust(r)) for r in rr]))
            c0 = f_(_paired(rs, s, e, "E0")) if e != "E0" else "-"
            co = f_(_paired(rs, s, "C3q", e)) if e != "C3q" else "-"
            pe = np.mean([r.get("probe_evals", 0) / max(r.get("steps", 1), 1) for r in rr])
            out.append(f"{e} | {len(rr)} | {gm:.3e} | {c0} | {co} | {pe:.0f} | {np.mean([r.get('wall_clock_s', 0) for r in rr]):.0f}")
        r0, w0, n0 = _paired(rs, s, "BRs", "E0")
        r1, w1, n1 = _paired(rs, s, "C3q", "BRs")
        if r0 is None or r1 is None or min(n0, n1) < len(seeds):
            v.append(f"{s}: incomplete data")
            continue
        ok0 = r0 > 1.10 and w0 >= _need(n0)
        v.append(f"RB0 {s} BRs vs E0: {r0:.3f} ({w0}/{n0}) -> " + ("HOLDS (baseline works)" if ok0 else "NOT met (comparison not called fair)"))
        v.append(f"RB1 {s} C3q vs BRs: {r1:.3f} ({w1}/{n1}) -> " + ("non-inferior" if r1 >= 1 / 1.10 else "WORSE than RAD"))
        v.append(f"RB2 {s} C3q vs BRs: {r1:.3f} ({w1}/{n1}) -> " + ("HOLDS (ours better)" if r1 > 1.10 and w1 >= _need(n1) else "NOT met"))
        for a, b, lab in (("E1", "BRs", "fixed DREIS E1 vs BRs"), ("BRs", "BR", "BRs vs BR (fresh batch vs held set)")):
            t = _paired(rs, s, a, b)
            if t[0] is not None:
                v.append(f"   reported: {lab} {f_(t)}")
    return "\n".join(out + v)


NB24_RULES = """# Notebook 24 rules (fixed before any run; seeds 2000–2004; ratio > 1 = first-named better)
Professor's suggestion 4: h-adaptive collocation (Trynda et al. 2025, J. Comput. Sci. 91, 102684), transcribed from
the paper. Every bh_every steps the guiding mesh restarts from the coarse mesh (6x6 Burgers, 6x5 Schrödinger, the same
start as C3q) and breaks every element (2x2 at the midpoint) whose size-normalised residual (mean r^2 on the element;
our reading of "normalised by element size") exceeds 1e-3 (their 2-D tolerance), repeatedly, down to depth 3 (48x48).
Elements are drawn with probability proportional to their residual L2 norm sqrt(area * mean r^2), points uniformly
inside; plain mean, no importance weights; residuals evaluated on the whole 131k pool at each adaptation.
  BH  as published: one population of 2,048 points held for 1,000 steps between adaptations.
  BHs our protocol: the same density adapted every 100 steps, a fresh batch of 2,048 drawn every step (as BRs, nb 22b).
Departures shared by every method here: uniform initial/boundary points, Adam, a fixed budget (the paper stops at a
tolerance). PDEs: Burgers, Sharp Burgers (nu/2), Schrödinger. Existing runs: E0, E1, C1q, C3q, BR, BRs.
Pilot (CPU, Burgers seed 2000, first 6k of 40k steps, run before these rules; no setting changed after it): both
variants refine ~1,500 of 2,304 cells; error at 6k: BH 0.49, BHs 0.19, uniform 0.10, C3q 0.12.

BH0 the baseline works (per PDE and variant): BH or BHs vs uniform E0 > 1.10 with >= 4/5. Where neither variant meets
    it, the h-adaptive comparison on that PDE is reported but not called fair.
BH1 ours vs h-adaptive, non-inferiority: C3q vs the more accurate working variant >= 1/1.10 on each PDE where BH0 holds.
BH2 ours vs h-adaptive, superiority: C3q vs the more accurate working variant > 1.10 with >= 4/5 on those PDEs.
Reported (no rule): E1 vs BH/BHs; BHs vs BH; C3q vs each variant; mean cells; probe evaluations per step; wall clock.

Predictions: BH0 fails for BH on all three PDEs (the held population stalls, as RAD's did in nb 22). For BHs, BH0 is
uncertain on all three (it lags uniform early, as BRs did). Where a variant works, BH1 holds; BH2 holds on Burgers
and Sharp Burgers and is uncertain on Schrödinger."""


def nb24_rules():
    return NB24_RULES.strip()


def nb24_report(runs, seeds=range(2000, 2005), settings=("burgers", "burgers_sharp", "schrodinger")):
    """Notebook 24 automatic verdicts BH0-BH2 (h-adaptive collocation baseline), plus a table of every method."""
    import numpy as np
    seeds = list(seeds)
    methods = ["E0", "BH", "BHs", "BR", "BRs", "E1", "C1q", "C3q"]
    out = [nb24_rules()]
    v = ["", "## Automatic verdicts (rules fixed before run)"]
    f_ = lambda t: "-" if t[0] is None or not t[2] else f"{t[0]:.3f} ({t[1]}/{t[2]})"
    gm = lambda rr: float(np.exp(np.mean([np.log(robust(r)) for r in rr])))
    for s in settings:
        rs = _subset(runs, s, seeds)
        out += ["", f"## {s}", "method | seeds | geo-mean L2RE | vs uniform E0 (wins/n) | ours C3q vs method (wins/n) | "
                "mean cells | probe evals/step | wall s"]
        for e in methods:
            rr = [r for r in rs if r["exp_id"] == e]
            if not rr:
                continue
            c0 = f_(_paired(rs, s, e, "E0")) if e != "E0" else "-"
            co = f_(_paired(rs, s, "C3q", e)) if e != "C3q" else "-"
            cells = [(r.get("grid") or {}).get("leaf_count") for r in rr]
            cells = f"{np.mean([c for c in cells if c]):.0f}" if any(cells) else "-"
            pe = np.mean([r.get("probe_evals", 0) / max(r.get("steps", 1), 1) for r in rr])
            out.append(f"{e} | {len(rr)} | {gm(rr):.3e} | {c0} | {co} | {cells} | {pe:.0f} | "
                       f"{np.mean([r.get('wall_clock_s', 0) for r in rr]):.0f}")
        works = []
        for b in ("BH", "BHs"):
            r0, w0, n0 = _paired(rs, s, b, "E0")
            if r0 is None or n0 < len(seeds):
                v.append(f"BH0 {s} {b} vs E0: incomplete data")
                continue
            ok = r0 > 1.10 and w0 >= _need(n0)
            v.append(f"BH0 {s} {b} vs E0: {r0:.3f} ({w0}/{n0}) -> " + ("HOLDS (baseline works)" if ok else "NOT met"))
            if ok:
                works.append(b)
        if not works:
            v.append(f"BH1/BH2 {s}: no h-adaptive variant beat uniform sampling -> comparison not called fair")
        else:
            best = min(works, key=lambda b: gm([r for r in rs if r["exp_id"] == b]))
            r1, w1, n1 = _paired(rs, s, "C3q", best)
            if r1 is None or n1 < len(seeds):
                v.append(f"BH1/BH2 {s}: incomplete data")
            else:
                v.append(f"BH1 {s} C3q vs {best} (most accurate working variant): {r1:.3f} ({w1}/{n1}) -> "
                         + ("non-inferior" if r1 >= 1 / 1.10 else "WORSE than h-adaptive"))
                v.append(f"BH2 {s} C3q vs {best}: {r1:.3f} ({w1}/{n1}) -> "
                         + ("HOLDS (ours better)" if r1 > 1.10 and w1 >= _need(n1) else "NOT met"))
        for a, b, lab in (("E1", "BH", "fixed DREIS E1 vs BH"), ("E1", "BHs", "fixed DREIS E1 vs BHs"),
                          ("BHs", "BH", "BHs vs BH (fresh batch vs held set)"), ("C3q", "BH", "C3q vs BH"),
                          ("C3q", "BHs", "C3q vs BHs")):
            t = _paired(rs, s, a, b)
            if t[0] is not None:
                v.append(f"   reported: {lab} {f_(t)}")
    return "\n".join(out + v)


NB25_RULES = """# Notebook 25 rules (fixed before any run; seeds 2000–2004; ratio > 1 = first-named better)
Professor's critique 6 of 18 Nov: three rows of the reproduction table (uniform vs DREIS on the paper grid) were one
seed. New runs: uniform E0 (seeds 2001-2004) and fixed DREIS E1 on the paper grid (seeds 2003-2004) on KdV, Allen-Cahn
and VCMS-FL (18 runs); existing: E0 seed 2000, E1 seeds 2000-2002. Same protocol as every other run (code 0.19.0).
Single-seed gains so far (E1 vs E0, seed 2000): KdV 1.72, Allen-Cahn 0.87, VCMS-FL 1.14; Yu et al. report 1.01,
2.16 and 2.70.

RA1 (per PDE) DREIS beats uniform sampling: E1 vs E0 > 1.10 with >= 4/5.
Reported (no rule): the 5-seed ratio with its 95% CI next to Yu et al.'s value, and whether that value lies inside
the CI. Whatever the outcome, the paper's Table tab:repro replaces the one-seed entries with the 5-seed values.

Predictions: RA1 holds on KdV, fails on Allen-Cahn and VCMS-FL. Yu et al.'s ratio lies outside our CI on all three.

Dropped before these rules (critique 4, a 2-D-in-space rescue test): a Poisson problem with a sharp circular front,
u = tanh((r - 0.5)/delta), was piloted on CPU (seed 2000, 10k of 20k steps) with a selection rule written down before
any result: use delta = 0.02 if the 25x25 grid beats 6x6 by >= 1.3x with L2RE < 0.1, else delta = 0.01 under the same
test, else no 2-D test. delta = 0.02: 25x25 0.135, 6x6 0.093, ours from 6x6 0.092 (the coarse grid is better);
delta = 0.01: no method trained (L2RE 0.64-0.76). So neither passed and no 2-D rescue test is run."""

NB25_YU = {"kdv": 1.01, "allen_cahn": 2.16, "vcms_fl": 2.70}


def nb25_rules():
    return NB25_RULES.strip()


def _ci_ratio(runs, s, a, b, seeds):
    """Geo-mean ratio b/a over common seeds with a 95% t-interval on the log-ratios (>1: a better)."""
    import numpy as np
    from scipy import stats
    va = {r["seed"]: robust(r) for r in runs if r["exp_id"] == a and r["setting"] == s and r["seed"] in seeds}
    vb = {r["seed"]: robust(r) for r in runs if r["exp_id"] == b and r["setting"] == s and r["seed"] in seeds}
    k = sorted(set(va) & set(vb))
    if len(k) < 2:
        return None
    lr = np.log([vb[i] / va[i] for i in k])
    h = stats.t.ppf(0.975, len(k) - 1) * lr.std(ddof=1) / np.sqrt(len(k))
    return float(np.exp(lr.mean())), int((lr > 0).sum()), len(k), float(np.exp(lr.mean() - h)), float(np.exp(lr.mean() + h))


def nb25_report(runs, seeds=range(2000, 2005), repro=("kdv", "allen_cahn", "vcms_fl")):
    """Notebook 25 verdicts: RA1 (DREIS vs uniform on the paper grid, 5 seeds)."""
    import numpy as np
    seeds = list(seeds)
    out = [nb25_rules()]
    v = ["", "## Automatic verdicts (rules fixed before run; ratio > 1 = first-named better)"]
    gm = lambda rr: float(np.exp(np.mean([np.log(robust(r)) for r in rr])))
    out += ["", "## Part A: reproduction (DREIS E1 vs uniform E0)",
            "PDE | seeds E0/E1 | E0 geo-mean | E1 geo-mean | E1 vs E0 (wins/n) [95% CI] | Yu et al."]
    for s in repro:
        rs = _subset(runs, s, seeds)
        e0 = [r for r in rs if r["exp_id"] == "E0"]; e1 = [r for r in rs if r["exp_id"] == "E1"]
        c = _ci_ratio(rs, s, "E1", "E0", seeds)
        if not e0 or not e1 or c is None:
            out.append(f"{s} | {len(e0)}/{len(e1)} | - | - | - | {NB25_YU.get(s)}")
            v.append(f"RA1 {s}: incomplete data")
            continue
        out.append(f"{s} | {len(e0)}/{len(e1)} | {gm(e0):.3e} | {gm(e1):.3e} | {c[0]:.3f} ({c[1]}/{c[2]}) "
                   f"[{c[3]:.2f}, {c[4]:.2f}] | {NB25_YU.get(s)}")
        if c[2] < len(seeds):
            v.append(f"RA1 {s}: incomplete data ({c[2]} seeds)")
            continue
        ok = c[0] > 1.10 and c[1] >= _need(c[2])
        inside = c[3] <= NB25_YU[s] <= c[4]
        v.append(f"RA1 {s} DREIS vs uniform: {c[0]:.3f} ({c[1]}/{c[2]}) -> " + ("HOLDS (DREIS better)" if ok else "NOT met")
                 + f"; Yu's {NB25_YU[s]} " + ("inside" if inside else "outside") + " our 95% CI")
    return "\n".join(out + v)



NB26_RULES = """# Notebook 26 rules (fixed and committed before any run; ratio > 1 = first-named better)
Professor's review of 6 Dec: many results rest on five seeds. The weakest headline result is the Sharp Burgers rescue
(Burgers with nu = 0.005/pi, start 6x6): on seeds 2000-2004 ours from 6x6 (C3q) beat fixed DREIS on the same 6x6 grid
(C1q) by 1.865x (4/5, 95% CI 1.03-3.38); fixed DREIS on the paper grid 25x25 (E1) vs C1q was 1.789x (4/5, CI 0.81-3.97);
C3q vs E1 1.042 (2/5). New runs: E1, C1q, C3q on 10 fresh seeds 2015-2024, never used in any earlier run (30 runs).
Same protocol, settings and code paths as notebook 19 (code 0.20.0). The verdicts use the fresh seeds only; the
original verdicts stay as recorded.
RC1 resolution matters: E1 vs C1q > 1.10 with >= 8/10.
RC2 rescue confirmed (primary): C3q vs C1q > 1.10 with >= 8/10.
RC3 ours matches the paper grid: C3q vs E1 >= 1/1.10 (geometric mean over the 10 seeds).
Reported (no rule): ratios with 95% CIs on the fresh seeds and pooled over all 15 seeds; cells of C3q.
Predictions: RC1 and RC2 hold; RC3 holds (uncertain: the 5-seed CI was 0.63-1.72); the fresh-seed rescue ratio is
lower than 1.865 (regression to the mean) but its CI excludes 1."""


def nb26_rules():
    return NB26_RULES.strip()


def nb26_report(runs, fresh=range(2015, 2025), orig=range(2000, 2005), s="burgers_sharp"):
    """Notebook 26 verdicts: Sharp Burgers rescue on 10 fresh seeds (RC1-RC3), plus 15-seed pooled estimates."""
    import numpy as np
    fresh, orig = list(fresh), list(orig)
    allseeds = orig + fresh
    gm = lambda rr: float(np.exp(np.mean([np.log(robust(r)) for r in rr]))) if rr else float("nan")
    out = [nb26_rules(), "", "## Geometric-mean L2RE (fresh seeds | all 15)", "method | n fresh | fresh | all"]
    for e in ("E1", "C1q", "C3q"):
        f = [r for r in _subset(runs, s, fresh) if r["exp_id"] == e]
        a = [r for r in _subset(runs, s, allseeds) if r["exp_id"] == e]
        out.append(f"{e} | {len(f)} | {gm(f):.3e} | {gm(a):.3e}")
    c = _cells(runs, "C3q", s, fresh)
    out.append(f"C3q mean cells (fresh): {c:.0f}" if c else "C3q mean cells (fresh): -")
    out += ["", "## Paired ratios (wins/n) [95% CI]", "comparison | fresh 2015-2024 | original 2000-2004 | pooled 15"]
    v = ["", "## Automatic verdicts (rules fixed before run; ratio > 1 = first-named better)"]
    fmt = lambda c: "-" if c is None else f"{c[0]:.3f} ({c[1]}/{c[2]}) [{c[3]:.2f}, {c[4]:.2f}]"
    for rid, a, b, label in (("RC1", "E1", "C1q", "resolution matters (E1 vs C1q)"),
                             ("RC2", "C3q", "C1q", "rescue (C3q vs C1q)"),
                             ("RC3", "C3q", "E1", "ours vs paper grid (C3q vs E1)")):
        cf = _ci_ratio(runs, s, a, b, fresh)
        out.append(f"{label} | {fmt(cf)} | {fmt(_ci_ratio(runs, s, a, b, orig))} | {fmt(_ci_ratio(runs, s, a, b, allseeds))}")
        if cf is None or cf[2] < len(fresh):
            v.append(f"{rid} {label}: incomplete data ({0 if cf is None else cf[2]} fresh seeds)")
            continue
        if rid == "RC3":
            ok = cf[0] >= 1 / 1.10
            v.append(f"{rid} {label}: {cf[0]:.3f} ({cf[1]}/{cf[2]}) -> " + ("HOLDS (non-inferior)" if ok else "NOT met"))
        else:
            ok = cf[0] > 1.10 and cf[1] >= _need(cf[2])
            v.append(f"{rid} {label}: {cf[0]:.3f} ({cf[1]}/{cf[2]}) -> " + ("HOLDS" if ok else "NOT met"))
    return "\n".join(out + v)


NB27_RULES = """# Notebook 27 rules (fixed and committed before any run; ratio > 1 = first-named better)
Professor's review of 6 Dec: all benchmarks are 1-D in space; higher-dimensional scalability is untested. New: a
d-dimensional grid (GridND) and sampler; problems on (x, y, t) in [0, 1]^3, 20k steps, pool 2^18, otherwise the
protocol of every other run (code 0.21.0). Methods: T0 uniform; T1 fixed DREIS on a fine 12^3 grid (1,728 cells, the
paper's formulas); T1c fixed DREIS on a coarse 3^3 grid (4x coarser per axis, as 25x25 -> 6x6); T3o ours from 3^3 with
octree splits (2x2x2: +7 cells per split); T3k ours from 3^3 with direction-adaptive splits (halve only the axes along
which the residual varies: +1 to +7 cells). Our cap is the fine grid's 1,728 cells; depth <= 3 per axis.
Candidates: 2-D Burgers with an exact sharp planar front, R = 400 and R = 1000 (front width about 32/R: 0.08 and 0.03;
burgers2d_R400, burgers2d_R1000), and a heat equation with a Gaussian peak (sigma = 0.05) moving on a circle
(heatpeak_s0.05).
Step 1, selection pilot (seed 1999 only, never used in the comparison): T1 and T1c on each candidate. A candidate
passes if T1 beats T1c by >= 1.3x and T1 reaches L2RE < 0.1. The passing candidate with the largest T1c/T1 ratio is
used. If none passes, the trained candidate (T1 L2RE < 0.1) with the largest ratio is used and H2-H3 become no-harm
checks (>= 1/1.10); if no candidate trains, step 2 is not run.
Step 2 (seeds 2000-2004, 25 runs): T0, T1, T1c, T3o, T3k on the selected problem.
H1 resolution matters: T1 vs T1c > 1.10 with >= 4/5 (else H2-H3 become no-harm checks).
H2 rescue with octree splits: T3o vs T1c > 1.10 with >= 4/5.
H3 rescue with direction-adaptive splits: T3k vs T1c > 1.10 with >= 4/5.
H4 the 2^d cost: T3k ends with <= 0.75x the cells of T3o (mean over seeds) and T3k vs T3o >= 1/1.10.
H5 ours matches the fine grid: T3o vs T1 >= 1/1.10 and T3k vs T1 >= 1/1.10 (each reported separately).
Reported (no rule): T1 vs T0 (DREIS vs uniform); training time per run of every method; cells; axes halved per split.
Predictions: a Burgers candidate is selected; H1, H2, H3 hold; H4 holds (the front y = x + t/4 varies mostly in x and
y, so most adaptive splits halve 2 axes, not 3); H5 holds for T3k, uncertain for T3o; ours costs < 15% more time per
run than fixed DREIS."""

NB27_PASS, NB27_TRAIN = 1.3, 0.1


def nb27_rules():
    return NB27_RULES.strip()


def nb27_select(runs, candidates=("burgers2d_R400", "burgers2d_R1000", "heatpeak_s0.05"), seed=1999):
    """Step-1 selection. Returns (setting or None, mode in {"rescue", "no-harm", None}, table lines)."""
    val = {(r["exp_id"], r["setting"]): robust(r) for r in runs if r["seed"] == seed and robust(r)}
    lines, passing, trained = ["candidate | T1 (fine) | T1c (coarse) | T1c/T1 | passes"], [], []
    for s in candidates:
        f, c = val.get(("T1", s)), val.get(("T1c", s))
        if f is None or c is None:
            lines.append(f"{s} | {f} | {c} | - | incomplete")
            continue
        ratio = c / f
        ok = ratio >= NB27_PASS and f < NB27_TRAIN
        lines.append(f"{s} | {f:.3e} | {c:.3e} | {ratio:.3f} | {'yes' if ok else 'no'}")
        (passing if ok else trained if f < NB27_TRAIN else []).append((ratio, s))
    if passing:
        sel, mode = max(passing)[1], "rescue"
    elif trained:
        sel, mode = max(trained)[1], "no-harm"
    else:
        sel, mode = None, None
    lines.append(f"SELECTED: {sel} (mode: {mode})")
    return sel, mode, lines


def nb27_report(runs, sel, mode, pilot_lines, seeds=range(2000, 2005)):
    import numpy as np
    seeds = list(seeds)
    out = [nb27_rules(), "", "## Step 1: selection pilot (seed 1999)"] + pilot_lines
    v = ["", "## Automatic verdicts (rules fixed before run; ratio > 1 = first-named better)"]
    if sel is None:
        return "\n".join(out + v + ["No candidate trained: step 2 not run."])
    rs = _subset(runs, sel, seeds)
    gm = lambda rr: float(np.exp(np.mean([np.log(robust(r)) for r in rr]))) if rr else float("nan")
    out += ["", f"## Step 2: {sel}, seeds {seeds[0]}-{seeds[-1]}", "method | n | geo-mean L2RE | mean cells | mean train time (min)"]
    cells = {}
    for e in ("T0", "T1", "T1c", "T3o", "T3k"):
        rr = [r for r in rs if r["exp_id"] == e]
        cl = [(r.get("grid") or {}).get("leaf_count") for r in rr]
        cl = [x for x in cl if x]
        cells[e] = float(np.mean(cl)) if cl else None
        tm = np.mean([r["wall_clock_s"] for r in rr]) / 60 if rr else float("nan")
        out.append(f"{e} | {len(rr)} | {gm(rr):.3e} | {cells[e] if cells[e] is None else round(cells[e])} | {tm:.1f}")
    fmt = lambda c: "-" if c is None else f"{c[0]:.3f} ({c[1]}/{c[2]}) [{c[3]:.2f}, {c[4]:.2f}]"
    out += ["", "## Paired ratios (wins/n) [95% CI]"]
    C = {}
    for a, b in (("T1", "T1c"), ("T3o", "T1c"), ("T3k", "T1c"), ("T3k", "T3o"), ("T3o", "T1"), ("T3k", "T1"), ("T1", "T0")):
        C[(a, b)] = _ci_ratio(rs, sel, a, b, seeds)
        out.append(f"{a} vs {b} | {fmt(C[(a, b)])}")
    full = lambda c: c is not None and c[2] == len(seeds)
    better = lambda c: c[0] > 1.10 and c[1] >= _need(c[2])
    c = C[("T1", "T1c")]
    h1 = full(c) and better(c)
    v.append(f"H1 resolution matters (T1 vs T1c): " + (f"{c[0]:.3f} ({c[1]}/{c[2]}) -> " + ("HOLDS" if h1 else "NOT met") if full(c) else "incomplete data"))
    rescue = h1 and mode == "rescue"
    for hid, e, lab in (("H2", "T3o", "octree"), ("H3", "T3k", "direction-adaptive")):
        c = C[(e, "T1c")]
        if not full(c):
            v.append(f"{hid} {lab} ({e} vs T1c): incomplete data"); continue
        if rescue:
            v.append(f"{hid} rescue, {lab} ({e} vs T1c): {c[0]:.3f} ({c[1]}/{c[2]}) -> " + ("HOLDS" if better(c) else "NOT met"))
        else:
            v.append(f"{hid} no-harm check, {lab} ({e} vs T1c): {c[0]:.3f} ({c[1]}/{c[2]}) -> " + ("no harm" if c[0] >= 1 / 1.10 else "HARM"))
    c = C[("T3k", "T3o")]
    if full(c) and cells["T3o"] and cells["T3k"]:
        q = cells["T3k"] / cells["T3o"]
        ok = q <= 0.75 and c[0] >= 1 / 1.10
        v.append(f"H4 2^d cost: T3k/T3o cells {q:.3f}, T3k vs T3o {c[0]:.3f} ({c[1]}/{c[2]}) -> " + ("HOLDS" if ok else "NOT met"))
    else:
        v.append("H4 2^d cost: incomplete data")
    for e in ("T3o", "T3k"):
        c = C[(e, "T1")]
        v.append(f"H5 {e} vs T1 (fine grid): " + (f"{c[0]:.3f} ({c[1]}/{c[2]}) -> " + ("HOLDS (non-inferior)" if c[0] >= 1 / 1.10 else "NOT met") if full(c) else "incomplete data"))
    return "\n".join(out + v)

NB23_RULES = """# Notebook 23 rules (fixed before any run; seeds 2000–2004; ratio > 1 = first-named better)
Professor's suggestions 1 and 2 of 2 Dec. Existing runs: C3q (ours from 6x6: hot leaves split 2x2, hottest first),
D3q (direction-adaptive), E1 (fixed DREIS, paper grid), E4 (fixed 50x50), F1 (fixed 100x100), F3 (ours from 50x50).

Part 1, benefit-ranked splitting. C3b = C3q, but each grid event adds as many cells as the hot rule would and chooses
the leaves and the split shape (x half, t half or 2x2) with the largest estimated benefit per added cell,
B = A sqrt(mean f^2) - sum_children A_ch sqrt(mean_ch f^2), f = r^2, from the probes collected since the last grid
event (no extra residual evaluations). Its cell cap is C3q's mean final cell count on these seeds (Burgers 329,
Sharp Burgers 404, Schrödinger 352), so both end with about the same cells and only the choice of splits differs.
Burgers, Sharp Burgers (nu/2), Schrödinger.
BB1 better: C3b vs C3q > 1.10 with >= 4/5, per PDE.
BB2 no harm: C3b vs C3q >= 1/1.10, per PDE.
Reported (no rule): C3b vs D3q; C3b vs E1; cells; split shapes (x / t / 2x2).

Part 2, probe-staleness bonus. Xs = X, but leaves unprobed for >= 10 steps (the energy average's time constant,
1/(1 - beta_E)) are probed first, oldest first, up to 25% of the 200 leaves probed per refresh. Tested where leaves
go unprobed: Burgers E4, F1, F3 and Schrödinger E4, F3 (5 pairs).
ST1 better: Xs vs X > 1.10 with >= 4/5, per pair.
ST2 no harm: Xs vs X >= 1/1.10, per pair.
Reported (no rule): Xs vs E1 (does the bonus close the gap of over-fine grids to the paper grid?); probe gaps
(median / max steps since last probe, share of leaves unprobed > 10 steps) for the bonus runs.

Predictions: BB1 fails on all three PDEs (most splits happen before ~10k steps, where hottest-first already captures
62-79% of the achievable benefit); BB2 holds on all three; C3b splits mostly by halving, along x more than t on the
two Burgers problems. ST1 fails on all five pairs (the stale leaves hold less sampling mass than their share of
leaves); ST2 holds on all five; the bonus lowers the longest probe gap on every grid."""


def nb23_rules():
    return NB23_RULES.strip()


NB23_BEN_PDES = ("burgers", "burgers_sharp", "schrodinger")
NB23_STALE_PAIRS = (("E4", "burgers"), ("F1", "burgers"), ("F3", "burgers"), ("E4", "schrodinger"), ("F3", "schrodinger"))


def nb23_report(runs, seeds=range(2000, 2005), ben_pdes=NB23_BEN_PDES, stale_pairs=NB23_STALE_PAIRS):
    """Notebook 23 automatic verdicts BB1–BB2 and ST1–ST2."""
    import numpy as np
    seeds = list(seeds)
    f_ = lambda t: "-" if t[0] is None or not t[2] else f"{t[0]:.3f} ({t[1]}/{t[2]})"
    gm = lambda rr: np.exp(np.mean([np.log(robust(r)) for r in rr])) if rr else float("nan")
    out, v = [nb23_rules()], ["", "## Automatic verdicts (rules fixed before run)"]
    out += ["", "## Part 1: benefit-ranked splitting",
            "PDE | C3q | C3b | C3b vs C3q (wins/n) | C3b vs D3q | C3b vs E1 | cells C3q / C3b / D3q | C3b shapes x / t / 2x2"]
    for s in ben_pdes:
        rs = _subset(runs, s, seeds)
        get = lambda e: [r for r in rs if r["exp_id"] == e and robust(r)]
        cells = lambda e: f"{np.mean([r['grid']['leaf_count'] for r in get(e)]):.0f}" if get(e) else "-"
        b = get("C3b")
        shp = "-" if not b else " / ".join(f"{np.mean([(r['grid'].get(k) or 0) for r in b]):.0f}" for k in ("split_x", "split_t", "split_xt"))
        t = _paired(rs, s, "C3q", "C3b")
        out.append(f"{s} | {gm(get('C3q')):.3e} | {gm(b):.3e} | {f_(_paired(rs, s, 'C3b', 'C3q'))} | {f_(_paired(rs, s, 'C3b', 'D3q'))} | "
                   f"{f_(_paired(rs, s, 'C3b', 'E1'))} | {cells('C3q')} / {cells('C3b')} / {cells('D3q')} | {shp}")
        r1, w1, n1 = _paired(rs, s, "C3b", "C3q")
        if r1 is None or n1 < len(seeds):
            v.append(f"BB {s}: incomplete data")
            continue
        v.append(f"BB1 {s} C3b vs C3q: {r1:.3f} ({w1}/{n1}) -> " + ("HOLDS (better)" if r1 > 1.10 and w1 >= _need(n1) else "NOT met"))
        v.append(f"BB2 {s} C3b vs C3q: {r1:.3f} ({w1}/{n1}) -> " + ("no harm" if r1 >= 1 / 1.10 else "HARM"))
    out += ["", "## Part 2: probe-staleness bonus",
            "grid | PDE | X | Xs | Xs vs X (wins/n) | X vs E1 | Xs vs E1 | Xs probe gap median / max, share > 10 steps"]
    for e, s in stale_pairs:
        rs = _subset(runs, s, seeds)
        get = lambda x: [r for r in rs if r["exp_id"] == x and robust(r)]
        xs = get(e + "s")
        gap = "-" if not xs or xs[0]["grid"].get("age_median") is None else (
            f"{np.mean([r['grid']['age_median'] for r in xs]):.1f} / {np.mean([r['grid']['age_max'] for r in xs]):.0f}, "
            f"{np.mean([r['grid']['age_gt10'] for r in xs]):.2f}")
        out.append(f"{e} | {s} | {gm(get(e)):.3e} | {gm(xs):.3e} | {f_(_paired(rs, s, e + 's', e))} | "
                   f"{f_(_paired(rs, s, e, 'E1'))} | {f_(_paired(rs, s, e + 's', 'E1'))} | {gap}")
        r2, w2, n2 = _paired(rs, s, e + "s", e)
        if r2 is None or n2 < len(seeds):
            v.append(f"ST {e} {s}: incomplete data")
            continue
        v.append(f"ST1 {e} {s} {e}s vs {e}: {r2:.3f} ({w2}/{n2}) -> " + ("HOLDS (better)" if r2 > 1.10 and w2 >= _need(n2) else "NOT met"))
        v.append(f"ST2 {e} {s} {e}s vs {e}: {r2:.3f} ({w2}/{n2}) -> " + ("no harm" if r2 >= 1 / 1.10 else "HARM"))
    return "\n".join(out + v)


# ---------------------------------------------------------------------------------------------------------------------
# Notebook 28 (professor's review of 7 Dec): a 3-D problem where the grid limits accuracy
NB28_RULES = """# Notebook 28 rules (fixed and committed before any run; ratio > 1 = first-named better)
Professor's review of 7 Dec: "add at least one higher-dimensional problem where the grid really does limit accuracy
(chosen by first showing coarse and fine fixed grids differ clearly)". In notebook 27 no candidate was grid-sensitive:
the front was given by the initial and boundary data and every sampler reached 5e-4. New candidates: a Burgers shock
that forms inside the domain from a smooth start, on (x, y, t) in [-1, 1]^2 x [0, 1], with exact Cole-Hopf references:
  shock3d_x          u_t + u u_x = nu (u_xx + u_yy), u0 = -sin(pi x), nu = 0.01/pi; shock on the plane x = 0
                     (faces x = +-1: u = 0; faces y = +-1: u_y = 0, so no shock data on the boundary);
  shock3d_diag       u_t + u (u_x + u_y) = 2 nu (u_xx + u_yy), u0 = -sin(pi (x + y)/2), nu = 0.01/pi; the same shock on
                     the oblique plane x + y = 0 (Dirichlet data on the side faces);
  shock3d_diag_sharp as shock3d_diag with nu = 0.005/pi (the 1-D sharper shock).
40k steps, pool 2^20 (>= 64 points in the smallest cell ours can make; here 256), otherwise the protocol of every run
(code 0.22.0). Methods: V0 uniform; V1 fixed DREIS on a fine 16^3 grid (4,096 cells, the paper's formulas); V1c fixed
DREIS on a coarse 4^3 grid (4x coarser per axis, as 25x25 -> 6x6); V3o ours from 4^3 with octree splits; V3k ours from
4^3 with direction-adaptive splits. Our cap is the fine grid's 4,096 cells; depth <= 2 per axis (finest cells = V1's).

Step 1, selection pilot (seeds 1998 and 1999, never used in the comparison): V1 and V1c on each candidate. A candidate
passes if, on both seeds, V1 reaches L2RE < 0.1 and beats V1c by >= 1.3x. The passing candidate with the largest
geometric-mean V1c/V1 ratio is used. If none passes, step 2 is not run and the result is reported as is.
Step 2 (seeds 2000-2009, 50 runs): V0, V1, V1c, V3o, V3k on the selected problem. Better = ratio > 1.10 with >= 8/10
wins; non-inferior = ratio >= 1/1.10. Every ratio is reported with its 95% CI.
H1 the grid matters on fresh seeds: V1 vs V1c better (else H2-H3 become no-harm checks).
H2 rescue with octree splits: V3o vs V1c better.
H3 rescue with direction-adaptive splits (primary): V3k vs V1c better.
H4 the 2^d cost: V3k ends with <= 0.75x the cells of V3o (mean over seeds) and V3k vs V3o non-inferior.
H5 ours matches the fine grid: V3o vs V1 and V3k vs V1 non-inferior (each reported separately).
Reported (no rule): V1 vs V0 (DREIS vs uniform); training time per run; cells; axes halved per split; points per
smallest cell.
Predictions: at least one candidate passes (1-D Burgers: 25x25 vs 6x6 1.68x); H1, H2, H3 hold; H4 holds (the shock is
nearly stationary in t after it forms, so adaptive splits halve x only (shock3d_x) or x and y (diag), rarely t); H5
holds for V3k, uncertain for V3o; ours costs <= 15% more time per run than fixed DREIS on the fine grid."""
NB28_PASS, NB28_TRAIN = 1.3, 0.1


def nb28_rules():
    return NB28_RULES.strip()


def nb28_select(runs, candidates=("shock3d_x", "shock3d_diag", "shock3d_diag_sharp"), seeds=(1998, 1999)):
    """Step-1 selection. Returns (setting or None, table lines)."""
    import numpy as np
    val = {(r["exp_id"], r["setting"], r["seed"]): robust(r) for r in runs if r["seed"] in seeds and robust(r)}
    lines, passing = ["candidate | seed | V1 (fine) | V1c (coarse) | V1c/V1"], []
    for s in candidates:
        rat, ok = [], True
        for sd in seeds:
            f, c = val.get(("V1", s, sd)), val.get(("V1c", s, sd))
            if f is None or c is None:
                lines.append(f"{s} | {sd} | {f} | {c} | incomplete"); ok = False; continue
            rat.append(c / f)
            ok = ok and c / f >= NB28_PASS and f < NB28_TRAIN
            lines.append(f"{s} | {sd} | {f:.3e} | {c:.3e} | {c / f:.3f}")
        g = float(np.exp(np.mean(np.log(rat)))) if rat else float("nan")
        lines.append(f"{s} | geo-mean | | | {g:.3f} -> " + ("passes" if ok and len(rat) == len(seeds) else "does not pass"))
        if ok and len(rat) == len(seeds):
            passing.append((g, s))
    sel = max(passing)[1] if passing else None
    lines.append(f"SELECTED: {sel}" + ("" if sel else " (no candidate passed: step 2 is not run)"))
    return sel, lines


def nb28_report(runs, sel, pilot_lines, seeds=range(2000, 2010)):
    import numpy as np
    seeds = list(seeds)
    out = [nb28_rules(), "", "## Step 1: selection pilot (seeds 1998, 1999)"] + pilot_lines
    v = ["", "## Automatic verdicts (rules fixed before run; ratio > 1 = first-named better)"]
    if sel is None:
        return "\n".join(out + v + ["No candidate passed the pilot: step 2 not run."])
    rs = _subset(runs, sel, seeds)
    gm = lambda rr: float(np.exp(np.mean([np.log(robust(r)) for r in rr]))) if rr else float("nan")
    out += ["", f"## Step 2: {sel}, seeds {seeds[0]}-{seeds[-1]}",
            "method | n | geo-mean L2RE | mean cells | mean train time (min) | axes halved per split (1/2/3)"]
    cells = {}
    for e in ("V0", "V1", "V1c", "V3o", "V3k"):
        rr = [r for r in rs if r["exp_id"] == e]
        g = [(r.get("grid") or {}) for r in rr]
        cl = [x.get("leaf_count") for x in g if x.get("leaf_count")]
        cells[e] = float(np.mean(cl)) if cl else None
        ax = "/".join(str(sum(int(x.get(f"split_axes{k}") or 0) for x in g)) for k in (1, 2, 3))
        tm = np.mean([r["wall_clock_s"] for r in rr]) / 60 if rr else float("nan")
        out.append(f"{e} | {len(rr)} | {gm(rr):.3e} | {cells[e] if cells[e] is None else round(cells[e])} | {tm:.1f} | {ax}")
    fmt = lambda c: "-" if c is None else f"{c[0]:.3f} ({c[1]}/{c[2]}) [{c[3]:.2f}, {c[4]:.2f}]"
    out += ["", "## Paired ratios (wins/n) [95% CI]"]
    C = {}
    for a, b in (("V1", "V1c"), ("V3o", "V1c"), ("V3k", "V1c"), ("V3k", "V3o"), ("V3o", "V1"), ("V3k", "V1"), ("V1", "V0")):
        C[(a, b)] = _ci_ratio(rs, sel, a, b, seeds)
        out.append(f"{a} vs {b} | {fmt(C[(a, b)])}")
    full = lambda c: c is not None and c[2] == len(seeds)
    better = lambda c: c[0] > 1.10 and c[1] >= _need(c[2])
    c = C[("V1", "V1c")]
    h1 = full(c) and better(c)
    v.append("H1 grid matters (V1 vs V1c): " + (f"{fmt(c)} -> " + ("HOLDS" if h1 else "NOT met") if full(c) else "incomplete data"))
    for hid, e, lab in (("H2", "V3o", "octree"), ("H3", "V3k", "direction-adaptive")):
        c = C[(e, "V1c")]
        if not full(c):
            v.append(f"{hid} {lab} ({e} vs V1c): incomplete data"); continue
        if h1:
            v.append(f"{hid} rescue, {lab} ({e} vs V1c): {fmt(c)} -> " + ("HOLDS" if better(c) else "NOT met"))
        else:
            v.append(f"{hid} no-harm check, {lab} ({e} vs V1c): {fmt(c)} -> " + ("no harm" if c[0] >= 1 / 1.10 else "HARM"))
    c = C[("V3k", "V3o")]
    if full(c) and cells["V3o"] and cells["V3k"]:
        q = cells["V3k"] / cells["V3o"]
        v.append(f"H4 2^d cost: V3k/V3o cells {q:.3f}, V3k vs V3o {fmt(c)} -> "
                 + ("HOLDS" if q <= 0.75 and c[0] >= 1 / 1.10 else "NOT met"))
    else:
        v.append("H4 2^d cost: incomplete data")
    for e in ("V3o", "V3k"):
        c = C[(e, "V1")]
        v.append(f"H5 {e} vs V1 (fine grid): " + (f"{fmt(c)} -> " + ("HOLDS (non-inferior)" if c[0] >= 1 / 1.10 else "NOT met") if full(c) else "incomplete data"))
    return "\n".join(out + v)


# ---------------------------------------------------------------------------------------------------------------------
# Notebook 29 (professor's review of 7 Dec): abstract claims on 5 seeds extended to 10-15
NB29_RULES = """# Notebook 29 rules (fixed and committed before any run; ratio > 1 = first-named better)
Professor's review of 7 Dec: "bring every claim in the abstract and conclusion up to at least 10-15 seeds". Three
abstract claims rest on 5 seeds. Existing configurations and code paths only (code 0.22.0); 65 new runs.
Verdicts use the new seeds only; the earlier verdicts stay as recorded; pooled estimates with 95% CIs are reported.
Q1 area weighting (Burgers; the ablation used seeds 2010-2014, now A_lit on 2000-2009; C3q, C1q exist):
   Q1a ours vs ours without area weighting: C3q vs A_lit > 1.10 with >= 8/10 (5 seeds: 2.14x, 5/5).
   Q1b no refinement beats ours without area weighting: C1q vs A_lit > 1.10 with >= 8/10 (5 seeds: 1.43x, 5/5).
Q2 ours matches the tuned grid on Schrodinger (E1 on 2005-2009; C3q exists): C3q vs E1 >= 1/1.10 on the 5 new seeds
   (5 seeds: 1.02, 3/5, CI 0.91-1.15); the 10-seed estimate with CI is the reported effect.
Q3 shifted and stretched starting grids (Burgers; notebook 21 rules GF1-GF5 re-evaluated on the new seeds 2005-2009;
   the 6x6, 12x12 and 25x25 grids already have these seeds):
   Q3a (primary; GF3) grid chosen at random: ours vs fixed > 1.10 with >= 4/5 (5 seeds: 1.17x, 5/5).
   Q3b never worse: ours vs fixed >= 1/1.10 on every one of the 8 grids, 10 seeds pooled (5 seeds: lowest 0.999).
   GF1, GF2, GF4, GF5 are recomputed on 2005-2009 and on 2000-2009 and reported (no new rule).
Known before these rules were written (disclosed): the unshifted 6x6, 12x12 and 25x25 grids already have seeds
2005-2009 for both methods; there ours vs fixed is 1.61, 1.27 and 0.89 (10 seeds: 1.70, 1.28, 0.94 with 4/10 wins).
So the abstract's "never worse on any grid" no longer holds as stated over 10 seeds and will be rephrased whatever
Q3b gives; Q3a and Q3b depend on these known values and on the 5 new grids, and only the new grids are unseen.
Predictions: Q1a, Q1b, Q2, Q3a hold; the Q3a ratio is lower than 1.17 (regression to the mean); Q3b holds (the known
25x25 value 0.94 is inside the margin); GF2 fails again (ours is not less grid-sensitive)."""


def nb29_rules():
    return NB29_RULES.strip()


def nb29_report(runs):
    import numpy as np
    out = [nb29_rules()]
    v = ["", "## Automatic verdicts (rules fixed before run; ratio > 1 = first-named better)"]
    fmt = lambda c: "-" if c is None else f"{c[0]:.3f} ({c[1]}/{c[2]}) [{c[3]:.2f}, {c[4]:.2f}]"
    better = lambda c, n: c is not None and c[2] == n and c[0] > 1.10 and c[1] >= _need(n)
    new1, old1 = list(range(2000, 2010)), list(range(2010, 2015))
    out += ["", "## Q1 area weighting (Burgers)", "comparison | new 2000-2009 | earlier 2010-2014 | pooled 15"]
    for a, b, q in (("C3q", "A_lit", "Q1a"), ("C1q", "A_lit", "Q1b")):
        cn, co, cp = (_ci_ratio(runs, "burgers", a, b, sd) for sd in (new1, old1, new1 + old1))
        out.append(f"{a} vs {b} | {fmt(cn)} | {fmt(co)} | {fmt(cp)}")
        v.append(f"{q} {a} vs {b}: {fmt(cn)} -> " + ("HOLDS" if better(cn, 10) else
                 ("incomplete data" if cn is None or cn[2] < 10 else "NOT met")))
    new2, old2 = list(range(2005, 2010)), list(range(2000, 2005))
    cn, co, cp = (_ci_ratio(runs, "schrodinger", "C3q", "E1", sd) for sd in (new2, old2, new2 + old2))
    out += ["", "## Q2 Schrodinger, ours vs tuned grid", f"C3q vs E1 | new 2005-2009 {fmt(cn)} | earlier {fmt(co)} | pooled 10 {fmt(cp)}"]
    v.append("Q2 C3q vs E1 (new seeds): " + (f"{fmt(cn)} -> " + ("HOLDS (non-inferior)" if cn[0] >= 1 / 1.10 else "NOT met")
                                              if cn is not None and cn[2] == 5 else "incomplete data"))
    out += ["", "## Q3 grid family, new seeds 2005-2009", grid_family_report(runs, seeds=new2).split("## Burgers grid family", 1)[-1]]
    out += ["", "## Q3 grid family, pooled 2000-2009", grid_family_report(runs, seeds=old2 + new2).split("## Burgers grid family", 1)[-1]]
    from .experiments import NB21_FAMILY
    rs = [r for r in runs if r["setting"] == "burgers" and r["seed"] in new2]
    L = {}
    for r in rs:
        if robust(r):
            L.setdefault(r["exp_id"], {})[r["seed"]] = robust(r)
    ids = [x for p in NB21_FAMILY.values() for x in p]
    sd = [k for k in new2 if all(k in L.get(e, {}) for e in ids)]
    if len(sd) == 5:
        fixed = [f for f, _ in NB21_FAMILY.values()]; ours = [o for _, o in NB21_FAMILY.values()]
        lr = np.array([np.mean([np.log(L[f][k]) for f in fixed]) - np.mean([np.log(L[o][k]) for o in ours]) for k in sd])
        r3, w3 = float(np.exp(lr.mean())), int((lr > 0).sum())
        v.append(f"Q3a (GF3, new seeds) random grid: ours vs fixed {r3:.3f} ({w3}/5) -> "
                 + ("HOLDS" if r3 > 1.10 and w3 >= 4 else "NOT met"))
    else:
        v.append(f"Q3a: incomplete data ({len(sd)}/5 seeds)")
    worst, ok, n_ok = None, True, 0
    for g, (f, o) in NB21_FAMILY.items():
        c = _ci_ratio(runs, "burgers", o, f, old2 + new2)
        if c is None or c[2] < 10:
            ok = False; continue
        n_ok += 1
        if worst is None or c[0] < worst[1][0]:
            worst = (g, c)
        ok = ok and c[0] >= 1 / 1.10
    if n_ok == len(NB21_FAMILY):
        v.append(f"Q3b never worse (10 seeds, every grid): lowest {worst[0]} {fmt(worst[1])} -> " + ("HOLDS" if ok else "NOT met"))
    else:
        v.append(f"Q3b: incomplete data ({n_ok}/{len(NB21_FAMILY)} grids with 10 seeds)")
    return "\n".join(out + v)
