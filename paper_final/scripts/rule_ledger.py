"""Rule ledger for the supplement: every decision rule fixed before a run, plus the post hoc analyses quoted in the paper.

For each rule the paired effect (geometric-mean error ratio, > 1 = first-named better), its 95% t-interval on log-ratios
and the seed wins are recomputed from results/v2_all with the same seeds the rule named. The outcome column is the
verdict printed by the notebook's own report (dreis_lab/analysis.py) and is never recomputed here; where the report
also printed the ratio, the recomputed value is checked against it (an assertion fails on a mismatch).

Labels
  C  confirmatory: rule committed before the run AND evaluated only on seeds never used for this comparison, testing
     an effect seen earlier (a replication).
  E  exploratory: rule committed before the run, but the first test of the idea, or evaluated on seeds that had
     already been seen for this comparison.
  P  post hoc: no rule was committed before the data were seen (reanalyses, descriptive numbers).
  -  registered but not run.

Run from the project root: .venv/bin/python paper_final/scripts/rule_ledger.py
Writes paper_final/supplement_ledger.tex (longtable rows) and docs/RULE_LEDGER.md."""
import collections
import numpy as np
from scipy import stats
from dreis_lab.analysis import load_runs, robust

runs = load_runs("results/v2_all")
_V = collections.defaultdict(dict)
for _r in runs:
    for _m in ("l2re", "param_err"):
        _v = robust(_r, _m)
        if _v:
            _V[(_r["exp_id"], _r["setting"], _m)][_r["seed"]] = _v


def pair(a, b, s, seeds, metric="l2re"):
    va, vb = _V[(a, s, metric)], _V[(b, s, metric)]
    common = sorted(set(va) & set(vb) & set(seeds))
    assert common, (a, b, s)
    lr = np.log(np.array([vb[k] / va[k] for k in common]))
    n = len(lr)
    g = float(np.exp(lr.mean()))
    if n > 1:
        h = stats.t.ppf(0.975, n - 1) * lr.std(ddof=1) / np.sqrt(n)
        lo, hi = float(np.exp(lr.mean() - h)), float(np.exp(lr.mean() + h))
    else:
        lo = hi = float("nan")
    return g, lo, hi, int((lr > 0).sum()), n


O, F, T, ALL10, ALL15 = range(2000, 2005), range(2005, 2010), range(2010, 2015), range(2000, 2010), range(2000, 2015)
B, S, SH, K, P2 = "burgers", "schrodinger", "burgers_sharp", "kdv", "poisson_peak"
ROWS = []


def R(nb, rid, lab, what, a, b, s, seeds, bar, outcome, rec=None, metric="l2re"):
    """A rule on one paired comparison. rec: ratio printed by the notebook report (checked to 2-3 decimals)."""
    g, lo, hi, w, n = pair(a, b, s, seeds, metric)
    if rec is not None:
        nd = len(str(rec).split(".")[1])
        assert abs(round(g, nd) - rec) <= 1.01 * 10 ** -nd, (nb, rid, g, rec)
    eff = f"{g:.3f} [{lo:.2f}, {hi:.2f}]" if n > 1 else f"{g:.3f}"
    ROWS.append((nb, rid, lab, what, f"{a} vs {b}", f"{s}, {min(seeds)}–{max(seeds)}" if len(seeds) > 1 else s,
                 eff, f"{w}/{n}", bar, outcome))


def N(nb, rid, lab, what, effect, bar, outcome, comp="", seeds="", wins=""):
    """A rule or analysis that is not a single paired ratio (spreads, cell counts, counts)."""
    ROWS.append((nb, rid, lab, what, comp, seeds, effect, wins, bar, outcome))


BETTER = "> 1.10, ≥ 4/5"
NONINF = "≥ 1/1.10"
# ---- notebook 05: multi-seed comparison on the paper grids (seeds 2000-2004) ----
R("05", "-", "E", "ours from the paper grid vs DREIS", "E3", "E1", B, O, BETTER, "not better")
R("05", "-", "E", "2× finer fixed grid vs paper grid", "E4", "E1", B, O, BETTER, "not better")
R("05", "-", "E", "literal V1 refinement vs DREIS", "E5", "E1", B, O, BETTER, "not better")
R("05", "-", "E", "ours from the paper grid vs DREIS", "E3", "E1", "vcms_sd", O, BETTER, "not better")
# ---- notebook 06: 2x coarser start (rules fixed 30 Sep) ----
R("06", "R1", "E", "coarse grid hurts fixed DREIS", "E1", "C1", B, O, "> 1/0.90, ≥ 4/5", "holds")
R("06", "R2", "E", "ours rescues the 2× coarser start", "C3", "C1", B, O, "> 1.10, ≥ 4/5; vs E1 ≥ 0.90; cells ≤ 625", "holds (vs E1 0.94, 454 cells)")
R("06", "R1", "E", "coarse grid hurts fixed DREIS", "E1", "C1", "vcms_sd", O, "> 1/0.90, ≥ 4/5", "not met (resolution irrelevant)")
R("06", "R3", "E", "E5's gain is concentration (α = 3.9 control)", "E6", "E5", B, O, "within [0.90, 1.10]", "not met")
# ---- notebook 07: coarse start on the other PDEs and the 4x coarser Burgers start ----
R("07", "R1", "E", "2× coarser grid hurts (Allen–Cahn)", "E1", "C1", "allen_cahn", range(2000, 2003), "> 1/0.90, all 3 wins", "not met", 0.94)
R("07", "R1", "E", "2× coarser grid hurts (Schrödinger)", "E1", "C1", S, O, "> 1/0.90, ≥ 4/5", "not met", 1.06)
R("07", "R1", "E", "2× coarser grid hurts (VCMS-FL)", "E1", "C1", "vcms_fl", range(2000, 2003), "> 1/0.90, all 3 wins", "not met", 1.04)
R("07", "R1", "E", "2× coarser grid hurts (KdV)", "E1", "C1", K, range(2000, 2003), "> 1/0.90, all 3 wins", "not met (2/3)", 1.25)
R("07", "R1", "E", "4× coarser grid hurts (Burgers)", "E1", "C1q", B, O, "> 1/0.90, ≥ 4/5", "holds")
R("07", "R2", "E", "ours rescues the 4× coarser start (Burgers)", "C3q", "C1q", B, O, "> 1.10, ≥ 4/5; vs E1 ≥ 0.90", "holds")
R("07", "R2", "P", "same, fresh block (no rule named this pair)", "C3q", "C1q", B, F, "-", "1.61, 5/5")
R("07", "R2", "P", "same, fresh block of the ablation (no rule)", "C3q", "C1q", B, T, "-", "1.50, 5/5")
R("07", "R1+R2", "E", "Burgers 4× rescue, all 15 seeds (paper)", "C3q", "C1q", B, ALL15, "R1 and R2 as above", "holds (R1 1.68, 14/15)", 1.63)
R("07", "R1", "E", "2× coarser Burgers, pooled 10 seeds", "E1", "C1", B, ALL10, "> 1/0.90, ≥ 9/10", "not met (8/10)", 1.41)
# ---- notebook 08: confirmation, mechanism, Schrodinger 4x ----
R("08", "V1", "C", "ours from 6×6 beats DREIS on its grid (1.19× on 2000–04)", "C3q", "E1", B, F, BETTER, "NOT confirmed (claim retracted)")
R("08", "V2", "E", "full probe coverage reproduces the gain", "M1", "E1", B, O, "share of C3q gain ≥ 50%", "holds (134%)", 1.26)
R("08", "V3", "E", "ours from 6×5 vs DREIS (Schrödinger)", "C3q", "E1", S, O, "> 1.10, 5/5", "not met", 1.02)
# ---- notebook 09: probe coverage and reuse ----
R("09", "-", "C", "full probe coverage (M1), fresh seeds", "M1", "E1", B, F, BETTER, "NOT confirmed", 0.86)
R("09", "-", "E", "reuse of high-residual probes in the batch", "E1R", "E1", B, ALL10, "> 1.10, ≥ 8/10", "no improvement (worse)", 0.15)
R("09", "-", "E", "probe coverage + reuse", "M1R", "E1", B, ALL10, "> 1.10, ≥ 8/10", "no improvement (worse)", 0.21)
R("09", "-", "E", "ours with full coverage", "C3c", "E1", B, ALL10, "> 1.10, ≥ 8/10", "no improvement", 1.09)
R("09", "-", "E", "ours with full coverage + reuse", "C3cR", "E1", B, ALL10, "> 1.10, ≥ 8/10", "no improvement (worse)", 0.33)
# ---- notebooks 10 / 10b: grid sensitivity ----
N("10", "S1", "E", "fixed DREIS is grid-sensitive (Burgers)", "worst/best 1.68", "≥ 1.30", "holds", "C1q / E1", "burgers, 2000–2014")
N("10", "S2", "E", "ours within 10% of the best fixed grid from every start", "0.97, 0.91, 0.96, 0.92", "all ≥ 0.909", "NOT met (2× coarser start 0.905)", "C3q, C3, E3, F3 / E1", "burgers")
R("10", "S3", "E", "merging helps from a 2× finer start", "F3m", "F3", B, ALL10, BETTER.replace("4/5", "8/10"), "not met", 1.00)
R("10", "S4", "E", "an over-fine fixed grid hurts", "E1", "F1", B, ALL10, "> 1/0.90, ≥ 8/10", "not met (7/10)", 1.13)
N("10b", "S1", "E", "fixed DREIS is grid-sensitive (Schrödinger)", "worst/best 1.13", "≥ 1.30", "NOT met", "C1q / E1", "schrodinger")
N("10b", "S2", "E", "ours within 10% of the best fixed grid", "1.02, 1.02, 0.95, 0.97", "all ≥ 0.909", "holds", "C3q, C3, E3, F3 / E1", "schrodinger")
R("10b", "S3", "E", "merging helps (Schrödinger)", "F3m", "F3", S, O, BETTER, "not met", 1.00)
# ---- notebook 11: ablation on fresh seeds 2010-2014 (variant vs full method; < 1 = variant worse) ----
AB = "MATTERS: < 1/1.10 with ≥ 4/5 losses"
R("11", "A", "E", "paper formulas on the tree (no area weighting)", "A_lit", "C3q", B, T, AB, "MATTERS (predicted)", 0.47)
R("11", "A", "E", "split only along t", "A_b2t", "C3q", B, T, AB, "MATTERS", 0.65)
R("11", "A", "E", "split only along x", "A_b2x", "C3q", B, T, AB, "no effect (4.7× fewer cells)", 1.03)
R("11", "A", "E", "grid events every 2000 steps", "A_KG2000", "C3q", B, T, AB, "MATTERS", 0.91)
R("11", "A", "E", "plain neighbour means (no contact weights)", "A_adj", "C3q", B, T, AB, "no effect", 0.97)
R("11", "A", "E", "max depth 2 instead of 3", "A_D2", "C3q", B, T, AB, "no effect (0/5)", 0.91)
R("11", "A", "E", "split threshold 3 instead of 2", "A_th3", "C3q", B, T, AB, "no effect (0/5)", 0.92)
N("11", "A", "E", "eight further variants (count weights, P = 1, no warm-up, no cap, θ = 1.5, K_G = 100, ...)", "0.99–1.04", AB, "no effect", "vs C3q", "burgers, 2010–2014")
R("11", "-", "P", "fixed 6×6 vs ours (rescue on the ablation seeds)", "C1q", "C3q", B, T, "-", "0.67")
# ---- notebook 12: direction-adaptive splitting (Burgers 2000-2009, Schrodinger 2000-2004) ----
R("12", "R1", "E", "D keeps accuracy from 6×6 (Burgers)", "D3q", "C3q", B, ALL10, NONINF, "holds; cells added 0.46×")
R("12", "R1", "E", "D at equal cell budget, paper grid (Burgers)", "D3", "E3", B, ALL10, NONINF, "holds; R2 cells ≤ 0.60× NOT met (0.98×)")
R("12", "R1", "E", "D keeps accuracy from 6×5 (Schrödinger)", "D3q", "C3q", S, O, NONINF, "holds; cells added 0.56×", 1.01)
R("12", "R1", "E", "D at equal budget (Schrödinger)", "D3", "E3", S, O, NONINF, "holds; R2 NOT met (1.00×)", 1.01)
# ---- notebook 13: direction-adaptive confirmation on fresh seeds 2010-2014 ----
R("13", "C1", "C", "D vs 2×2 from 6×6, fresh seeds", "D3q", "C3q", B, T, "> 1.05, ≥ 4/5", "NOT confirmed (narrow miss)", 1.045)
R("13", "C2", "C", "D vs 2×2 at equal cells, fresh seeds", "D3", "E3", B, T, "> 1.05, ≥ 4/5", "CONFIRMED", 1.098)
R("13", "C3", "E", "D from 6×6 vs DREIS on its grid", "D3q", "E1", B, ALL15, "> 1.10, ≥ 12/15", "not met", 1.045)
R("13", "M1", "E", "D + merging keeps accuracy", "D3m", "F3m", B, O, NONINF, "holds", 1.095)
N("13", "M2", "E", "D + merging saves cells", "cells 0.90×", "≤ 0.85×", "NOT met", "D3m / F3m", "burgers, 2000–2004")
# ---- notebook 13b: KdV 4x coarser ----
R("13b", "K1", "E", "KdV is grid-sensitive at 9×7", "E1", "C1q", K, O, BETTER, "NOT met (prediction wrong)", 1.086)
R("13b", "K2", "E", "no-harm check from 9×7", "C3q", "C1q", K, O, NONINF, "no harm (no rescue)", 0.996)
# ---- notebook 14 / 14b: inverse Burgers ----
for m, tag in (("l2re", "u"), ("param_err", "ν")):
    R("14", f"J1-{tag}", "E", f"DREIS vs uniform, Adam phase ({tag})", "I1", "I0", B, O, BETTER, "holds", metric=m)
    R("14", f"J2-{tag}", "E", f"ours rescues 6×6, Adam phase ({tag})", "I3q", "I1q", B, O, BETTER, "holds", metric=m)
    R("14", f"J3-{tag}", "E", f"ours vs DREIS paper grid ({tag})", "I3q", "I1", B, O, NONINF, "parity", metric=m)
    R("14b", f"J1L-{tag}", "E", f"DREIS vs uniform after L-BFGS ({tag})", "I1L", "I0L", B, O, BETTER, "NOT met", metric=m)
    R("14b", f"J2L-{tag}", "E", f"rescue after L-BFGS ({tag})", "I3qL", "I1qL", B, O, BETTER, "holds" if tag == "ν" else "NOT met", metric=m)
    R("14b", f"J3L-{tag}", "E", f"ours vs DREIS after L-BFGS ({tag})", "I3qL", "I1L", B, O, NONINF, "parity", metric=m)
N("14b", "P2", "E", "ν identified to ≤ 5% after L-BFGS", "0.53% (DREIS), 0.48% (ours)", "≤ 5%", "holds", "I1L, I3qL", "burgers, 2000–2004")
# ---- notebook 15: one-at-a-time sensitivity (variant vs default C3q, seeds 2010-2014) ----
SENS = dict(insensitive="within [1/1.10, 1.10]", MATTERS="< 1/1.10, ≥ 4/5 losses", BETTER="> 1.10, ≥ 4/5 (needs fresh seeds)")
for e, rec, v in (("H_kap0.5", 1.060, "insensitive"), ("H_kap2", 1.132, "BETTER"), ("H_bE0.8", 0.884, "unclear"),
                  ("H_bE0.95", 1.220, "BETTER"), ("H_bp0.8", 1.126, "BETTER"), ("H_bp0.95", 0.925, "insensitive"),
                  ("H_eta0.02", 1.016, "insensitive"), ("H_eta0.1", 0.996, "insensitive"), ("H_B1024", 0.815, "MATTERS"),
                  ("H_B4096", 1.523, "BETTER"), ("H_w0.3", 0.520, "MATTERS"), ("H_w3", 1.629, "unclear")):
    R("15", "-", "E", "setting " + e[2:], e, "C3q", B, T, SENS.get(v, "outside 10%, inconsistent"), v + (" (not confirmed: nb 18 not run)" if v == "BETTER" else ""), rec)
# ---- notebook 16: hardware ----
N("16", "HW1", "E", "repeat on the same GPU type is bit-identical", "10/10 identical", "all identical", "holds", "C1q, C3q", "burgers, 2000–2004")
R("16", "HW3", "E", "rescue on the repeat runs", "HWT4_C3q", "HWT4_C1q", B, O, BETTER, "holds", 1.780)
R("16", "-", "P", "rescue on a laptop CPU (3 seeds)", "HWCPU_C3q", "HWCPU_C1q", B, range(2000, 2003), "-", "1.71, 3/3")
# ---- notebooks 17 / 17b / 17c: split rule and sampling signal ----
R("17", "H1", "E", "heterogeneity gate on KdV (cells 0.44×)", "G3q", "C3q", K, O, NONINF + ", cells ≤ 0.6×", "holds", 1.009)
R("17", "H2", "E", "gate does no harm (Burgers)", "G3q", "C3q", B, O, NONINF, "holds", 0.989)
R("17", "H2", "E", "gate does no harm (Schrödinger)", "G3q", "C3q", S, O, NONINF, "holds", 1.004)
R("17", "P1", "E", "learning-progress energy, no harm (Burgers)", "L3q", "C3q", B, O, NONINF, "WORSE (prediction wrong)", 0.794)
R("17", "P1", "E", "learning-progress energy (Schrödinger)", "L3q", "C3q", S, O, NONINF, "WORSE", 0.884)
N("17b", "C1", "E", "cooldown cuts split/merge churn", "merges 0.44×", "≤ 0.25×", "NOT met", "G4q / G3q", "kdv")
R("17b", "C2", "C", "gate on KdV, fresh seeds (cells 0.35×)", "G4q", "C3q", K, F, NONINF + ", fewer cells", "CONFIRMED", 1.003)
R("17b", "C3", "C", "gate does no harm on Burgers, fresh seeds", "G4q", "C3q", B, F, NONINF, "holds", 1.001)
R("17c", "P2", "E", "gradient-norm energy, no harm (Burgers)", "N3q", "C3q", B, O, NONINF, "WORSE (prediction wrong)", 0.763)
R("17c", "P2", "E", "gradient-norm energy (Schrödinger)", "N3q", "C3q", S, O, NONINF, "no harm", 1.004)
ROWS.append(("18", "A1–A4", "-", "confirm the four BETTER settings of nb 15 on seeds 2015–2019", "", "", "", "", "> 1.05, ≥ 4/5", "registered, not run; defaults unchanged"))
# ---- notebook 19: sharp shock and 2-D Poisson peak (seeds 2000-2004) ----
R("19", "B1", "E", "resolution matters (sharp Burgers)", "E1", "C1q", SH, O, BETTER, "holds", 1.789)
R("19", "B2", "E", "rescue (sharp Burgers)", "C3q", "C1q", SH, O, BETTER, "holds", 1.865)
N("19", "B3", "E", "rescue bigger than on Burgers (1.63)", "1.865 > 1.63", "point estimate", "holds (CI includes 1.63)", "", "")
R("19", "B4", "E", "D better than 2×2 (sharp Burgers)", "D3q", "C3q", SH, O, "> 1.05, ≥ 4/5", "NOT met (prediction wrong)", 1.029)
R("19", "B5", "E", "ours vs paper grid, reported (sharp)", "C3q", "E1", SH, O, "report only", "1.04, 404 vs 625 cells")
R("19", "B1", "E", "resolution matters (Poisson peak)", "E1", "C1q", P2, O, BETTER, "NOT met (prediction wrong)", 0.851)
R("19", "B2", "E", "no harm (Poisson peak)", "C3q", "C1q", P2, O, NONINF, "holds", 1.005)
R("19", "B4", "E", "D non-inferior (Poisson peak)", "D3q", "C3q", P2, O, NONINF, "holds", 1.011)
# ---- notebook 20: Schrodinger rescue to 10 seeds ----
R("20", "S1", "E", "Schrödinger rescue, pooled 10 seeds", "C3q", "C1q", S, ALL10, "> 1.10, ≥ 8/10", "holds", 1.170)
R("20", "S2", "C", "Schrödinger rescue, fresh seeds", "C3q", "C1q", S, F, BETTER, "holds", 1.176)
# ---- notebook 21: eight starting grids (seeds 2000-2004) ----
N("21", "GF1", "E", "fixed DREIS is grid-sensitive over 8 grids", "spread 1.55", "≥ 1.30", "holds", "fixed", "burgers, 2000–2004")
N("21", "GF2", "E", "ours less grid-sensitive than DREIS", "spread ratio 0.97 (1.55 / 1.60)", "≥ 1.15", "NOT met", "fixed / ours", "burgers, 2000–2004")
N("21", "GF3", "E", "ours better on a random grid", "1.166 [1.15, 1.18]", BETTER, "holds", "ours vs fixed", "burgers, 2000–2004", "5/5")
N("21", "GF4", "E", "ours better on each seed's worst grid", "1.089 [0.94, 1.26]", "> 1.20, ≥ 4/5", "NOT met", "ours vs fixed", "burgers, 2000–2004", "4/5")
N("21", "GF5", "E", "a DREIS search needs ≥ 2 grids to match one run", "k = 3", "k ≥ 2", "holds", "", "burgers, 2000–2004")
N("21", "pred.", "E", "shifting 6×6 by half a cell changes its error < 10%", "+34% (5/5)", "prediction", "wrong", "G6s_1 / C1q", "burgers, 2000–2004")
# ---- notebooks 22 / 22b: samplers without a grid ----
for s_, rec, out in ((B, 30.500, "holds"), (SH, 32.119, "holds"), (S, 1.016, "NOT met")):
    R("22", "BL1", "E", "ours vs Hammersley points", "C3q", "BQ", s_, O, BETTER, out, rec)
for s_, rec in ((B, 0.496), (SH, 0.854), (S, 0.663)):
    R("22b", "RB0", "E", "RAD (streamed) beats uniform: is the baseline working?", "BRs", "E0", s_, O, BETTER, "NOT met: RB1/RB2 not claimed", rec)
# ---- notebook 23: benefit-ranked splits and the staleness bonus ----
for s_, rec in ((B, 1.061), (SH, 0.983), (S, 1.027)):
    R("23", "BB1", "E", "benefit-ranked splits beat hottest-first", "C3b", "C3q", s_, O, BETTER, "NOT met (no harm, BB2)", rec)
for e, s_, rec in (("E4", B, 1.031), ("F1", B, 0.985), ("F3", B, 1.017), ("E4", S, 0.955), ("F3", S, 0.973)):
    R("23", "ST1", "E", f"probe-staleness bonus ({e})", e + "s", e, s_, O, BETTER, "NOT met (no harm, ST2)", rec)
# ---- notebook 24: h-adaptive collocation ----
for s_, a in ((B, "BH"), (B, "BHs"), (SH, "BH"), (SH, "BHs"), (S, "BH"), (S, "BHs")):
    R("24", "BH0", "E", f"h-adaptive ({a}) beats uniform: is the baseline working?", a, "E0", s_, O, BETTER, "NOT met: BH1/BH2 not evaluated")
# ---- notebook 25: reproduction on 5 seeds ----
for s_, rec in (("kdv", 1.135), ("allen_cahn", 1.004), ("vcms_fl", 0.951)):
    R("25", "RA1", "E", "DREIS vs uniform", "E1", "E0", s_, O, BETTER, "NOT met", rec)
# ---- notebook 26: sharp Burgers on 10 fresh seeds ----
FR = range(2015, 2025)
R("26", "RC1", "C", "resolution matters (sharp), fresh seeds", "E1", "C1q", SH, FR, "> 1.10, ≥ 8/10", "holds", 1.857)
R("26", "RC2", "C", "rescue (sharp), fresh seeds", "C3q", "C1q", SH, FR, "> 1.10, ≥ 8/10", "holds (CI includes 1)", 1.180)
R("26", "RC3", "C", "ours matches the paper grid (sharp), fresh seeds", "C3q", "E1", SH, FR, NONINF, "NOT met", 0.635)
R("26", "-", "E", "sharp rescue, all 15 seeds (paper)", "C3q", "C1q", SH, list(O) + list(FR), "-", "12/15 wins")
# ---- notebook 27: (x, y, t) ----
N("27", "pilot", "E", "a candidate where 12³ beats 3³ by ≥ 1.3× (seed 1999)", "0.98–1.00", "≥ 1.3, V1 < 0.1", "none passed (NOT met)", "T1 vs T1c", "3 candidates")
R("27", "H1", "E", "grid matters at 3³ (R = 1000)", "T1", "T1c", "burgers2d_R1000", O, BETTER, "NOT met", 1.026)
R("27", "H2", "E", "octree from 3³, no harm", "T3o", "T1c", "burgers2d_R1000", O, NONINF, "holds")
R("27", "H3", "E", "direction-adaptive from 3³, no harm", "T3k", "T1c", "burgers2d_R1000", O, NONINF, "holds")
N("27", "H4", "E", "direction-adaptive uses fewer cells than octree", "0.53× (639 vs 1,207)", "≤ 0.75×", "holds", "T3k / T3o", "2000–2004")
R("27", "H5", "E", "octree vs 12³ fixed, within margin", "T3o", "T1", "burgers2d_R1000", O, NONINF, "holds")
R("27", "H5", "E", "direction-adaptive vs 12³ fixed", "T3k", "T1", "burgers2d_R1000", O, NONINF, "holds")
# ---- notebooks 28 / 29: registered on Zenodo (10.5281/zenodo.24948177); filled in when the runs return ----
PIL = (1998, 1999)
for s_, rec in (("shock3d_x", 1.246), ("shock3d_diag", 0.897), ("shock3d_diag_sharp", 1.242)):
    R("28", "pilot", "E", "3-D shock: fine 16³ grid beats coarse 4³ (selection)", "V1", "V1c", s_, PIL,
      "≥ 1.3 on both seeds, V1 < 0.1", "NOT met (did not pass)", rec)
N("28", "H1–H5", "-", "fresh-seed rescue tests on the selected problem (seeds 2000–2009)", "", "-",
  "not run: no candidate passed the pilot")
R("29", "Q1a", "C", "area weighting: ours vs ours with per-leaf weights, new seeds", "C3q", "A_lit", B, ALL10, "> 1.10, ≥ 8/10", "holds", 2.773)
R("29", "Q1b", "C", "no refinement beats per-leaf weights, new seeds", "C1q", "A_lit", B, ALL10, "> 1.10, ≥ 8/10", "holds", 1.636)
R("29", "Q2", "C", "ours from 6×5 matches the paper grid (Schrödinger), new seeds", "C3q", "E1", S, F, NONINF, "holds (non-inferior)", 1.181)
N("29", "Q3a", "E", "ours better on a random grid (GF3), seeds 2005–2009; 3 of 8 grids already seen on these seeds", "1.164 [1.10, 1.23]", BETTER, "holds", "ours vs fixed", "burgers, 2005–2009", "5/5")
N("29", "Q3b", "E", "ours not worse on any of 8 grids, 10 seeds pooled (lowest: 25×25)", "0.942 [0.86, 1.03]", "≥ 1/1.10 on every grid", "holds", "ours vs fixed", "burgers, 2000–2009", "4/10")

# ---- post hoc analyses quoted in the paper (no rule committed before the data were seen) ----
PH = [
    ("search cost", "one run of ours vs a DREIS search over k grids (held-out residual picks the run); matches k ≈ 3.4 (Burgers), 3.3 (Schrödinger)", "Fig. budget"),
    ("regret", "fixed DREIS 28% worse than its best grid on average (worst 1.71×), ours 7% (worst 1.105×), ten seeds", "Sec. robustness"),
    ("family ANOVA", "grid effect vs grid-by-seed noise, seeds 2000–2004: F = 1.9 (DREIS), 1.6 (ours), p > 0.05", "supplement only"),
    ("rescue fit", "log gain of ours vs log cost of the coarse grid, six PDEs: slope 0.92, r = 0.93 (0.94, 0.95 before Schrödinger had 10 seeds)", "Fig. rescue"),
    ("Holm", "eight headline comparisons, paired t-test on log-ratios, Holm-adjusted p ≤ 0.009", "Decision rules"),
    ("ESS", "92% of samples on 24% of the domain without area weighting; effective sample size 14% of the batch", "Sec. method"),
    ("benefit capture", "frozen networks: hottest 10% of cells capture 62–79% of the best split benefit to step 10k, 16% at the end", "Sec. refine"),
    ("Schrödinger grid cost", "with 10 seeds the 6×5 grid costs fixed DREIS 1.07× (CI 0.93–1.23; 1.00 on seeds 2005–2009, 1.14 on 2000–2004)", "Tab. coarse"),
    ("Poisson E0", "uniform sampling missed the peak on 2/5 seeds, every regional sampler on none", "Sec. sharp"),
    ("cells", "D from 6×6 adds 177 vs 344 cells; merging removes 42% / 29% of cells at equal error", "Tab. dir"),
    ("points per cell", "nb 27 smallest cells hold a median of about 19 pool points; pool for 64 points per smallest cell grows as (s·2^D)^d", "Limitations"),
    ("adjacency cost", "lattice-lookup adjacency 0.07 s vs 13–19 s all-pairs at 7,500–8,800 cells in 4-D (identical output)", "Limitations"),
    ("component costs", "one CPU run per method (Burgers, seed 2000): probing 18–19% of the clock, all grid events ≤ 0.6 s (≤ 0.02%), memory 467–483 MB", "Cost and implementation"),
]

LAB = {"C": "confirmatory", "E": "exploratory", "P": "post hoc", "-": "not run"}


def tex(s):
    return (str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
            .replace("≥", r"$\ge$").replace("≤", r"$\le$").replace("×", r"$\times$").replace("–", "--")
            .replace("→", r"$\to$").replace("³", r"$^3$").replace("ν", r"$\nu$").replace("θ", r"$\theta$")
            .replace("α", r"$\alpha$").replace("·", r"$\cdot$").replace("ö", r"\"o").replace("^D", r"$^D$")
            .replace("^d", r"$^d$").replace("≈", r"$\approx$").replace("—", "---"))


with open("paper_final/supplement_ledger.tex", "w") as f:
    f.write("% generated by paper_final/scripts/rule_ledger.py -- do not edit by hand\n")
    last = None
    for nb, rid, lab, what, comp, seeds, eff, wins, bar, out in ROWS:
        if last is not None and nb != last:
            f.write("\\midrule\n")
        last = nb
        f.write(" & ".join(tex(x) for x in (nb, rid, lab, what + (f" ({comp}; {seeds})" if comp else ""), eff, wins, bar, out)) + " \\\\\n")
    f.write("\\midrule\n\\multicolumn{8}{l}{\\textbf{Post hoc analyses quoted in the paper (label P; no rule fixed before the data)}}\\\\\n")
    for k, d, where in PH:
        f.write(f"-- & -- & P & \\multicolumn{{5}}{{p{{0.78\\linewidth}}}}{{\\textbf{{{tex(k)}}}: {tex(d)} ({tex(where)})}} \\\\\n")

with open("docs/RULE_LEDGER.md", "w") as f:
    f.write("# Rule ledger (generated by `paper_final/scripts/rule_ledger.py`; do not edit by hand)\n\n"
            "Ratio > 1 = first-named better; [95% t-interval on log-ratios]; outcome = the notebook report's verdict.\n"
            "Labels: C confirmatory (rule before the run, unseen seeds, replicates an earlier effect); E exploratory (rule before "
            "the run, first test or seen seeds); P post hoc (no rule before the data); - registered, not run.\n\n"
            "| nb | rule | label | what (comparison; setting, seeds) | effect [95% CI] | wins | bar | outcome |\n|---|---|---|---|---|---|---|---|\n")
    for nb, rid, lab, what, comp, seeds, eff, wins, bar, out in ROWS:
        f.write(f"| {nb} | {rid} | {lab} | {what}" + (f" ({comp}; {seeds})" if comp else "") + f" | {eff} | {wins} | {bar} | {out} |\n")
    f.write("\n## Post hoc analyses quoted in the paper\n\n")
    for k, d, where in PH:
        f.write(f"* **{k}** ({where}): {d}\n")

cnt = collections.Counter(r[2] for r in ROWS)
FAILED = ("NOT", "not met", "not better", "WORSE", "wrong")
done = [r for r in ROWS if r[2] in "CE" and r[9] != "pending"]
with open("paper_final/supplement_counts.tex", "w") as f:
    f.write("% generated by paper_final/scripts/rule_ledger.py\n")
    for k, v in (("Rows", len(done)), ("Conf", sum(r[2] == "C" for r in done)), ("Expl", sum(r[2] == "E" for r in done)),
                 ("ConfMet", sum(r[2] == "C" and not any(w in r[9] for w in FAILED) for r in done)),
                 ("ExplMet", sum(r[2] == "E" and not any(w in r[9] for w in FAILED) for r in done)),
                 ("Post", sum(r[2] == "P" for r in ROWS) + len(PH))):
        f.write(f"\\newcommand{{\\ledger{k}}}{{{v}}}\n")
miss = sum(1 for r in ROWS if any(w in r[9] for w in ("NOT", "not met", "not better", "WORSE", "wrong")))
print(f"{len(ROWS)} ledger rows: " + ", ".join(f"{LAB[k]} {v}" for k, v in sorted(cnt.items())) + f"; {miss} rows not met / worse; {len(PH)} post hoc analyses")
