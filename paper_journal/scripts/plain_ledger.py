"""Rewrites the generated rule ledger in plain words for Online Resource 1 (run from the project root).

Input:  paper_final/supplement_ledger.tex (generated from the per-run results by paper_final/scripts/rule_ledger.py; it
        uses the experiment codes of dreis_lab/experiments.py and the notebook numbers).
Output: paper_journal/supplement_ledger.tex  - same rows, numbers, labels and outcomes; codes replaced by descriptions,
                                           notebooks by experiment numbers;
        paper_journal/supplement_counts.tex  - row counts;
        docs/EXPERIMENT_INDEX.md         - experiment number -> notebook.
The rows in EXTRA (runs of 18 November 2026 that the generated ledger leaves out) are typed from their logs.
No number is computed here, and the script fails if a code is left in the text.
"""
import re

SRC, OUT = "paper_final/supplement_ledger.tex", "paper_journal/supplement_ledger.tex"

# notebook -> title, in the order of the ledger; the position gives the experiment number
EXPS = [("05", "First comparison on five seeds"), ("06", r"$2\times$ coarser start"),
        ("07", r"Coarse starts on all equations, and $4\times$ coarser on Burgers"),
        ("08", "Repeat on fresh seeds; does probing every cell explain the gain?"),
        ("09", "Probing every cell and reusing probe points"), ("10", "Grid sensitivity, Burgers"),
        ("10b", r"Grid sensitivity, Schr\"odinger"), ("11", r"Ablation from the $6\times6$ start"),
        ("12", "Direction-adaptive splitting"), ("13", "Direction-adaptive splitting on fresh seeds; merging"),
        ("13b", r"KdV from a $4\times$ coarser start"), ("14", "Inverse problem, Adam phase"),
        ("14b", "Inverse problem, after L-BFGS"), ("15", "Sensitivity to the settings"), ("16", "Hardware check"),
        ("17", "Splitting only uneven cells; recent-progress energy"), ("17b", "Waiting time after a merge"),
        ("17c", "Gradient-norm energy"), ("18", "Repeat of the better settings"),
        ("19", "Sharper shock and 2-D Poisson peak"), ("20", r"Schr\"odinger with ten seeds"),
        ("21", "Eight shifted and stretched grids"), ("22", "Fixed low-discrepancy points"),
        ("22b", "RAD in our training protocol"), ("23", "Splitting by estimated benefit; probing old cells first"),
        ("24", r"$h$-adaptive collocation in our training protocol"), ("25", "Reproduction of DREIS on five seeds"),
        ("26", "Sharper shock on ten fresh seeds"), ("27", r"First 3-D experiment"),
        ("28", "Second 3-D pilot (publicly registered)"), ("29", "Repeat on new seeds (publicly registered)")]
NUM = {nb: i + 1 for i, (nb, _) in enumerate(EXPS)}

PDE = {"burgers_sharp": "sharp Burgers", "burgers2d_R1000": r"2-D Burgers front, $R=1000$", "burgers": "Burgers",
       "vcms_sd": "VCMS-SD", "vcms_fl": "VCMS-FL", "allen_cahn": "Allen--Cahn", "schrodinger": r"Schr\"odinger",
       "kdv": "KdV", "poisson_peak": "2-D Poisson peak", "shock3d_x": r"axis-aligned shock, $\nu=0.01/\pi$",
       "shock3d_diag_sharp": r"oblique shock, $\nu=0.005/\pi$", "shock3d_diag": r"oblique shock, $\nu=0.01/\pi$"}

T = r"\ours{}"
# (notebook, rule, start of the old description) -> new description; None keeps the old one after the generic edits
WHAT = [
    ("05", "ours from the paper grid vs DREIS", T + " from the paper grid vs.\\ DREIS"),
    ("05", "2$\\times$ finer fixed", "DREIS on a $2\\times$ finer grid vs.\\ on the paper grid"),
    ("05", "literal V1", "original DREIS formulas on the tree, from the paper grid, vs.\\ DREIS"),
    ("06", "coarse grid hurts", "DREIS: paper grid vs.\\ $2\\times$ coarser grid"),
    ("06", "ours rescues", T + " from the $2\\times$ coarser grid vs.\\ DREIS on that grid"),
    ("06", "E5's gain", "DREIS with $\\alpha=3.9$ (same share of samples near the shock) vs.\\ the original formulas on the tree"),
    ("07", "2$\\times$ coarser grid hurts", "DREIS: paper grid vs.\\ $2\\times$ coarser grid"),
    ("07", "4$\\times$ coarser grid hurts", "DREIS: paper grid vs.\\ $4\\times$ coarser grid"),
    ("07", "ours rescues", T + " from the $4\\times$ coarser grid vs.\\ DREIS on that grid"),
    ("07", "same, fresh block of", "same comparison on the seeds of the ablation (no rule named it)"),
    ("07", "same, fresh block", "same comparison on five later seeds (no rule named it)"),
    ("07", "Burgers 4$\\times$ rescue", "same comparison, all 15 seeds (main article)"),
    ("07", "2$\\times$ coarser Burgers", "DREIS: paper grid vs.\\ $2\\times$ coarser grid, ten seeds pooled"),
    ("08", "ours from 6$\\times$6 beats", T + " from $6\\times6$ vs.\\ DREIS on the paper grid (1.19 on seeds 2000--2004)"),
    ("08", "full probe coverage", "DREIS probing every cell vs.\\ DREIS"),
    ("08", "ours from 6$\\times$5", T + " from $6\\times5$ vs.\\ DREIS on the paper grid"),
    ("09", "full probe coverage", "DREIS probing every cell vs.\\ DREIS, fresh seeds"),
    ("09", "reuse of", "DREIS with the hardest probe points added to the batch vs.\\ DREIS"),
    ("09", "probe coverage + reuse", "both changes together vs.\\ DREIS"),
    ("09", "ours with full coverage + reuse", T + " from $6\\times6$ with both changes vs.\\ DREIS on the paper grid"),
    ("09", "ours with full coverage", T + " from $6\\times6$ probing every cell vs.\\ DREIS on the paper grid"),
    ("10", "fixed DREIS is", "DREIS: error on the worst of five grids relative to the best"),
    ("10", "ours within", T + " from four starts ($4\\times$, $2\\times$ coarser, paper grid, $2\\times$ finer) vs.\\ DREIS on the paper grid"),
    ("10", "merging helps", T + " from a $2\\times$ finer grid: with vs.\\ without merging"),
    ("10", "an over-fine", "DREIS: paper grid vs.\\ $4\\times$ finer grid"),
    ("10b", "fixed DREIS is", "DREIS: error on the worst of four grids relative to the best"),
    ("10b", "ours within", T + " from four starts ($4\\times$, $2\\times$ coarser, paper grid, $2\\times$ finer) vs.\\ DREIS on the paper grid"),
    ("10b", "merging helps", T + " from a $2\\times$ finer grid: with vs.\\ without merging"),
    ("11", "paper formulas", "original DREIS formulas on the tree vs.\\ " + T),
    ("11", "split only along t", "split only along $t$ vs.\\ " + T),
    ("11", "split only along x", "split only along $x$ vs.\\ " + T),
    ("11", "grid events", "grid events every 2000 steps instead of 500 vs.\\ " + T),
    ("11", "plain neighbour", "plain neighbour means instead of contact weights vs.\\ " + T),
    ("11", "max depth", "maximum depth 2 instead of 3 vs.\\ " + T),
    ("11", "split threshold", "split threshold 3 instead of 2 vs.\\ " + T),
    ("11", "eight further", "eight further variants (child probability by point count, no persistence, no warm-up, no cell limit, "
                            "split threshold 1.5, grid events every 100 steps, $3\\times3$ split, reversed neighbour smoothing) vs.\\ " + T),
    ("11", "fixed 6", "DREIS on the fixed $6\\times6$ grid vs.\\ " + T),
    ("12", "D keeps accuracy from 6$\\times$6", "direction-adaptive vs.\\ $2\\times2$ splits, from $6\\times6$"),
    ("12", "D keeps accuracy from 6$\\times$5", "direction-adaptive vs.\\ $2\\times2$ splits, from $6\\times5$"),
    ("12", "D at equal", "direction-adaptive vs.\\ $2\\times2$ splits, from the paper grid (equal cell limit)"),
    ("13", "D vs 2$\\times$2 from", "direction-adaptive vs.\\ $2\\times2$ splits, from $6\\times6$, fresh seeds"),
    ("13", "D vs 2$\\times$2 at", "direction-adaptive vs.\\ $2\\times2$ splits at equal cell count, fresh seeds"),
    ("13", "D from 6", "direction-adaptive from $6\\times6$ vs.\\ DREIS on the paper grid"),
    ("13", "D + merging keeps", "with merging, from a $2\\times$ finer grid: direction-adaptive vs.\\ $2\\times2$ splits"),
    ("13", "D + merging saves", "same comparison, number of cells"),
    ("13b", "KdV is", "DREIS: paper grid vs.\\ $9\\times7$ grid"),
    ("13b", "no-harm", T + " from $9\\times7$ vs.\\ DREIS on that grid"),
    ("14", "DREIS vs uniform, Adam phase (u)", "DREIS vs.\\ uniform, error of $u$"),
    ("14", "ours rescues 6$\\times$6, Adam phase (u)", T + " from $6\\times6$ vs.\\ DREIS on that grid, error of $u$"),
    ("14", "ours vs DREIS paper grid (u)", T + " from $6\\times6$ vs.\\ DREIS on the paper grid, error of $u$"),
    ("14b", "DREIS vs uniform after L-BFGS (u)", "DREIS vs.\\ uniform, error of $u$"),
    ("14b", "rescue after L-BFGS (u)", T + " from $6\\times6$ vs.\\ DREIS on that grid, error of $u$"),
    ("14b", "ours vs DREIS after L-BFGS (u)", T + " from $6\\times6$ vs.\\ DREIS on the paper grid, error of $u$"),
    ("14", "DREIS vs uniform, Adam", "DREIS vs.\\ uniform, error of $\\nu$"),
    ("14", "ours rescues", T + " from $6\\times6$ vs.\\ DREIS on that grid, error of $\\nu$"),
    ("14", "ours vs DREIS", T + " from $6\\times6$ vs.\\ DREIS on the paper grid, error of $\\nu$"),
    ("14b", "DREIS vs uniform", "DREIS vs.\\ uniform, error of $\\nu$"),
    ("14b", "rescue after", T + " from $6\\times6$ vs.\\ DREIS on that grid, error of $\\nu$"),
    ("14b", "ours vs DREIS", T + " from $6\\times6$ vs.\\ DREIS on the paper grid, error of $\\nu$"),
    ("14b", "$\\nu$ identified", "$\\nu$ identified to $\\le5\\%$ by DREIS and by " + T),
    ("15", "setting kap0.5", "$\\kappa=0.5$ instead of 1"), ("15", "setting kap2", "$\\kappa=2$ instead of 1"),
    ("15", "setting bE0.8", "$\\beta_E=0.8$ instead of 0.9"), ("15", "setting bE0.95", "$\\beta_E=0.95$ instead of 0.9"),
    ("15", "setting bp0.8", "$\\beta_p=0.8$ instead of 0.9"), ("15", "setting bp0.95", "$\\beta_p=0.95$ instead of 0.9"),
    ("15", "setting eta0.02", "$\\eta=0.02$ instead of 0.05"), ("15", "setting eta0.1", "$\\eta=0.1$ instead of 0.05"),
    ("15", "setting B1024", "batch of 1024 instead of 2048"), ("15", "setting B4096", "batch of 4096 instead of 2048"),
    ("15", "setting w0.3", "initial/boundary weights 0.3 instead of 1"), ("15", "setting w3", "initial/boundary weights 3 instead of 1"),
    ("16", "repeat on", "repeated runs on the same GPU type are bit-identical"),
    ("16", "rescue on the repeat", T + " from $6\\times6$ vs.\\ DREIS on that grid, repeated runs"),
    ("16", "rescue on a laptop", "same comparison on a laptop CPU (three seeds)"),
    ("17", "heterogeneity", "splitting only uneven cells vs.\\ " + T + " (cells $0.44\\times$)"),
    ("17", "gate does", "splitting only uneven cells vs.\\ " + T),
    ("17", "learning", "recent-progress energy vs.\\ " + T),
    ("17b", "cooldown", "waiting time after a merge: number of merges with vs.\\ without it"),
    ("17b", "gate on KdV", "splitting only uneven cells, with waiting time, vs.\\ " + T + ", fresh seeds (cells $0.35\\times$)"),
    ("17b", "gate does", "splitting only uneven cells, with waiting time, vs.\\ " + T + ", fresh seeds"),
    ("17c", "gradient-norm", "gradient-norm energy vs.\\ " + T),
    ("18", "confirm", "repeat of the four settings labelled better in Experiment 14 on seeds 2015--2019"),
    ("19", "resolution", "DREIS: $25\\times25$ vs.\\ $6\\times6$ grid"),
    ("19", "rescue (", T + " from $6\\times6$ vs.\\ DREIS on that grid"),
    ("19", "rescue bigger", "the gain is larger than on Burgers (1.63)"),
    ("19", "D better", "direction-adaptive vs.\\ $2\\times2$ splits, from $6\\times6$"),
    ("19", "ours vs paper", T + " from $6\\times6$ vs.\\ DREIS on $25\\times25$"),
    ("19", "no harm", T + " from $6\\times6$ vs.\\ DREIS on that grid"),
    ("19", "D non-inferior", "direction-adaptive vs.\\ $2\\times2$ splits, from $6\\times6$"),
    ("20", "Schr\\\"odinger rescue, pooled", T + " from $6\\times5$ vs.\\ DREIS on that grid, ten seeds pooled"),
    ("20", "Schr\\\"odinger rescue, fresh", T + " from $6\\times5$ vs.\\ DREIS on that grid, fresh seeds"),
    ("21", "fixed DREIS is", "DREIS: error on the worst of the eight grids relative to the best"),
    ("21", "ours less", "worst/best ratio of DREIS relative to that of " + T),
    ("21", "ours better on a random", T + " vs.\\ DREIS on a grid chosen at random"),
    ("21", "ours better on each", T + " vs.\\ DREIS on the worst grid of each seed"),
    ("21", "a DREIS search", "number $k$ of grids a DREIS search needs to match one run of " + T),
    ("21", "shifting", "shifting the $6\\times6$ grid by half a cell changes the error of " + T + " by less than 10\\%"),
    ("22", "ours vs", T + " from the $4\\times$ coarser grid vs.\\ fixed Hammersley points"),
    ("22b", "RAD", "check of the baseline: RAD with a fresh batch every step vs.\\ uniform"),
    ("23", "benefit-ranked", "splitting by estimated benefit vs.\\ highest energy first"),
    ("23", "probe-staleness bonus (E4)", "probing old cells first vs.\\ not, DREIS on a $2\\times$ finer grid"),
    ("23", "probe-staleness bonus (F1)", "probing old cells first vs.\\ not, DREIS on a $4\\times$ finer grid"),
    ("23", "probe-staleness bonus (F3)", "probing old cells first vs.\\ not, " + T + " from a $2\\times$ finer grid"),
    ("24", "h-adaptive (BHs)", "check of the baseline: $h$-adaptive collocation with a fresh batch every step vs.\\ uniform"),
    ("24", "h-adaptive (BH)", "check of the baseline: $h$-adaptive collocation as published vs.\\ uniform"),
    ("25", "DREIS vs", "DREIS vs.\\ uniform"),
    ("26", "resolution", "DREIS: $25\\times25$ vs.\\ $6\\times6$ grid, fresh seeds"),
    ("26", "rescue", T + " from $6\\times6$ vs.\\ DREIS on that grid, fresh seeds"),
    ("26", "ours matches", T + " from $6\\times6$ vs.\\ DREIS on $25\\times25$, fresh seeds"),
    ("26", "sharp rescue", T + " from $6\\times6$ vs.\\ DREIS on that grid, all 15 seeds (main article)"),
    ("27", "a candidate", "pilot: a problem on which a fixed $12^3$ grid beats a fixed $3^3$ grid (three candidates, seed 1999)"),
    ("27", "grid matters", "DREIS: $12^3$ vs.\\ $3^3$ grid"),
    ("27", "octree from", "octree from $3^3$ vs.\\ DREIS on $3^3$"),
    ("27", "direction-adaptive from", "direction-adaptive from $3^3$ vs.\\ DREIS on $3^3$"),
    ("27", "direction-adaptive uses", "number of cells, direction-adaptive relative to octree"),
    ("27", "octree vs", "octree from $3^3$ vs.\\ DREIS on $12^3$"),
    ("27", "direction-adaptive vs", "direction-adaptive from $3^3$ vs.\\ DREIS on $12^3$"),
    ("28", "3-D shock", "pilot: DREIS on a $16^3$ vs.\\ a $4^3$ grid"),
    ("28", "fresh-seed", "tests on the selected problem"),
    ("29", "area weighting", T + " vs.\\ the original DREIS formulas on the tree, from $6\\times6$, new seeds"),
    ("29", "no refinement", "DREIS on the fixed $6\\times6$ grid vs.\\ the original formulas on the tree, new seeds"),
    ("29", "ours from", T + " from $6\\times5$ vs.\\ DREIS on the paper grid, new seeds"),
    ("29", "ours better", T + " vs.\\ DREIS on a grid chosen at random (three of the eight grids already seen on these seeds)"),
    ("29", "ours not worse", T + " vs.\\ DREIS on each of the eight grids, ten seeds pooled (lowest: $25\\times25$)"),
]
# exact replacements in the rule and outcome columns
CELL = [("vs E1 $\\ge$ 0.90", "vs.\\ paper grid $\\ge$ 0.90"), ("(vs E1 0.94, 454 cells)", "(0.94 vs.\\ paper grid, 454 cells)"),
        ("R1 and R2 as above", "as above"), ("holds (R1 1.68, 14/15)", "holds (the coarse grid costs DREIS 1.68, 14/15)"),
        ("share of C3q gain", "share of the gain of " + T), ("holds; R2 cells $\\le$ 0.60$\\times$ NOT met (0.98$\\times$)",
        "holds; second rule, cells $\\le0.60\\times$, NOT met ($0.98\\times$)"),
        ("holds; R2 NOT met (1.00$\\times$)", "holds; second rule, cells, NOT met ($1.00\\times$)"),
        ("BETTER (not confirmed: nb 18 not run)", "BETTER (not confirmed in Experiment 19)"),
        ("NOT met: RB1/RB2 not claimed", "NOT met: not a valid baseline, no comparison made"),
        ("NOT met: BH1/BH2 not evaluated", "NOT met: not a valid baseline, no comparison made"),
        ("(no harm, BB2)", "(no harm)"), ("(no harm, ST2)", "(no harm)"), (", V1 < 0.1", ", fine-grid error < 0.1"),
        ("no harm (no rescue)", "no harm (nothing to recover)"), ("(claim retracted)", "(claim withdrawn)")]
POST = [("search cost", "cost of the search", "one run of " + T + " matches a DREIS search over $k\\approx3.4$ grids (Burgers) and 3.3 (Schr\\\"odinger); "
         "the held-out residual picks the run"),
        ("regret", "distance to the best grid", "DREIS is on average 28\\% worse than on its best grid (worst $1.71\\times$), " + T + " 7\\% (worst $1.105\\times$), ten seeds"),
        ("family ANOVA", "analysis of variance over the eight grids", "grid effect against grid-by-seed noise, seeds 2000--2004: $F=1.9$ (DREIS), 1.6 (" + T + "), $p>0.05$ (only given here)"),
        ("rescue fit", "gain against grid sensitivity", "log gain of " + T + " against log cost of the coarse grid, six PDEs: slope 0.92, $r=0.93$ (0.94, 0.95 before Schr\\\"odinger had ten seeds)"),
        ("Holm", None, None), ("ESS", "effective sample size", "without area weighting 92\\% of the samples fall on 24\\% of the domain; the effective sample size is 14\\% of the batch"),
        ("benefit capture", None, None), ("Schr\\\"odinger grid cost", None, None),
        ("Poisson E0", "uniform sampling on the 2-D Poisson peak", "it missed the peak on 2/5 seeds, every regional sampler on none"),
        ("cells", "numbers of cells", "direction-adaptive from $6\\times6$: 177 vs.\\ 344 cells; merging removes 42\\% / 29\\% of the cells at equal error"),
        ("points per cell", None, "in the first 3-D experiment the smallest cells hold a median of about 19 pool points; the pool for 64 points per smallest cell grows as $(s\\cdot2^D)^d$"),
        ("adjacency cost", "cost of the neighbour search", None), ("component costs", "cost of the components", None)]
POST_NEW = [("fine fixed grids", T + " from the coarse start vs.\\ DREIS on fixed grids, paired over the same seeds (Burgers 2000--2009, Schr\\\"odinger 2000--2004): "
             "Burgers $25\\times25$ 0.99 [0.73, 1.34], 6/10, $50\\times50$ 1.15 [0.95, 1.40], 6/10, $100\\times100$ 1.12 [0.77, 1.61], 7/10; "
             "Schr\\\"odinger paper grid 1.02 [0.91, 1.15], 3/5, $2\\times$ finer 1.06 [0.99, 1.14], 4/5 (Table~4 of the article)"),
            ("sampling on fixed grids", "from the grids saved at step 20,000 (Burgers, seeds 2000--2009): share of the samples on the shock strip $|x|\\le0.05$: "
             + T + " from $6\\times6$ 40\\%, $25\\times25$ 35\\%, $50\\times50$ 30\\%, $100\\times100$ 35\\%; effective sample size of the importance weights ($\\tau=1$) "
             "50--55\\% of the batch on every grid of both equations (script \\url{paper_journal/scripts/fine_grid_table.py})"),
            ("cost on fixed grids", "one CPU run per grid (Burgers, seed 2000, 5,000 steps): probe bookkeeping 1.5\\% ($25\\times25$), 1.7\\% ($50\\times50$), "
             "2.4\\% ($100\\times100$) of the clock; batch draw $<$ 1\\%; peak memory 473, 480, 561 MB"),
            ("VCMS-SD", "vs.\\ DREIS on the paper grid, seeds 2000--2004: $2\\times$ finer grid 1.067 [1.01, 1.13], 4/5; original formulas on the tree 0.977 [0.93, 1.03], 2/5"),
            ("waiting time between probes", "expected steps between two probes of a cell, from the grids saved at step 20,000 (Burgers, seeds 2000--2009), median: "
             + T + " from $6\\times6$ 1.6, $25\\times25$ 4.0, $50\\times50$ 18.6, $100\\times100$ 75.9; share of samples in cells that wait more than 10 steps: 0, 0, 42\\%, 77\\%"
             " (seeds 2000--2004: 18.7, 76.4 and 75\\%)"),
            ("original formulas on the tuned grid", "Burgers, seeds 2000--2004, vs.\\ DREIS: root mean square error near the shock ($|x|\\le0.05$) 1.089 [0.94, 1.26], 4/5; away from it 1.085 [1.06, 1.11], 5/5; "
             "share of samples in refined cells on seed 2000: 81\\%, with area weighting 48\\%; DREIS with $\\alpha=3.9$ vs.\\ DREIS 0.634 [0.43, 0.93], 0/5")]

# notebook -> rows that the generated ledger leaves out: (label, what, effect, wins, rule, outcome)
F18 = " (Burgers, 2015--2019)"
F19 = " (Burgers with a quarter of the viscosity, 2000--2004)"
EXTRA = {"18": [
    ("C", "batch of 4096 instead of 2048, fresh seeds" + F18, "1.167 [0.73, 1.87]", "3/5", "$>$ 1.05, $\\ge$ 4/5", "NOT confirmed"),
    ("C", "$\\beta_E=0.95$ instead of 0.9, fresh seeds" + F18, "1.153 [0.80, 1.66]", "3/5", "$>$ 1.05, $\\ge$ 4/5", "NOT confirmed"),
    ("C", "$\\beta_p=0.8$ instead of 0.9, fresh seeds" + F18, "0.851 [0.43, 1.69]", "2/5", "$>$ 1.05, $\\ge$ 4/5", "NOT confirmed"),
    ("C", T + " from $6\\times6$ vs.\\ DREIS on that grid, fresh seeds" + F18, "1.746 [1.46, 2.10]", "5/5", "$>$ 1.10, $\\ge$ 4/5", "holds (default settings, since no new setting passed)"),
    ("C", "direction-adaptive vs.\\ $2\\times2$ splits, from $6\\times6$, fresh seeds" + F18, "1.019 [0.94, 1.10]", "3/5", "$\\ge$ 1/1.10", "holds")],
  "19": [
    ("E", "first run: DREIS, $25\\times25$ vs.\\ $6\\times6$ grid" + F19, "1.139 [0.58, 2.24]", "3/5", "$>$ 1.10, $\\ge$ 4/5", "NOT met"),
    ("E", "first run: " + T + " from $6\\times6$ vs.\\ DREIS on that grid" + F19, "0.728 [0.49, 1.09]", "1/5", "$\\ge$ 1/1.10", "NOT met (worse)"),
    ("E", "first run: direction-adaptive vs.\\ $2\\times2$ splits" + F19, "0.855 [0.69, 1.06]", "1/5", "$>$ 1.05, $\\ge$ 4/5", "NOT met"),
    ("E", "first run: " + T + " from $6\\times6$ vs.\\ DREIS on $25\\times25$" + F19, "0.640 [0.25, 1.61]", "2/5", "report only", "0.64, 619 vs.\\ 625 cells")]}


def generic(s):
    for a, b in CELL:
        s = s.replace(a, b)
    s = re.sub(r"(?<!\\)\bours\b", lambda m: T, s)
    s = re.sub(r"\bvs (?=\S)", r"vs.\\ ", s)
    return re.sub(r"(?<![\w$\\])([<>]) ?(?=[\d.])", r"$\1$ ", s).replace("fine-grid error < 0.1", "fine-grid error $<0.1$")


rows, last, n = [], None, dict(C=0, E=0, P=0)
src = open(SRC, encoding="utf-8").read().split("\n")
src.sort(key=lambda l: NUM.get(l.split(" & ")[0], 99))        # keep each experiment together (stable sort)
for line in src:
    if line.startswith("%") or not line.strip() or line.strip() == r"\midrule":
        continue
    if "multicolumn{8}" in line:
        rows += [r"\midrule", r"\multicolumn{6}{@{}l}{\textbf{Post hoc analyses quoted in the article (label P; no rule fixed before the data)}}\\*"]
        continue
    m = re.match(r"-- & -- & P & .*?\\textbf\{(.*?)\}: (.*)\} \\\\$", line)
    if m:
        name, text = m.group(1), m.group(2)
        hit = [p for p in POST if p[0] == name]
        assert len(hit) == 1, name
        name, text = hit[0][1] or name, hit[0][2] or re.sub(r" \((Sec|Tab|Fig|Lim|Dec|Cost)[^()]*\)$", "", text)
        text = text.replace("p $\\le$", "$p\\le$")
        rows.append(rf"P & \multicolumn{{5}}{{p{{0.86\linewidth}}}}{{\textbf{{{name}}}: {generic(text)}}} \\")
        n["P"] += 1
        continue
    c = [x.strip() for x in line.rstrip("\\ ").split(" & ")]
    assert len(c) == 8, (len(c), line)
    nb, _, lab, what, eff, wins, bar, out = c
    if nb != last:                                   # the inverse-problem rows alternate between two notebooks
        rows += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{Experiment {NUM[nb]}. {dict(EXPS)[nb]}}}}}\\*"]
        last = nb
        for r in EXTRA.get(nb, []):
            rows.append(" & ".join(r) + r" \\")
            n[r[0]] += 1
    if nb == "18":                                   # the generated row says "registered, not run"
        continue
    hit = [t for b, k, t in WHAT if b == nb and what.startswith(k)]
    assert hit, (nb, what)
    tail = re.search(r"\(([^()]*?)\)$", what)
    where = ""
    if tail:
        t = tail.group(1).replace(r"\_", "_")
        pde = next((v for k, v in PDE.items() if re.search(rf"\b{k}\b", t)), "")
        seeds = re.search(r"\d{4}--\d{4}", t)
        where = ", ".join(x for x in (pde, seeds.group(0) if seeds else "") if x)
    if "kap2" in what.replace("\\_", "_"):              # the only one of the four that Experiment 19 did not repeat
        out = out.replace("nb 18 not run", "not repeated")
    new = hit[0] + (f" ({where})" if where else "")
    rows.append(" & ".join([lab, new, generic(eff), wins, generic(bar), generic(out)]) + r" \\")
    if lab in n:
        n[lab] += 1
for name, text in POST_NEW:
    rows.append(rf"P & \multicolumn{{5}}{{p{{0.86\linewidth}}}}{{\textbf{{{name}}}: {text}}} \\")
    n["P"] += 1

body = "\n".join(rows[1:]) + "\n"
# confirmatory tests whose rule was met: outcome "CONFIRMED" or "holds ..."; misses start with "NOT"
conf_out = [r.split(" & ")[-1] for r in rows if r.startswith("C & ")]
conf_met = sum(not o.startswith("NOT") for o in conf_out)
assert len(conf_out) == n["C"] and all(o.startswith(("NOT", "CONFIRMED", "holds")) for o in conf_out), conf_out
bad = re.findall(r"\b(?:E\d|C\dq?|F\dm?|D3\w*|A\\?_\w+|BR?s|BHs?|BQ|[GLN]\dq|I\dq?L?|T\dc?|nb ?\d+|V\d|GF\d|R\d|S\d|notebook)\b", body)
assert not bad, bad
open(OUT, "w", encoding="utf-8").write("% generated by paper_journal/scripts/plain_ledger.py -- do not edit by hand\n" + body)
old = open("paper_final/supplement_counts.tex", encoding="utf-8").read()
get = lambda k: int(re.search(r"\\%s\}\{(\d+)\}" % k, old).group(1))
extra = [r[0] for rs in EXTRA.values() for r in rs]
assert (n["C"] - extra.count("C"), n["E"] - extra.count("E"), n["P"] - len(POST_NEW)) == (get("ledgerConf"), get("ledgerExpl"), get("ledgerPost")), n
open("paper_journal/supplement_counts.tex", "w", encoding="utf-8").write(
    "% generated by paper_journal/scripts/plain_ledger.py\n"
    + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in
              (("ledgerRows", n["C"] + n["E"]), ("ledgerConf", n["C"]), ("ledgerConfMet", conf_met),
               ("ledgerExpl", n["E"]), ("ledgerPost", n["P"]))))
md = ["# Experiments of the article and their notebooks", "",
      "The article and Online Resource 1 number the experiments and describe them in words. This table gives the notebook of",
      "each one. The rules with the original codes are in [RULE_LEDGER.md](RULE_LEDGER.md) and",
      "[RULE_REGISTRY.md](RULE_REGISTRY.md); the codes are defined in `dreis_lab/experiments.py`.", "",
      "| experiment | title | notebook |", "|---|---|---|"]
for nb, title in EXPS:
    title = title.replace(r'\"o', "ö").replace(r"\times", "×").replace("$", "")
    md.append(f"| {NUM[nb]} | {title} | {nb} |")
open("docs/EXPERIMENT_INDEX.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print(n)
