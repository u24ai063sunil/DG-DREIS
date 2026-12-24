"""Export data/runs_18nov.csv: the 85 runs of 18 Nov 2026 that are not in data/runs_all.csv (Experiment 19 and the first
run of Experiment 20 in Online Resource 1), and print the ratios quoted from them. Same columns as runs_all.csv.
Run from the project root: .venv/bin/python paper_journal/scripts/export_18nov.py   (needs the logs in results/v2_all;
with --check it only recomputes the ratios from the CSV)."""
import csv
import sys

import numpy as np
from scipy.stats import t

OUT = "data/runs_18nov.csv"
if "--check" not in sys.argv:
    sys.path.insert(0, ".")
    from dreis_lab.analysis import load_runs
    cols = next(csv.reader(open("data/runs_all.csv")))
    grid = cols[cols.index("leaf_count"):]
    rows = []
    for r in load_runs("results/v2_all"):
        if r["code_version"] != "0.15.0" or r["setting"] == "schrodinger":    # Schrodinger: identical repeats of runs_all.csv
            continue
        rb, fi, g = r["robust_last20"], r["final"], r.get("grid") or {}
        x = {k: r.get(k) for k in cols}
        x.update({k: g.get(k) for k in grid}, l2re=rb.get("l2re"), l2re_final=fi.get("l2re"),
                 val_residual=rb.get("val_residual"), param_err=rb.get("param_err"))
        if x["setting"] == "burgers_sharp":                                  # nu/4 here, nu/2 in runs_all.csv
            x["setting"] = "burgers_quarter_nu"
        rows.append(x)
    rows.sort(key=lambda x: (x["setting"], x["exp_id"], x["seed"]))
    assert len(rows) == 85, len(rows)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

err = {}
for r in csv.DictReader(open(OUT)):
    err.setdefault((r["setting"], r["exp_id"]), {})[r["seed"]] = float(r["l2re"])
for s, a, b in [("burgers", "H_B4096", "C3q"), ("burgers", "H_bE0.95", "C3q"), ("burgers", "H_bp0.8", "C3q"),
                ("burgers", "C3q+", "C1q+"), ("burgers", "D3q+", "C3q+")] + [
                (s, *p) for s in ("burgers_quarter_nu", "poisson_peak")
                for p in (("E1", "C1q"), ("C3q", "C1q"), ("D3q", "C3q"), ("C3q", "E1"))]:
    A, B = err[s, a], err[s, b]
    d = np.array([np.log(B[k] / A[k]) for k in sorted(A)])
    h = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    print(f"{s:19s} {a:8s} vs {b:5s} {np.exp(d.mean()):.3f} [{np.exp(d.mean() - h):.2f}, {np.exp(d.mean() + h):.2f}] {(d > 0).sum()}/{len(d)}")
