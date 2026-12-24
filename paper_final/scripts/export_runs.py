"""Export the run table data/runs_all.csv (one row per run) from the full logs in results/v2_all.
Run from the project root: .venv/bin/python paper_final/scripts/export_runs.py"""
import csv

from dreis_lab.analysis import load_runs

GRID = ["leaf_count", "max_depth", "split_total", "merge_total", "refined_area_frac", "mass_refined"]
COLS = ["exp_id", "setting", "seed", "steps", "l2re", "l2re_final", "val_residual", "param_err", "wall_clock_s",
        "train_evals", "probe_evals", "device", "gpu", "code_version"] + GRID

rows = []
for r in load_runs("results/v2_all"):
    rb, fi, g = r.get("robust_last20") or {}, r.get("final") or {}, r.get("grid") or {}
    rows.append({"exp_id": r["exp_id"], "setting": r["setting"], "seed": r["seed"], "steps": r["steps"],
                 "l2re": rb.get("l2re"), "l2re_final": fi.get("l2re"), "val_residual": rb.get("val_residual"),
                 "param_err": rb.get("param_err"), "wall_clock_s": r.get("wall_clock_s"),
                 "train_evals": r.get("train_evals"), "probe_evals": r.get("probe_evals"), "device": r.get("device"),
                 "gpu": r.get("gpu"), "code_version": r.get("code_version"), **{k: g.get(k) for k in GRID}})
rows.sort(key=lambda x: (x["setting"], x["exp_id"], x["seed"]))
with open("data/runs_all.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    w.writerows(rows)
print(len(rows), "runs -> data/runs_all.csv")
