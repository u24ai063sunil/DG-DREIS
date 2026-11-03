# Running on Kaggle

1. Build bundles locally: `./scripts/make_bundles.sh` -> `kaggle/dreis-lab-code.zip`, `kaggle/dreis-lab-data.zip`.
2. kaggle.com -> Datasets -> New Dataset -> upload `dreis-lab-code.zip`, name it **dreis-lab-code** (private).
   Same for **dreis-lab-data**. For code updates: open the dataset -> New Version -> upload the new zip.
3. Notebooks -> New Notebook -> File -> Import Notebook -> choose `notebooks/NN_*.ipynb`.
4. Right panel: Add Input -> your two datasets; Settings -> Accelerator: GPU T4 x2 (phone-verified account needed).
5. Save Version -> Save & Run All (Commit). Runs in the background; you can close the browser.
6. Open the finished version -> Logs/Output: paste the REPORT block into the chat, or download the
   output zip into `results/` for full analysis.

Runs resume automatically from checkpoints if a session is interrupted: just commit the notebook again
with the previous version's output attached as an input (instructions in each notebook).

## Third dataset: dreis-prior-results (notebooks 10 onward)

Later notebooks reuse finished runs instead of recomputing them. Upload the zip named in the notebook as a new version
of the dataset **dreis-prior-results**. A new version replaces the old files, so the latest zip always contains every
run that the remaining notebooks need. Each notebook's first cells extract it into `results/v2` (`restore_from_inputs`).

| notebook | runs | needs code | needs prior results | approx. time (T4 ×2) | status |
|---|---|---|---|---|---|
| 12_direction_adaptive | 30 | 0.9.0 | `results_prior_nb12.zip` | 4–4.5 h | done 14 Oct |
| 13_confirm_merge | 25 | 0.10.0 | `results_prior_nb13.zip` | 2–2.5 h | done 15 Oct |
| 13b_kdv_coarse | 15 | 0.10.0 | `results_prior_nb13.zip` or `results_prior_nb14b.zip` | 5–5.5 h | done 17 Oct |
| 14_inverse_burgers | 25 | 0.10.0 | none | 2–2.5 h | done 15 Oct |
| 14b_inverse_lbfgs | 25 | 0.11.0 | `results_prior_nb14b.zip` (contains the trained notebook-14 runs) | ~1 h | done 15 Oct |
| 15_sensitivity | 60 (12 H variants × 5 seeds; +5 C3q if prior zip missing — in the 20 Oct run the prior zip was attached and C3q was reused) | 0.12.0 | optional `results_prior_nb14b.zip` (C3q is run in-notebook if absent) | ~5.3 h | **done** 20 Oct, `kavyabhatiya/dreis-nb15-sensitivity` |
| 16_hardware_check | 10 per GPU | 0.12.0 | optional `results_prior_nb14b.zip` (needed only for bit-identity vs original T4 logs; HW3 does not) | ~0.9 h on T4 (session got T4, not P100) | **done** 19 Oct, `ojassrivastava05/dreis-nb16-hardware`; HW1 checked locally: 10/10 bit-identical. HW2 run on the laptop CPU instead (`scripts/run_hw_cpu.py`, no P100 offered): median 6.4% per-run difference, conclusion holds |
| 17_refinement_rules | 25 | 0.13.0 | `results_prior_nb17.zip` | ~4.5–5 h | done 2 Nov: H1 and H2 hold (KdV 0.44x cells, no loss); P1 worse (learning-progress energy) |
| 17b_churn_fix | 15 | 0.14.0 | `results_prior_nb17bc.zip` | ~3.5–4 h | done 3 Nov: C1 churn NOT fixed (merges 0.44x, target 0.25x); C2 KdV 0.35x cells, acc 1.003 CONFIRMED; C3 Burgers no harm, rescue 1.615 HOLDS |
| 17c_gradnorm | 10 | 0.14.0 | `results_prior_nb17bc.zip` | ~2 h | done 3 Nov: P2 Burgers WORSE (0.76), Schrodinger no harm (1.00); energy transform too flat (diagnosed) |

The current upload set is `kaggle/dreis-lab-code.zip` (0.14.0) and `kaggle/dreis-lab-data.zip`. The prior-results zip
(`results_prior_nb14b.zip`) is **not in git**; notebooks 15–16 were made runnable without it (15 runs C3q;
16 still answers HW3). After each run, download the output zip into `results/`. Locally, merge with
`python scripts/merge_into_v2_all.py results/nb15_kaggle/results/v2 results/nb16_kaggle/results/v2` (or any path
that contains `exp/setting/seed*/final.json`), copying only runs whose `final.json` is not already in
`results/v2_all`. Never print Kaggle tokens or commit them.

**Word reports:** `report_build/compute.py` needs the full historical `results/v2_all` (~494 runs) plus `results/P3*`.
With only the nb15/nb16 merge on a fresh clone, keep the committed `report_build/metrics.json` and existing `.docx`
files; rebuild after restoring the full archive locally.
