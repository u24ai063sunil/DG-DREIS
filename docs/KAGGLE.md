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
| 15_sensitivity | 60 (+5 C3q if prior zip missing) | 0.12.0 | optional `results_prior_nb14b.zip` (C3q is run in-notebook if absent) | ~5 h | done 20 Oct (`kavyabhatiya/dreis-nb15-sensitivity`; the prior zip was attached, so the notebook-11 C3q runs were reused) |
| 16_hardware_check | 10 per GPU | 0.12.0 | optional `results_prior_nb14b.zip` (needed only for bit-identity vs original T4 logs; HW3 does not) | ~1.5–2 h on P100 (~1 h on T4 ×2) | launched 19 Oct, `ojassrivastava05/dreis-nb16-hardware` |

The current upload set is `kaggle/dreis-lab-code.zip` (0.12.0) and `kaggle/dreis-lab-data.zip`. The prior-results zip
(`results_prior_nb14b.zip`, ~7 MB) is **not in git**; notebooks 15–16 were made runnable without it (15 runs C3q;
16 still answers HW3). After each run, download the output zip into `results/`. Locally, new runs are merged into
`results/v2_all`, copying only runs whose `final.json` is not there yet. Never print Kaggle tokens or commit them.
