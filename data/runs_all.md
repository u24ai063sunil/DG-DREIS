# `runs_all.csv`: one row per training run (1,005 runs)

The paper's run table, exported from the full training logs (`results/v2_all`, 1.2 GB; not in the repository,
available from the corresponding author on request). Every ratio in the paper and the rule ledger can be recomputed from
this table: pair two `exp_id`s on the same `setting` and `seed`, divide their `l2re`, and take the geometric mean.

| column | meaning |
|---|---|
| `exp_id` | configuration; each ID is defined in `dreis_lab/experiments.py` (e.g. `E1` DREIS on the paper grid, `C1q` DREIS on the 4x coarser grid, `C3q` the method from that grid) |
| `setting` | problem (`burgers`, `schrodinger`, `burgers_sharp`, ...) |
| `seed` | random seed; runs with the same seed share pool, initialisation, batches and probes |
| `steps` | training steps |
| `l2re` | relative L2 error, median over the last 20% of training (the paper's metric) |
| `l2re_final` | relative L2 error at the last step |
| `val_residual` | held-out residual (median over the last 20%); used to pick runs, never the reference |
| `param_err` | inverse problem only: relative error of the identified viscosity |
| `wall_clock_s` | training clock in seconds (includes probing and grid events) |
| `train_evals`, `probe_evals` | residual evaluations for training and for probing |
| `device`, `gpu`, `code_version` | where and with which code version the run was made |
| `leaf_count` ... `mass_refined` | final grid: cells, depth, splits, merges, refined fraction of the domain, sampling probability on refined cells |

The errors near and away from the shock (Section 6.8) and the probe waiting times (Section 6.3) are not in this table: they need
the saved predictions and grids (`region_metrics` in `dreis_lab/analysis.py`, `scripts/probe_staleness.py`).

`runs_18nov.csv` has the same columns for the 85 runs of 18 November 2026 that are not in the 1,005 (Experiment 19 and the first
run of Experiment 20 in Online Resource 1). There, `burgers_quarter_nu` is Burgers with a quarter of the viscosity. Export and
recomputation of its ratios: `paper_journal/scripts/export_18nov.py`.

Regenerate from `results/v2_all` with `.venv/bin/python paper_final/scripts/export_runs.py`.
