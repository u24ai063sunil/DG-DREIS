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
| 18_better_settings | 35 | **0.15.0** | optional | ~3 h | **scaffolded** — confirm H_B4096 / β_E / β_p on seeds 2015–2019, then C1q+/C3q+/D3q+ |
| 19_sharp_localised | 50 | 0.15.1 | none | ~4 h (T4 ×2) | done 21 Nov: Sharp Burgers B1 matters 1.79, B2 rescue 1.87 (4/5), B3 bigger, B4 direction NOT confirmed (1.03); Poisson resolution does not matter, no harm |
| 20_seed_hygiene | 10 | 0.15.1 | prior Schrödinger C1q/C3q 2000–04 if available | ~2–2.5 h | done 22 Nov: S1 pooled 1.170 (10/10) HOLDS, S2 fresh 1.176 (5/5) HOLDS |
| 21_grid_family | 50 (80 without the prior zip) | **0.16.0** (ran on 0.16.1) | `kaggle/results_prior_nb21.zip` | ~4–4.5 h | **done 3 Dec** — GF1, GF3, GF5 hold; GF2, GF4 not met (ours not less grid-sensitive); `results/results_nb21.zip` |
| 22_baselines | 34 (+55 without the prior zip) | **0.16.1** | `kaggle/results_prior_nb22.zip` | ~4 h | **done 3 Dec** — BL1 holds on Burgers/Sharp, not on Schrödinger; BL2 non-inferior on all, but BR failed as a baseline (6× worse than uniform on Burgers; protocol mismatch) → 22b; `results/results_nb22.zip` |
| 22b_rad_matched | 15 (+75 without the prior zip) | **0.16.2** | `kaggle/results_prior_nb22b.zip` | ~2.5 h | **done 3 Dec** — RB0 not met on any PDE (RAD still worse than uniform); no RAD claim; `results/results_nb22b.zip` |
| 23_benefit_staleness | 40 (+70 without the prior zip) | **0.17.0** | `kaggle/results_prior_nb23.zip` | ~5.5 h | **done 4 Dec** — no rule for 'better' met (BB1, ST1), no harm anywhere (BB2, ST2); `results/results_nb23.zip` |
| 24_hadaptive | 30 (+90 without the prior zip) | **0.18.0** | `kaggle/results_prior_nb24.zip` | ~5 h | **done 4 Dec** — BH0 not met for BH or BHs on any PDE (0/30 seeds beat uniform; 2.4–9× worse); no h-adaptive claim, BH1/BH2 not evaluated; `results/results_nb24.zip` |
| 25_repro_seeds | 18 (+12 without the prior zip) | **0.19.0** | `kaggle/results_prior_nb25.zip` | ~4–5 h | **done 5 Dec** (RA1 not met on any of the three: KdV 1.135 (3/5), Allen–Cahn 1.004 (2/5), VCMS-FL 0.951 (2/5)) — E0/E1 on KdV, Allen–Cahn, VCMS-FL to 5 seeds (Table `tab:repro`); 2-D ring rescue piloted and dropped |
| 26_sharp_fresh_seeds | 30 | **0.20.0** | — | ~2–2.5 h | **done 6 Dec** — fresh seeds 2015–2024: RC1 holds (1.857, 9/10), RC2 holds (1.180, 8/10, CI 0.80–1.75), RC3 NOT met (0.635, 1/10); all 15 seeds: rescue 1.374 (12/15); `results/results_nb26.zip` |
| 27_xyt_scalability | 6 + 25 | **0.21.0** | — | ~4–5 h | **done 6 Dec** — pilot: no candidate grid-sensitive (0.98–1.00), burgers2d_R1000 in no-harm mode; H1 not met (1.026, 4/5), H2/H3 no harm (0.973, 0.992), H4 holds (cells 0.53×), H5 non-inferior (0.949, 0.967); `results/results_nb27.zip` |
| 28_shock3d | 12 (+ 50 not run) | **0.22.0** | — | ~2.2 h (2 GPUs, 20–25 min per run) | **done 8 Dec (registered on Zenodo, DOI 10.5281/zenodo.24948177, before the run)** — pilot: no candidate passed (16³ vs 4³ geo-mean: shock3d_x 1.246 [1.117, 1.390], diag 0.897, diag_sharp 1.242 [1.294, 1.193]); step 2 not run, as registered; `results/results_nb28.zip` |
| 29_seed_extensions | 65 | **0.22.0** | `kaggle/results_prior_nb29.zip` (dataset **dreis-nb29-prior**) | ~6 h | **done 8 Dec (registered on Zenodo, DOI 10.5281/zenodo.24948177, before the run)** — Q1a 2.773 (10/10), Q1b 1.636 (10/10), Q2 1.181 (4/5, CI 0.87–1.61), Q3a 1.164 (5/5), Q3b lowest 0.942 (25x25, 4/10): all hold; GF2 1.209 new / 1.093 pooled, GF4 not met; `results/results_nb29.zip` |

The current upload set should be rebuilt after code changes: `./scripts/make_bundles.sh` →
`kaggle/dreis-lab-code.zip` (**0.15.0+**) and `kaggle/dreis-lab-data.zip` (includes `burgers_sharp.npz` when present).
The prior-results zip (`results_prior_nb14b.zip`) is **not in git**; notebooks 15–16 were made runnable without it (15 runs C3q;
16 still answers HW3). Notebooks 18–19 need no prior results; notebook 20 benefits from attaching prior Schrödinger
C1q/C3q seeds 2000–2004 for the pooled S1 verdict. After each run, download the output zip into `results/`. Locally, merge with
`python scripts/merge_into_v2_all.py results/nb15_kaggle/results/v2 results/nb16_kaggle/results/v2` (or any path
that contains `exp/setting/seed*/final.json`), copying only runs whose `final.json` is not already in
`results/v2_all`. Never print Kaggle tokens or commit them.

### Launch order for notebooks 18–20

1. `./scripts/make_bundles.sh` and upload new versions of **dreis-lab-code** (0.15.0) and **dreis-lab-data**.
2. Import `notebooks/18_better_settings.ipynb` → GPU T4 ×2 → Save & Run All (~3 h). Paste REPORT; download `results_nb18.zip`.
3. Import `notebooks/19_sharp_localised.ipynb` → same (~4 h). Optional: wait for nb18 if you want to adopt confirmed
   training settings later; nb19 uses registered defaults by design.
4. Import `notebooks/20_seed_hygiene.ipynb` → attach prior Schrödinger runs if available (~2.5 h).
5. Merge outputs: `python scripts/merge_into_v2_all.py results/<nb>_kaggle/results/v2`

**Word reports:** `report_build/compute.py` needs the full historical `results/v2_all` (~494 runs) plus `results/P3*`.
With only the nb15/nb16 merge on a fresh clone, keep the committed `report_build/metrics.json` and existing `.docx`
files; rebuild after restoring the full archive locally.
