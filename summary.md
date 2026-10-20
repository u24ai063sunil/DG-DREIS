# DG-DREIS: Project Summary

*Status on 20 October 2026. Repository: github.com/u24ai063sunil/DG-DREIS (private).*

## 1. What the project is

**The paper.** DREIS-PINN (Yu, Hou, He, Zhou, Feng, Lv) trains physics-informed neural networks (PINNs) with an
adaptive sampler. The domain is cut into a **fixed grid of cells**, each cell keeps a running "energy" (how wrong the
network is there), and more training points are drawn from high-energy cells.

**Our goal.**
1. Reproduce DREIS.
2. Replace its fixed, hand-tuned grid with a **dynamic grid** (DG-DREIS): cells split where the problem is hard and
   merge back where it is easy.

The paper itself names an adaptive grid as future work (p. 11).

**The one-sentence result.** Our dynamic grid makes DREIS **robust to a badly chosen grid**. With direction-adaptive
splitting it is also **about 10% more accurate at the same number of cells** on problems like Burgers. It gives no
accuracy gain on the paper's own tuned grid with plain 2×2 splits, it is neutral on problems where the grid size does
not matter, and it carries over to inverse problems.

Every concept is explained in simple terms in `explaination_full.docx`.

## 2. What has been built

| Item | Where | State |
|---|---|---|
| Python package (PDEs, samplers, dynamic grid, trainer, inverse problems, L-BFGS polishing, analysis) | `dreis_lab/` (v0.12.0) | done |
| Automated tests | `tests/` (85 tests, CPU) | all pass |
| Kaggle notebooks 00–16 (each prints a REPORT with rules fixed in advance) | `notebooks/`, built by `scripts/build_notebooks.py` | 00–15 run; **16 launched, report pending** |
| Reference data for 6 PDEs (including our own solvers for the two VCMS cases) | `data/` | done |
| Training runs | `results/v2_all` (554 runs, all on Tesla T4; not in git) | done |
| Project report (30 pages) | `DREIS_Project_Report.docx` | up to date to notebook 13b |
| Mentor report (10 pages) | `report_implementation_DREIS_OUR_solution.docx` | up to date to notebook 13b |
| Concept explanation (15 pages) | `explaination_full.docx` | up to date |
| Design spec | `complete_solution.docx` (v2.0), `docs/ARCHITECTURE.md` | done |
| Related work (48 checked references) | `docs/RELATED_WORK.md` | done; Trynda / GRAR / ASRR **full texts read 19 Oct**; novelty locked |
| Methods paper draft | `docs/PAPER_DRAFT.md` | drafted 19 Oct from the mentor report + architecture |
| Answers to the professor's questions | `docs/PROFESSOR_QA_OCT14.md` | done (status table at top) |
| Kaggle workflow | `docs/KAGGLE.md` | done |
| Git repository | GitHub, private | pushed |

## 3. What we did, in order

| When | Step | Runs | Outcome |
|---|---|---|---|
| 28 Sep | Read the paper and spec documents; wrote the design `complete_solution.docx` | – | measure-consistent design (area weighting, contact-weighted neighbours) |
| late Sep | Built the code, the tests and the Kaggle workflow (P0–P2) | – | T4×2 at ~17–30 ms per step, 4 runs in parallel |
| late Sep | P3: first reproduction on all 6 PDEs | 18 | large end-of-training error swings; median over the last 20% introduced |
| 29 Sep | P3b: tuning on a held-out seed (1999) with the validation residual | ~14 | α = 1, τ = 1, smooth learning-rate decay (step decay gave 13× swings) |
| 30 Sep | nb04–05: protocol-v2 baselines and multi-seed | 66 | DREIS beats uniform 3.1× on Burgers (5/5); at the paper grid nothing of ours beats DREIS |
| 30 Sep | nb06: ours from a 2× coarser grid | 30 | Burgers: within 6% of DREIS with 454 vs 625 cells; first rule passed |
| 1–4 Oct | nb07–08: 4× coarser start (6×6), then confirmation | 77 | robust result: **ours vs fixed 6×6 = 1.69× (10/10)**; "beats DREIS 1.19×" was a false positive (0.99 on 10 seeds) |
| 4 Oct | nb09: improvement ideas (probe coverage, probe reuse, merging) | 45 | all failed; probe reuse catastrophic |
| **12 Oct** | **Professor's first review (4 requests, section 4)** | | |
| 12–14 Oct | nb10, nb10b: grid sensitivity incl. too-fine starts, Burgers and Schrödinger | 75 | fixed DREIS varies 1.71× across grids, ours ~1.09×; merging saves 29–42% of cells |
| 13 Oct | nb11: ablation (15 variants) | 85 | area weighting essential (0.47× without); the split direction matters |
| **14 Oct** | **Professor's second review (6 questions, section 5)** | | |
| 14 Oct | Related-work study; direction-adaptive splitting coded; nb12 | 30 | half the added cells, same or better accuracy; not adopted (a flawed rule) |
| 15 Oct | nb13: fresh-seed confirmation + merging | 25 | **~10% better at equal cells, confirmed (15/15)** |
| 15 Oct | nb14, nb14b: inverse Burgers, then L-BFGS polishing | 50 | ν recovered to ~0.5%; sampler helps only the Adam phase |
| 16 Oct | Concept-explanation document | – | `explaination_full.docx` |
| 17 Oct | nb13b: KdV from a 4× coarser grid | 15 | KdV not grid-sensitive; ours neutral |
| 17 Oct | nb15 (sensitivity sweep) and nb16 (hardware check) built | – | ready to run |
| 18 Oct | Git repository created and pushed | – | private GitHub repo |
| **19 Oct** | Trynda / GRAR / ASRR read in full; novelty locked; paper drafted; nb15/16 launched on two Kaggle accounts | 60+10 GPU | extras in §8 not started (overlap not large) |
| 20 Oct | nb15: sensitivity of the untuned settings | 60 | loss settings matter (batch 4096 1.52×, 5/5; IC/BC weight 0.3 0.52×); sampler settings κ, η insensitive |

## 4. Professor's first review (12 October): all done

| Request | What we did | Result |
|---|---|---|
| 1. Run ours from a 50×50 start | nb10/10b: ours from the paper grid pre-split to 50×50 (F3), with and without merging (F3m) | Works: from 50×50 ours is within ~9% of the best fixed grid (0.915). The overall rule (ours within 10% from *every* start) missed by a hair because of the 12×12 start (0.905 vs 0.909). Merging removes 42% (Burgers) / 29% (Schrödinger) of the cells at equal accuracy. |
| 2. Why 4 children, why not 5? | nb11 ablation of split shapes, then direction-adaptive splitting (nb12–13) | The direction matters, not the number. x-only matched 2×2 with 4.7× fewer cells; t-only was 0.65×; 3×3 gave no gain. Letting each cell choose its direction: **~10% better at equal cells on Burgers (15/15, confirmed on fresh seeds)**. |
| 3. Study DREIS and related methods | `docs/RELATED_WORK.md` (48 references, each checked) | Closest prior art: Trynda et al. 2025. **Full text read 19 Oct** (FEM guiding mesh, refine-only, roulette then uniform-in-element; no DREIS probing / neighbour IS / merge). GRAR and ASRR also read. Novelty locked: keep the three-point claim. Optional extra PDEs not required. |
| 4. Ablation study | nb11: 15 single changes of C3q, 5 fresh seeds | Area weighting is essential (0.47× without it); the split direction is essential (t-only 0.65×); less or later refinement keeps ~80% of the benefit; 7 other parts have no measurable effect. |

## 5. Professor's second review (14 October)

| # | Question | Status | Answer / result |
|---|---|---|---|
| 1 | How were the hyperparameters chosen, with proof? | **Done** (nb15 run 20 Oct, `kavyabhatiya/dreis-nb15-sensitivity`); 4 "better" variants not yet confirmed on fresh seeds | Each setting is tagged: from the paper (page/table cited), tuned by us on a held-out seed without the true solution (α, τ, learning-rate decay), or ours and backed by the ablation. **Sweep (nb15):** the sampler settings κ and η are insensitive, and β_E/β_p have moderate effects (1.13–1.22, 4/5) that need fresh seeds. The loss settings matter most: a batch of 4,096 is 1.52× better on 5/5 seeds (only 6% slower), 1,024 is worse; IC/BC weight 0.3 is 0.52× (0/5), and 3 is better on average but inconsistent. My prediction (no variant better) was wrong. |
| 2 | Papers related to DREIS and our approach | **Done** | See row 3 of section 4. Area weighting is standard in adaptive Monte Carlo (VEGAS, Foam); binary direction-chosen splits are standard in MISER. Our contribution is showing both are needed inside DREIS. |
| 3 | Does the implementation depend on the machine? | **Check launched 19 Oct** (nb16 on Kaggle P100, `ojassrivastava05/dreis-nb16-hardware`) | Same machine + seed → bit-identical, also across different Kaggle sessions (checked). Different hardware or thread counts change the last digits, which can grow over a run. So every claim uses 5–15 paired seeds, and all 494 protocol-v2 runs used Tesla T4. Notebook 16 reruns C1q/C3q on a P100. |
| 4 | Does the method work for inverse problems? | **Done** (nb14, nb14b) | Burgers with unknown viscosity ν, learned from 2,000 noisy observations. **Adam phase:** DREIS beats uniform 1.65×, and ours rescues the coarse grid 1.37× (5/5), with parity to the paper grid at half the cells. **After L-BFGS:** every method recovers ν to ~0.5%, the u error is ~6×10⁻⁴, and the sampler no longer matters (uniform slightly better). |
| 5 | Does it work on other PDEs? | **Done** (all 6 paper PDEs; KdV coarse start in nb13b) | Ours helps where the grid size matters: Burgers 1.63× (15/15) and Schrödinger 1.16× (5/5) against a fixed coarse grid. It is neutral where it does not: KdV 1.00, Allen–Cahn, the two VCMS cases. It never clearly hurt. |
| 6 | Does merging cells help? | **Done** (nb10, nb10b, nb13) | It saves cells but does not improve accuracy: 29–42% fewer cells at equal error from a too-fine start. With direction-adaptive splitting it is 9.5% more accurate with 10% fewer cells. It never fires from a coarse start (refined cells stay hard). |

## 6. Main results at a glance

| Claim | Evidence | Status |
|---|---|---|
| Default training settings are not optimal | batch 4,096 is 1.52× better (5/5) for every method alike; IC/BC weight < 1 hurts | found in nb15; comparisons stay fair (same settings for all methods) |
| Robust to a too-coarse grid | Burgers 6×6: ours 1.63× better than fixed (15/15); Schrödinger 1.16× (5/5) | confirmed |
| Less sensitive to the grid choice | fixed DREIS varies 1.71× across grids, ours ~1.09× (Burgers) | observed; the strict rule missed narrowly (0.905 vs 0.909) |
| Area weighting is necessary | without it 0.47×, worse than a fixed coarse grid | confirmed (ablation) |
| Direction-adaptive splitting is more accurate | Burgers +9.5% at equal cells (15/15, fresh seeds 5/5); Schrödinger neutral | confirmed on Burgers; not made the default (a rule fixed in advance) |
| Merging saves cells | 29–42% fewer at equal accuracy | confirmed |
| Ours beats DREIS on its tuned grid | no (quadtree); the earlier 1.19× was a false positive | not supported |
| Works for inverse problems | faster Adam phase; no final advantage after L-BFGS | confirmed, with that limit |
| Helps on every PDE | only where grid resolution matters | KdV, Allen–Cahn, VCMS: neutral |

**How results were obtained.**
- Every experiment's pass/fail rules and predictions were written down before the runs.
- Promising results were re-tested on fresh seeds.
- Comparisons are paired by seed (ratio > 1 means the first method is better).
- Narrow misses were recorded as misses, never re-scored.
- Wrong predictions are stated in the reports.

## 7. What is still open

1. **Notebook 15: done** (20 Oct, merged into `results/v2_all`). Closes question 1. **Optional confirmation
   (~2–3 h):** rerun C1q / C3q / D3q with batch 4,096 (and possibly IC/BC weight 3, β_E 0.95) on fresh seeds. This
   checks that the main conclusions keep their size with better training settings, before any default is changed.
2. **Notebook 16** launched 19 Oct on Kaggle P100 (`ojassrivastava05/dreis-nb16-hardware`, ~1.5–2 h). Closes
   question 3 HW3 (C3q vs C1q on the new GPU). Bit-identity vs the original T4 logs still needs the prior-results
   archive.
3. **Trynda / GRAR / ASRR: done.** Full texts read 19 Oct. Novelty locked in `docs/RELATED_WORK.md` §8: keep the
   three-point contribution (DREIS-specific probing + propagation + tempered IS; area-weighting necessity;
   robustness + direction-adaptive on Burgers). Optional extra PDEs in §8 below are **not** required.
4. After 16 finishes: merge into `results/v2_all`, paste REPORT blocks into `docs/PAPER_DRAFT.md` §5.7–5.8,
   `docs/PROFESSOR_QA_OCT14.md`, this file, rebuild Word reports if `results/v2_all` is present, then commit
   (never commit `results/` or Kaggle tokens).

## 8. Possible next steps (optional, not requested)

- **New PDEs with sharp, localised features**, where our method should help most: Burgers with 4× smaller viscosity
  (exact Cole–Hopf reference), or a 2-D Poisson/Helmholtz problem with a peak or boundary layer.
- **Moving hard regions**, where merging should matter for accuracy, not only for cell count.
- **Confirming direction-adaptive splitting** on another PDE with an axis-aligned feature, before making it the default.
- **Write-up:** the defensible story is "robustness to the grid choice, area weighting as a necessary condition,
  direction-adaptive splitting as a confirmed improvement for axis-aligned features".

## 9. How to reproduce

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e . pytest
pytest -q                                     # 85 tests
python scripts/build_notebooks.py && bash scripts/make_bundles.sh
```

Experiments run on Kaggle GPUs: upload `kaggle/dreis-lab-code.zip`, `kaggle/dreis-lab-data.zip` and the
prior-results zip as datasets, then run a notebook (see `docs/KAGGLE.md`). Reports are rebuilt with
`report_build/compute.py` → `figs.py` → `node build_report.js` / `build_mentor.js` / `build_explanation.js`.
