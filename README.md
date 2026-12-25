# Tree-DREIS: Measure-Consistent Dynamic Grids for Regional Importance Sampling in PINNs

Code, experiments and papers for **Tree-DREIS**, our extension of **DREIS-PINN** (Dynamic Regional Energy-based
Importance Sampling for physics-informed neural networks; Yu, Hou, He, Zhou, Feng, Lv, SSRN preprint 2026,
[doi:10.2139/ssrn.7014098](https://doi.org/10.2139/ssrn.7014098)).

> **Name.** The method was called **DG-DREIS** until 24 Dec 2026. It was renamed because "DG" is widely read as
> "discontinuous Galerkin". The repository was renamed on 25 Dec 2026 (old links redirect); the notebooks, the code comments, the Zenodo registration and the
> IEEE version still use the old name; it is the same method.

DREIS samples collocation points from a fixed, hand-tuned grid of regions. Tree-DREIS lets that grid refine hard cells
and coarsen easy ones during training. It weights regions by area, so the sampling stays measure-consistent, and it
reduces exactly to DREIS on a uniform grid.

**Authors:** Abhinav Joshi, Sunil Jaat, Kavya Bhatiya, Ojas Srivastava, Tanmoy Hazra, Anupam Shukla. Department of
Artificial Intelligence, Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat, India.

## Papers

**Final paper:** [`Tree-DREIS_paper.pdf`](Tree-DREIS_paper.pdf), the journal version, with
[`Tree-DREIS_supplement.pdf`](Tree-DREIS_supplement.pdf) (Online Resource 1).

| folder | version | status |
|---|---|---|
| [`paper_journal/`](paper_journal/) | **Computational and Applied Mathematics** (Springer, svjour3 `smallextended`): `main.pdf`, supplement `ESM_1.pdf`, Overleaf zip | being prepared for submission; see [`paper_journal/README.md`](paper_journal/README.md) |
| [`paper_final/`](paper_final/) | IEEE conference format (8 pages), earlier version under the name DG-DREIS | archived |

Both versions report the same experiments. The journal version was revised on 24 Dec 2026 (new name, new sections on fine
fixed grids and on the original formulas, simpler wording); where they differ, the journal version is the current one.

## Main findings (1,090 paired training runs: a main set of 1,005 and 85 reported separately; decision rules written before each experiment)

Most results are exploratory: of 154 rules, 18 were confirmatory and 11 of those held.

- **Area weighting is essential from a coarse start.** Applying DREIS's per-region formulas to a refined grid multiplies
  the sampling of refined areas by up to four per level. From a coarse start this is 2.5× worse than Tree-DREIS and
  1.56× worse than not refining at all (15 seeds). From the tuned grid the same formulas gave a small gain over DREIS
  (1.07×, five seeds, not repeated).
- **Recovery from a coarse grid.** Starting from a 4× coarser grid, Tree-DREIS beats fixed DREIS on that same grid by:
  - Burgers: 1.75× in a test fixed in advance on five fresh seeds (CI 1.46–2.10, 5/5; confirmed), 1.63× over the 15 seeds
    of the main set (CI 1.53–1.73; exploratory);
  - 1.17× on Schrödinger (CI 1.15–1.19, 10/10 seeds; confirmed on fresh seeds).

  It matches the hand-tuned grid with 55–70% of its cells.
- **One run replaces a grid search.** One Tree-DREIS run from a coarse grid is as accurate as a DREIS search over about
  three grids. Over eight starting grids it is 1.17× more accurate than DREIS, but not clearly less sensitive to the
  starting grid.
- **A fine fixed grid is a simple alternative in 2-D.** Tree-DREIS is about as accurate as DREIS on a finer fixed
  grid (6–15% more accurate; the intervals include 1).
- **Direction-adaptive splitting** cuts each hot cell along x, t or both. It is 9.5% more accurate than the 2×2
  quadtree at equal cell count (15/15 seeds; confirmed on fresh seeds).
- **Limits.**
  - On a sharper shock the gain is smaller and uncertain (1.18×, CI 0.80–1.75).
  - Tree-DREIS does not beat DREIS on its own tuned grid.
  - It is neutral where resolution does not limit accuracy (KdV, Allen–Cahn, VCMS).
  - No three-dimensional (x, y, t) problem tried so far was limited by the grid, so the gain in 3-D is untested.

Every decision rule, with its effect, confidence interval, label (confirmatory, exploratory or post hoc) and outcome, is
listed in Online Resource 1 of the journal version, in plain words, and in [`docs/RULE_LEDGER.md`](docs/RULE_LEDGER.md),
with the experiment codes used in the code. [`docs/EXPERIMENT_INDEX.md`](docs/EXPERIMENT_INDEX.md) links the experiment
numbers of the article to the notebooks. Notebooks 28 and 29 were also registered publicly on Zenodo before they ran
([doi:10.5281/zenodo.24948177](https://doi.org/10.5281/zenodo.24948177)).

## Repository layout

| path | contents |
|---|---|
| `dreis_lab/` | Python package: PDEs, samplers (uniform, DREIS, Tree-DREIS), quadtree and d-dimensional grids, trainer, L-BFGS polishing, experiment registry, analysis |
| `tests/` | pytest suite (CPU): mass conservation, exact reduction to DREIS, bit-identical resumption, split and merge rules |
| `notebooks/` | Kaggle driver notebooks 00–29 (one per experiment), generated by `scripts/build_notebooks.py` |
| `scripts/` | notebook and bundle builders, cost and pool-size benchmarks, result merging |
| `data/` | reference solutions for the benchmark PDEs |
| `docs/` | rule ledger and registry, Zenodo registrations (`docs/osf/`), costs, architecture, Kaggle workflow, related work, replies to reviews |
| `paper_journal/`, `paper_final/` | the papers, with scripts that recompute every number, figure and table (`paper_final/scripts/`) |

The raw training logs (`results/`, about 1 GB) are not in the repository; they are available from the corresponding author on
request and can be reproduced with the notebooks. The summary statistics are in `paper_final/scripts/paper_stats.json` and in
the rule ledger.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e . pytest
pytest -q
```

```python
from dreis_lab.experiments import get_config
from dreis_lab.trainer import train
cfg = get_config("C3q", "burgers", seed=2000, data_dir="data", out_dir="results/v2")   # Tree-DREIS from a 6x6 grid
print(train(cfg)["final"])
```

Running the experiments on Kaggle GPUs is described in [`docs/KAGGLE.md`](docs/KAGGLE.md). The paper statistics,
the rule ledger and the figures are regenerated with `.venv/bin/python paper_final/scripts/<name>.py`, run from the
project root. These scripts need the local `results/v2_all` archive.

## Citation

If you use this code, please cite the paper (journal version under preparation):

> A. Joshi, S. Jaat, K. Bhatiya, O. Srivastava, T. Hazra, A. Shukla. *Tree-DREIS: Measure-Consistent Dynamic Grids for
> Regional Importance Sampling in Physics-Informed Neural Networks.* Code: https://github.com/u24ai063sunil/Tree-DREIS

The DREIS-PINN paper itself is not included in this repository.
