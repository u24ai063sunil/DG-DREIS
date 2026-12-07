#!/usr/bin/env python3
"""Pool points per cell as the dimension grows (review of 7 Dec). A measurement, not a registered rule.

(1) Measured: points per leaf at the end of the notebook 27 runs (pool 2^18 on [0, 1]^3, ours from 3^3, depth <= 3
    per axis), from each run's grid_final.npz.
(2) Arithmetic: a cell refined D levels deep along all d axes from an s^d start holds a fraction (s 2^D)^-d of the
    domain, so a pool of N points gives it N / (s 2^D)^d points on average. The pool needed for m points in the
    smallest possible cell is m (s 2^D)^d.
Run from the project root: .venv/bin/python scripts/nd_pool_points.py"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")


def measured():
    out = []
    for e in ("T3o", "T3k"):
        for f in sorted(glob.glob(os.path.join(ROOT, f"results/v2_all/{e}/burgers2d_R1000/seed200[0-4]/grid_final.npz"))):
            z = np.load(f)
            n, vol = z["n"], np.prod(z["a1"] - z["a0"], 1)
            small = vol <= vol.min() * (1 + 1e-9)
            out.append(dict(exp=e, seed=int(f.split("seed")[1][:4]), cells=int(len(n)), min_points=int(n.min()),
                            median_points=float(np.median(n)), smallest_cells=int(small.sum()),
                            smallest_cell_median_points=float(np.median(n[small])),
                            smallest_cell_volume=float(vol.min())))
    return out


def arithmetic(m=64):
    rows = []
    for d in (1, 2, 3, 4, 5):
        for s, D in ((6, 2), (3, 3), (4, 2)):
            cells = (s * 2 ** D) ** d
            rows.append(dict(d=d, start=s, depth=D, finest_cells=cells, points_per_finest_cell_at_2e18=2 ** 18 / cells,
                             pool_for_64_points=m * cells))
    return rows


def main():
    meas, ar = measured(), arithmetic()
    for r in meas:
        print(r)
    for r in ar:
        print(r)
    json.dump(dict(measured_nb27=meas, arithmetic=ar),
              open(os.path.join(ROOT, "paper_final", "scripts", "nd_pool_points.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
