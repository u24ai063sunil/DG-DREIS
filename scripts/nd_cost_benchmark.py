#!/usr/bin/env python3
"""Cost of resolving a sharp front with octree vs direction-adaptive (k-d) splits in d = 2, 3, 4 (no training).

A measurement, not a registered rule (notebook 27 companion). Start: 2 cells per axis on [0, 1]^d. Front: the plane
n . z = 0.5 + 1e-3 (axis-aligned n = e_1, or oblique n = (1, 1, ..., 1) / sqrt(d)). Repeatedly split every leaf that the
front crosses until it is `levels` halvings deep along every axis the front varies on:
  octree: halve all axes (2^d - 1 new cells);
  k-d:    halve axis k only if its share of the front's variation in the cell, (n_k h_k)^2, is >= 0.25 x the largest
          (the direction-adaptive rule of the paper with dir_rho = 0.25 applied to an exact residual).
Reports final cells and the time of one face-adjacency build at the final grid, fast (sort-based, used since code
0.22.0) and all-pairs (notebook 27; skipped above 12,000 cells), plus a scaling series to larger grids.
Run from the project root: .venv/bin/python scripts/nd_cost_benchmark.py"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dreis_lab.grid_nd import GridND  # noqa: E402


def refine(d, normal, mode, levels=3, n_pts=20_000, seed=0):
    n = np.asarray(normal, float); n /= np.linalg.norm(n)
    c = 0.5 + 1e-3
    pts = np.random.default_rng(seed).uniform(0, 1, size=(n_pts, d))
    g = GridND(np.zeros(d), np.ones(d), (2,) * d, pts, adjacency="contact")
    active = np.abs(n) > 1e-12
    while True:
        h = g.a1 - g.a0
        ctr = 0.5 * (g.a0 + g.a1)
        crosses = np.abs(ctr @ n - c) <= 0.5 * (np.abs(n) * h).sum(1)
        deep = ((g.lev >= levels) | ~active[None]).all(1)          # resolved along every axis the front varies on
        if mode == "kd":
            v = (n[None] * h) ** 2
            halve = (g.lev < levels) & active[None] & (v >= 0.25 * v.max(1, keepdims=True))
        else:
            halve = np.broadcast_to(g.lev < levels, g.lev.shape)     # octree: all axes (until the depth limit)
        chosen = np.nonzero(crosses & ~deep & halve.any(1))[0]
        if not len(chosen):
            break
        shapes = [tuple(2 if k else 1 for k in halve[r]) for r in chosen]
        g.split(chosen, shapes)
    t = time.perf_counter(); g._adjacency_fast(); dt = time.perf_counter() - t
    dt_old = float("nan")
    if g.L <= 12_000:
        t = time.perf_counter(); g._adjacency(); dt_old = time.perf_counter() - t
    return g.L, dt, dt_old


def main():
    out = []
    for d in (2, 3, 4):
        for name, normal in (("axis-aligned", np.eye(d)[0]), ("oblique", np.ones(d))):
            row = dict(d=d, front=name)
            for mode in ("octree", "kd"):
                L, dt, dt_old = refine(d, normal, mode)
                row[f"{mode}_cells"] = L
                row[f"{mode}_adjacency_s"], row[f"{mode}_adjacency_allpairs_s"] = round(dt, 3), round(dt_old, 3)
            row["kd_over_octree"] = round(row["kd_cells"] / row["octree_cells"], 3)
            out.append(row)
            print(row, flush=True)
    # scaling of the adjacency build alone (review of 7 Dec): octree refinement of an oblique front, deeper levels
    scale = []
    for d, levels in ((3, 3), (3, 4), (3, 5), (4, 3), (4, 4)):
        L, dt, dt_old = refine(d, np.ones(d), "octree", levels=levels, n_pts=200_000)
        row = dict(d=d, levels=levels, cells=L, adjacency_s=round(dt, 3), adjacency_allpairs_s=round(dt_old, 3))
        scale.append(row)
        print(row, flush=True)
    path = os.path.join(os.path.dirname(__file__), "..", "paper_final", "scripts", "nd_cost_benchmark.json")
    json.dump(dict(fronts=out, adjacency_scaling=scale), open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
