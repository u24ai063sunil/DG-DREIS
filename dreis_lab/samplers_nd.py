"""Regional sampler on a d-dimensional GridND (notebook 27). Energy refresh, neighbour fallback, Eq. 5 and the
importance-weighted batch are inherited unchanged from samplers.RegionalSampler (they only use L, A, area, n and
sample_in); only the grid decision and the direction statistics are rewritten for d axes.

split_dir = "quad": every split halves all d axes (the octree in 3-D, 2^d - 1 new cells).
split_dir = "adaptive": the direction-adaptive rule of notebook 12 for d axes: halve along every axis whose
between-strip variance of the probe scores is >= dir_rho times the largest (a k-d split when one axis dominates).
The heterogeneity gate and benefit ranking are not supported here."""
from __future__ import annotations

import math

import numpy as np

from .samplers import RegionalSampler


class RegionalSamplerND(RegionalSampler):
    name = "regional_nd"

    def __init__(self, cfg, grid, seed):
        assert cfg.split_gate != "hetero" and cfg.split_rank != "benefit", "not supported on GridND"
        self.d = grid.d
        super().__init__(cfg, grid, seed)
        self.n_axes_split = np.zeros(grid.d + 1, int)    # histogram of the number of axes halved per split

    def _reset_dir(self):
        if self.track:
            nb = self.cfg.dir_bins
            self.acc_s = np.zeros((self.grid.L, self.d, nb))
            self.acc_n = np.zeros((self.grid.L, self.d, nb))
            self.acc_q = None

    def _accumulate(self, idx, reg, score):
        g, nb, d = self.grid, self.cfg.dir_bins, self.d
        p = g.pts[idx]
        size = g.L * d * nb
        for k in range(d):
            b = np.clip(((p[:, k] - g.a0[reg, k]) / (g.a1[reg, k] - g.a0[reg, k]) * nb).astype(int), 0, nb - 1)
            flat = (reg * d + k) * nb + b
            self.acc_s += np.bincount(flat, weights=score, minlength=size).reshape(g.L, d, nb)
            self.acc_n += np.bincount(flat, minlength=size).reshape(g.L, d, nb)

    def split_shape(self, r):
        c, g = self.cfg, self.grid
        room = g.lev[r] < c.D_max
        if not self.adaptive:
            return tuple(2 if ok else 1 for ok in room)
        n, s = self.acc_n[r], self.acc_s[r]
        tot = n[0].sum()
        if tot < c.dir_min:
            V = np.zeros(self.d)
        else:
            mu = s[0].sum() / tot
            V = (n * (s / np.maximum(n, 1) - mu) ** 2).sum(1) / tot
        use = V >= c.dir_rho * V.max()
        return tuple(2 if u and ok else 1 for u, ok in zip(use, room))

    def grid_event(self, step):
        c = self.cfg
        if not c.dynamic or step % c.K_G != 0 or math.isinf(c.theta_split):
            return {}
        if step < c.k_warm:
            self._reset_dir()
            return {}
        w = self.mass_w()
        S = self.E / ((w * self.E).sum() + c.eps)
        hot = S > c.theta_split
        self.pi = np.where(hot, self.pi + 1, 0)
        g = self.grid
        room = (g.lev < c.D_max).any(1)
        elig = np.nonzero(hot & (self.pi >= c.P_split) & room & g.splittable)[0]
        chosen, shapes, L = [], [], g.L
        for r in elig[np.argsort(-S[elig], kind="stable")]:
            shp = self.split_shape(r)
            k = int(np.prod(shp))
            if k == 1:
                continue
            if L + k - 1 > self.L_max:
                break
            if g.child_counts(r, shp).min() < c.n_child:
                g.splittable[r] = False
                continue
            chosen.append(int(r)); shapes.append(shp)
            L += k - 1
        if chosen:
            old_area, old_n = g.area.copy(), g.n.copy()
            src = g.split(chosen, shapes)
            child = np.arange(g.L) >= g.L - sum(int(np.prod(s)) for s in shapes)
            ratio = np.ones(g.L)
            if c.split_mass == "count":
                ratio[child] = g.n[child] / old_n[src[child]]
            else:
                ratio[child] = g.area[child] / old_area[src[child]]
            self.E = self.E[src]
            self.age = self.age[src]
            self.p = self.p[src] * ratio
            self.p /= self.p.sum()
            self.pi = np.where(child, 0, self.pi[src])
            self.pim = np.where(child, 0, self.pim[src])
            self.psim = np.where(child, -c.P_merge, self.psim[src])
            self.cool = np.where(child, 0, self.cool[src])
            self.counts = np.zeros(g.L)
            self.n_splits += len(chosen)
            for s in shapes:
                self.n_axes_split[sum(v > 1 for v in s)] += 1
        n_merge = self._merge_phase() if c.merge else 0
        if self.track:
            self._reset_dir()
        return {"n_split": len(chosen), "n_merge": n_merge}

    def diagnostics(self):
        g, p = self.grid, self.p
        top = np.argsort(-self.E)[: max(1, int(math.ceil(0.1 * g.L)))]
        self.counts = np.zeros(g.L)
        out = dict(leaf_count=g.L, max_depth=int(g.depth.max()), split_total=self.n_splits, merge_total=self.n_merges,
                   refined_area_frac=float(g.area[g.depth > 0].sum()), mass_refined=float(p[g.depth > 0].sum()),
                   entropy_p=float(-(p * np.log(p + 1e-300)).sum()), top10_share=float(p[top].sum()),
                   mean_E=float(self.E.mean()), max_E=float(self.E.max()),
                   age_median=float(np.median(self.age)), age_gt10=float((self.age > 10).mean()))
        for k in range(1, self.d + 1):
            out[f"split_axes{k}"] = int(self.n_axes_split[k])
        out.update({f"max_lev{k}": int(g.lev[:, k].max()) for k in range(self.d)})
        return out

    def snapshot(self):
        g = self.grid
        return dict(a0=g.a0, a1=g.a1, depth=g.depth, lev=g.lev, n=g.n, E=self.E, p=self.p)

    def state_dict(self):
        s = super().state_dict()
        s["n_axes_split"] = self.n_axes_split
        return s

    def load_state_dict(self, s):
        super().load_state_dict(s)
        self.n_axes_split = np.asarray(s["n_axes_split"], int).copy()
