"""Regional partition of the space-time domain: fixed paper grid or quadtree leaves.

Leaves are half-open rectangles [x0, x1) x [t0, t1); the pool is drawn in the half-open
domain, so every point belongs to exactly one leaf. Points of each leaf are kept in CSR
form (order, start, n) so that uniform sampling inside a leaf is O(1) per draw.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def grid_edges(a, b, n, shift=0.0):
    """Cell edges of [a, b) for an n-cell grid. With 0 < shift < 1 the grid lines move by shift * (b - a) / n, so
    the first cell has width (1 - shift) h and the last shift * h: n + 1 cells (notebook 21: shift = 0.5 gives
    half-width cells at both ends). shift = 0 is the plain uniform grid (exactly as before)."""
    if not shift:
        return np.linspace(a, b, n + 1)
    if not 0.0 < shift < 1.0:
        raise ValueError(f"grid shift must be in [0, 1), got {shift}")
    h = (b - a) / n
    return np.concatenate([[a], a + (np.arange(n) + 1.0 - shift) * h, [b]])


class Grid:
    def __init__(self, lo, hi, nx, nt, pts, connectivity=4, adjacency="unweighted", shift=(0.0, 0.0)):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.pts = np.asarray(pts, float)
        self.connectivity, self.adjacency_mode = connectivity, adjacency
        self.total_area = float(np.prod(self.hi - self.lo))
        xs = grid_edges(self.lo[0], self.hi[0], nx, shift[0])
        ts = grid_edges(self.lo[1], self.hi[1], nt, shift[1])
        nx, nt = len(xs) - 1, len(ts) - 1
        I, J = np.meshgrid(np.arange(nx), np.arange(nt), indexing="ij")
        I, J = I.ravel(), J.ravel()
        self.x0, self.x1, self.t0, self.t1 = xs[I], xs[I + 1], ts[J], ts[J + 1]
        self.depth = np.zeros(len(I), int)
        self.lx, self.lt = np.zeros(len(I), int), np.zeros(len(I), int)   # refinement level along x and along t
        self.splittable = np.ones(len(I), bool)
        self.parent_of = {}          # child rect (x0, x1, t0, t1) -> parent rect, recorded at every split
        if not any(shift):
            ix = np.clip(((self.pts[:, 0] - self.lo[0]) / (self.hi[0] - self.lo[0]) * nx).astype(int), 0, nx - 1)
            it = np.clip(((self.pts[:, 1] - self.lo[1]) / (self.hi[1] - self.lo[1]) * nt).astype(int), 0, nt - 1)
        else:   # half-open cells [e_i, e_{i+1})
            ix = np.clip(np.searchsorted(xs, self.pts[:, 0], side="right") - 1, 0, nx - 1)
            it = np.clip(np.searchsorted(ts, self.pts[:, 1], side="right") - 1, 0, nt - 1)
        self.leaf_of = ix * nt + it
        self._rebuild()

    # ------------------------------------------------------------------ structure
    @property
    def L(self):
        return len(self.x0)

    def _rebuild(self):
        self.n = np.bincount(self.leaf_of, minlength=self.L)
        self.order = np.argsort(self.leaf_of, kind="stable")
        self.start = np.concatenate([[0], np.cumsum(self.n)[:-1]])
        self.area = (self.x1 - self.x0) * (self.t1 - self.t0) / self.total_area
        self.A = self._adjacency()

    def members(self, r):
        return self.order[self.start[r]:self.start[r] + self.n[r]]

    def sample_in(self, leaves, u):
        """Uniform point inside each given leaf; u ~ U[0,1) of the same shape."""
        return self.order[self.start[leaves] + np.minimum((u * self.n[leaves]).astype(int), self.n[leaves] - 1)]

    def _adjacency(self, chunk=512):
        tol = 1e-9 * float(np.max(self.hi - self.lo))
        X0, X1, T0, T1 = self.x0, self.x1, self.t0, self.t1
        rows, cols, vals = [], [], []
        for s in range(0, self.L, chunk):
            r = slice(s, min(s + chunk, self.L))
            xt = (np.abs(X1[r, None] - X0[None]) < tol) | (np.abs(X0[r, None] - X1[None]) < tol)
            tt = (np.abs(T1[r, None] - T0[None]) < tol) | (np.abs(T0[r, None] - T1[None]) < tol)
            xo = np.minimum(X1[r, None], X1[None]) - np.maximum(X0[r, None], X0[None])
            to = np.minimum(T1[r, None], T1[None]) - np.maximum(T0[r, None], T0[None])
            edge_x = xt & (to > tol)      # shared vertical edge (neighbour in x)
            edge_t = tt & (xo > tol)      # shared horizontal edge (neighbour in t)
            w = np.zeros(edge_x.shape)
            w[edge_x] = (to / (T1[r] - T0[r])[:, None])[edge_x]
            w[edge_t] = (xo / (X1[r] - X0[r])[:, None])[edge_t]
            if self.connectivity == 8:
                w[xt & tt & ~edge_x & ~edge_t] = 1.0
            if self.adjacency_mode == "unweighted":
                w = (w > 0).astype(float)
            i, j = np.nonzero(w)
            rows.append(i + s); cols.append(j); vals.append(w[i, j])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.L, self.L))

    # ------------------------------------------------------------------ refinement
    @staticmethod
    def _cuts(a, b, k):
        """Interior cut positions of [a, b) into k equal parts (k = 2 uses the exact midpoint)."""
        return np.array([0.5 * (a + b)]) if k == 2 else a + (b - a) * np.arange(1, k) / k

    def _child_of(self, r, p, kx, kt):
        cx, ct = self._cuts(self.x0[r], self.x1[r], kx), self._cuts(self.t0[r], self.t1[r], kt)
        return (p[:, :1] >= cx[None]).sum(1) * kt + (p[:, 1:] >= ct[None]).sum(1)

    def child_counts(self, r, kx=2, kt=2):
        return np.bincount(self._child_of(r, self.pts[self.members(r)], kx, kt), minlength=kx * kt)

    def split(self, parents, kx=2, kt=2):
        """Splits the given leaves into kx x kt equal children each (default 2 x 2 = quadtree; ablations use
        2x1, 1x2, 3x3). kx, kt are ints or per-parent sequences aligned with `parents` (direction-adaptive
        splitting gives each parent its own shape). Child order is x-major: child (i, j) has index i * kt + j,
        so the quadtree order is (x<,t<), (x<,t>=), (x>=,t<), (x>=,t>=). Children are appended after the
        unsplit leaves, parent by parent in increasing parent index.

        Returns `src`: for every new leaf, the index of the old leaf it comes from
        (itself for unsplit leaves, its parent for children).
        """
        parents = [int(r) for r in parents]
        kxs = np.broadcast_to(np.asarray(kx, int), (len(parents),))
        kts = np.broadcast_to(np.asarray(kt, int), (len(parents),))
        shape = {r: (int(a), int(b)) for r, a, b in zip(parents, kxs, kts)}
        parents = np.asarray(sorted(shape), int)
        keep = np.ones(self.L, bool); keep[parents] = False
        old_idx = np.nonzero(keep)[0]
        new_of_old = -np.ones(self.L, int); new_of_old[old_idx] = np.arange(len(old_idx))
        cx0, cx1, ct0, ct1, cdep, clx, clt, src = [], [], [], [], [], [], [], []
        off = len(old_idx)
        new_leaf_of = new_of_old[self.leaf_of]           # -1 for points of split parents
        for r in parents:
            kxr, ktr = shape[r]
            xe = np.concatenate([[self.x0[r]], self._cuts(self.x0[r], self.x1[r], kxr), [self.x1[r]]])
            te = np.concatenate([[self.t0[r]], self._cuts(self.t0[r], self.t1[r], ktr), [self.t1[r]]])
            prect = self.rect(r)
            for a0, a1 in zip(xe[:-1], xe[1:]):
                for b0, b1 in zip(te[:-1], te[1:]):
                    cx0.append(a0); cx1.append(a1); ct0.append(b0); ct1.append(b1)
                    cdep.append(self.depth[r] + 1); src.append(r)
                    clx.append(self.lx[r] + (kxr > 1)); clt.append(self.lt[r] + (ktr > 1))
                    self.parent_of[(float(a0), float(a1), float(b0), float(b1))] = prect
            m = self.members(r)
            new_leaf_of[m] = off + self._child_of(r, self.pts[m], kxr, ktr)
            off += kxr * ktr
        assert (new_leaf_of >= 0).all()
        self.leaf_of = new_leaf_of
        self.x0 = np.concatenate([self.x0[old_idx], cx0]); self.x1 = np.concatenate([self.x1[old_idx], cx1])
        self.t0 = np.concatenate([self.t0[old_idx], ct0]); self.t1 = np.concatenate([self.t1[old_idx], ct1])
        self.depth = np.concatenate([self.depth[old_idx], cdep]).astype(int)
        self.lx = np.concatenate([self.lx[old_idx], clx]).astype(int)
        self.lt = np.concatenate([self.lt[old_idx], clt]).astype(int)
        self.splittable = np.concatenate([self.splittable[old_idx], np.ones(len(cdep), bool)])
        self._rebuild()
        return np.concatenate([old_idx, np.asarray(src, int)]).astype(int)

    def rect(self, r):
        return (float(self.x0[r]), float(self.x1[r]), float(self.t0[r]), float(self.t1[r]))

    def sibling_groups(self):
        """Complete sibling groups (merge candidates): {parent rect: [leaf indices]}. A group is complete when its
        leaves tile the whole parent, i.e. no child has been split further (works for any kx x kt split)."""
        groups = {}
        for r in np.nonzero(self.depth > 0)[0]:
            groups.setdefault(self.parent_of[self.rect(r)], []).append(int(r))
        tile = lambda k, v: abs(float(((self.x1[v] - self.x0[v]) * (self.t1[v] - self.t0[v])).sum())
                                - (k[1] - k[0]) * (k[3] - k[2])) <= 1e-9 * (k[1] - k[0]) * (k[3] - k[2])
        return {k: v for k, v in groups.items() if tile(k, v)}

    def merge(self, groups):
        """Merges each complete sibling group (any kx x kt shape) back into its parent. Returns (keep, groups) where the new
        leaf order is keep + one parent per group."""
        groups = [sorted(g) for g in groups]
        gone = np.zeros(self.L, bool)
        for g in groups:
            gone[g] = True
        keep = np.nonzero(~gone)[0]
        new_of_old = -np.ones(self.L, int)
        new_of_old[keep] = np.arange(len(keep))
        px0, px1, pt0, pt1, pdep, plx, plt = [], [], [], [], [], [], []
        for k, g in enumerate(groups):
            a0, a1, b0, b1 = self.parent_of[self.rect(g[0])]
            px0.append(a0); px1.append(a1); pt0.append(b0); pt1.append(b1); pdep.append(self.depth[g[0]] - 1)
            plx.append(self.lx[g[0]] - (len(set(self.x0[g])) > 1)); plt.append(self.lt[g[0]] - (len(set(self.t0[g])) > 1))
            new_of_old[g] = len(keep) + k
        self.leaf_of = new_of_old[self.leaf_of]
        self.x0 = np.concatenate([self.x0[keep], px0]); self.x1 = np.concatenate([self.x1[keep], px1])
        self.t0 = np.concatenate([self.t0[keep], pt0]); self.t1 = np.concatenate([self.t1[keep], pt1])
        self.depth = np.concatenate([self.depth[keep], pdep]).astype(int)
        self.lx = np.concatenate([self.lx[keep], plx]).astype(int)
        self.lt = np.concatenate([self.lt[keep], plt]).astype(int)
        self.splittable = np.concatenate([self.splittable[keep], np.ones(len(groups), bool)])
        self._rebuild()
        return keep, groups

    # ------------------------------------------------------------------ persistence
    def state_dict(self):
        po = np.array([list(k) + list(v) for k, v in self.parent_of.items()], float).reshape(-1, 8)
        return dict(x0=self.x0, x1=self.x1, t0=self.t0, t1=self.t1, depth=self.depth, lx=self.lx, lt=self.lt,
                    splittable=self.splittable, leaf_of=self.leaf_of, parent_of=po)

    def load_state_dict(self, s):
        s = dict(s)
        po = np.asarray(s.pop("parent_of", np.zeros((0, 8))), float).reshape(-1, 8)
        self.parent_of = {tuple(map(float, row[:4])): tuple(map(float, row[4:])) for row in po}
        s.setdefault("lx", s["depth"]); s.setdefault("lt", s["depth"])     # pre-0.9 checkpoints: quadtree levels
        for k, v in s.items():
            setattr(self, k, np.asarray(v).copy())
        self._rebuild()
