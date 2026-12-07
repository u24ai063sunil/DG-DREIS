"""Regional partition of a d-dimensional box (notebook 27: (x, y, t), d = 3; the cost benchmark also uses d = 2, 4).

Same conventions as grid.Grid (which stays the 2-D implementation used by every earlier run):
leaves are half-open boxes prod_k [a0_k, a1_k); the points of each leaf are kept in CSR form; `area` is the volume
fraction; `A` is the face-contact adjacency (contact weight = shared face measure / the leaf's own face measure, the
d-dimensional version of grid.Grid's contact weights; "unweighted" gives 0/1 face neighbours, the paper's 4-connectivity
in 2-D). A split halves a leaf along any subset of axes: shape (2, 2, 2) is the octree (2^d - 1 new cells), a shape
with one 2 is a k-d (binary) split (1 new cell).
"""
from __future__ import annotations

import itertools

import numpy as np
import scipy.sparse as sp


class GridND:
    def __init__(self, lo, hi, shape, pts, adjacency="unweighted"):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.d = len(self.lo)
        self.pts = np.asarray(pts, float)
        self.adjacency_mode = adjacency
        self.total_area = float(np.prod(self.hi - self.lo))
        shape = tuple(int(s) for s in shape)
        self.shape0 = shape
        edges = [np.linspace(self.lo[k], self.hi[k], shape[k] + 1) for k in range(self.d)]
        idx = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, self.d)
        self.a0 = np.stack([edges[k][idx[:, k]] for k in range(self.d)], 1)
        self.a1 = np.stack([edges[k][idx[:, k] + 1] for k in range(self.d)], 1)
        L = len(idx)
        self.depth = np.zeros(L, int)
        self.lev = np.zeros((L, self.d), int)       # refinement level per axis
        self.splittable = np.ones(L, bool)
        self.parent_of = {}
        cell = np.stack([np.clip(((self.pts[:, k] - self.lo[k]) / (self.hi[k] - self.lo[k]) * shape[k]).astype(int),
                                 0, shape[k] - 1) for k in range(self.d)], 1)
        self.leaf_of = np.ravel_multi_index(tuple(cell.T), shape)
        self._rebuild()

    # ------------------------------------------------------------------ structure
    @property
    def L(self):
        return len(self.a0)

    def _rebuild(self):
        self.n = np.bincount(self.leaf_of, minlength=self.L)
        self.order = np.argsort(self.leaf_of, kind="stable")
        self.start = np.concatenate([[0], np.cumsum(self.n)[:-1]])
        self.area = np.prod(self.a1 - self.a0, 1) / self.total_area
        self.A = self._adjacency_fast()

    def members(self, r):
        return self.order[self.start[r]:self.start[r] + self.n[r]]

    def sample_in(self, leaves, u):
        return self.order[self.start[leaves] + np.minimum((u * self.n[leaves]).astype(int), self.n[leaves] - 1)]

    def _int_boxes(self):
        """Corners as exact integers on the finest lattice in use: every corner is lo + m * span / (shape0 * 2^lev)."""
        span = self.hi - self.lo
        unit = span / (np.asarray(self.shape0) * 2.0 ** self.lev.max(0))
        return (np.rint((self.a0 - self.lo) / unit).astype(np.int64),
                np.rint((self.a1 - self.lo) / unit).astype(np.int64))

    def _adjacency_fast(self):
        """Face-contact adjacency without the all-pairs test (review of 7 Dec; the O(L^2) version is kept as
        _adjacency for checking, and the two are identical, tested).

        On the integer lattice of _int_boxes every corner of a leaf is a multiple of that leaf's own edge lengths
        (leaves come from halving an initial grid). Leaf u touches leaf b across b's upper face normal to axis k iff
        u's lower k-corner equals b's upper k-corner and, on every other axis m, u0_m lies in (b0_m - e_m, b1_m), where
        e_m is u's edge length. For each size class e of the leaves (few: at most (D+1)^(d-1) per axis), the admissible
        u0_m are the multiples of e_m in that interval, so every candidate corner of b is enumerated and looked up in a
        sorted key table. Cost: about L x (size ratio)^(d-1) lookups instead of L^2 pair tests."""
        L, d = self.L, self.d
        if L == 1:
            return sp.csr_matrix((1, 1))
        I0, I1 = self._int_boxes()
        ext = I1 - I0
        R = int(I1.max()) + 1                                  # radix for packing coordinates into one int64 key
        assert R ** d < 2 ** 62, "lattice too fine for int64 keys"
        def pack(cols):
            k = np.zeros(len(cols[0]), np.int64)
            for c in cols:
                k = k * R + c
            return k
        rows, cols_, vals = [], [], []
        for k in range(d):
            others = [m for m in range(d) if m != k]
            classes, cls_of = np.unique(ext[:, others], axis=0, return_inverse=True)
            cls_of = cls_of.ravel()
            for ci, e in enumerate(classes):
                us = np.nonzero(cls_of == ci)[0]
                ukey = pack([I0[us, k]] + [I0[us, m] for m in others])
                o = np.argsort(ukey); ukey, us = ukey[o], us[o]
                start = [(I0[:, m] // e[t]) * e[t] for t, m in enumerate(others)]
                cnt = [np.maximum(-(-(I1[:, m] - start[t]) // e[t]), 1) for t, m in enumerate(others)]
                n = np.prod(np.stack(cnt, 1), 1)
                tot = int(n.sum())
                b = np.repeat(np.arange(L), n)
                rank = np.arange(tot) - np.repeat(np.cumsum(n) - n, n)
                qcols = [I1[b, k]]
                for t, m in enumerate(others):
                    c = cnt[t][b]
                    qcols.append(start[t][b] + (rank % c) * e[t])
                    rank = rank // c
                q = pack(qcols)
                pos = np.minimum(np.searchsorted(ukey, q), len(ukey) - 1)
                hit = ukey[pos] == q
                b, u = b[hit], us[pos[hit]]
                ov = (np.minimum(I1[b][:, others], I1[u][:, others]) - np.maximum(I0[b][:, others], I0[u][:, others]))
                ok = (ov > 0).all(1)
                b, u, ov = b[ok], u[ok], ov[ok].astype(float)
                rows += [b, u]; cols_ += [u, b]
                vals += [np.prod(ov / ext[b][:, others], 1), np.prod(ov / ext[u][:, others], 1)]
        r, c, v = np.concatenate(rows), np.concatenate(cols_), np.concatenate(vals)
        if self.adjacency_mode == "unweighted":
            v = np.ones_like(v)
        return sp.csr_matrix((v, (r, c)), shape=(L, L))

    def _adjacency(self, chunk=256):
        """Reference all-pairs O(L^2) face-contact adjacency (the notebook 27 implementation)."""
        tol = 1e-9 * float(np.max(self.hi - self.lo))
        A0, A1, d = self.a0, self.a1, self.d
        rows, cols, vals = [], [], []
        for s in range(0, self.L, chunk):
            r = slice(s, min(s + chunk, self.L))
            touch = (np.abs(A1[r, None, :] - A0[None]) < tol) | (np.abs(A0[r, None, :] - A1[None]) < tol)   # (c, L, d)
            ov = np.minimum(A1[r, None, :], A1[None]) - np.maximum(A0[r, None, :], A0[None])               # (c, L, d)
            pos = ov > tol
            w = np.zeros(touch.shape[:2])
            own = A1[r] - A0[r]                                                                              # (c, d)
            for k in range(d):
                others = [j for j in range(d) if j != k]
                face = touch[:, :, k] & pos[:, :, others].all(-1)
                frac = np.prod(np.where(pos[:, :, others], ov[:, :, others], 0.0) / own[:, None, others], -1)
                w[face] = frac[face]
            if self.adjacency_mode == "unweighted":
                w = (w > 0).astype(float)
            i, j = np.nonzero(w)
            rows.append(i + s); cols.append(j); vals.append(w[i, j])
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(self.L, self.L))

    # ------------------------------------------------------------------ refinement
    def _child_of(self, r, p, shape):
        """Child index (row-major over the axes) of points p inside leaf r for a split of the given shape."""
        c = np.zeros(len(p), int)
        for k, s in enumerate(shape):
            mid = 0.5 * (self.a0[r, k] + self.a1[r, k])
            c = c * s + ((p[:, k] >= mid).astype(int) if s == 2 else 0)
        return c

    def child_counts(self, r, shape):
        return np.bincount(self._child_of(r, self.pts[self.members(r)], shape), minlength=int(np.prod(shape)))

    def key(self, r):
        return tuple(map(float, self.a0[r])) + tuple(map(float, self.a1[r]))

    def split(self, parents, shapes):
        """Halves each parent along the axes where its shape has a 2. Children are appended after the unsplit leaves,
        parent by parent in increasing parent index. Returns src (old leaf index of every new leaf)."""
        shp = {int(r): tuple(int(v) for v in s) for r, s in zip(parents, shapes)}
        parents = np.asarray(sorted(shp), int)
        keep = np.ones(self.L, bool); keep[parents] = False
        old_idx = np.nonzero(keep)[0]
        new_of_old = -np.ones(self.L, int); new_of_old[old_idx] = np.arange(len(old_idx))
        new_leaf_of = new_of_old[self.leaf_of]
        c0, c1, cdep, clev, src = [], [], [], [], []
        off = len(old_idx)
        for r in parents:
            s = shp[r]
            mid = 0.5 * (self.a0[r] + self.a1[r])
            pk = self.key(r)
            for combo in itertools.product(*[range(v) for v in s]):
                lo = np.where([v == 2 and b == 1 for v, b in zip(s, combo)], mid, self.a0[r])
                hi = np.where([v == 2 and b == 0 for v, b in zip(s, combo)], mid, self.a1[r])
                c0.append(lo); c1.append(hi); cdep.append(self.depth[r] + 1); src.append(r)
                clev.append(self.lev[r] + (np.asarray(s) > 1))
                self.parent_of[tuple(map(float, lo)) + tuple(map(float, hi))] = pk
            m = self.members(r)
            new_leaf_of[m] = off + self._child_of(r, self.pts[m], s)
            off += int(np.prod(s))
        assert (new_leaf_of >= 0).all()
        self.leaf_of = new_leaf_of
        self.a0 = np.concatenate([self.a0[old_idx], np.reshape(c0, (-1, self.d))])
        self.a1 = np.concatenate([self.a1[old_idx], np.reshape(c1, (-1, self.d))])
        self.depth = np.concatenate([self.depth[old_idx], cdep]).astype(int)
        self.lev = np.concatenate([self.lev[old_idx], np.reshape(clev, (-1, self.d))]).astype(int)
        self.splittable = np.concatenate([self.splittable[old_idx], np.ones(len(cdep), bool)])
        self._rebuild()
        return np.concatenate([old_idx, np.asarray(src, int)]).astype(int)

    def sibling_groups(self):
        groups = {}
        for r in np.nonzero(self.depth > 0)[0]:
            groups.setdefault(self.parent_of[self.key(r)], []).append(int(r))
        d = self.d
        vol = lambda k: float(np.prod(np.asarray(k[d:]) - np.asarray(k[:d])))
        return {k: v for k, v in groups.items()
                if abs(float(np.prod(self.a1[v] - self.a0[v], 1).sum()) - vol(k)) <= 1e-9 * vol(k)}

    def merge(self, groups):
        groups = [sorted(g) for g in groups]
        gone = np.zeros(self.L, bool)
        for g in groups:
            gone[g] = True
        keep = np.nonzero(~gone)[0]
        new_of_old = -np.ones(self.L, int); new_of_old[keep] = np.arange(len(keep))
        p0, p1, pdep, plev = [], [], [], []
        d = self.d
        for k, g in enumerate(groups):
            pk = self.parent_of[self.key(g[0])]
            p0.append(pk[:d]); p1.append(pk[d:]); pdep.append(self.depth[g[0]] - 1)
            plev.append(self.lev[g[0]] - np.array([len(set(self.a0[g, j])) > 1 for j in range(d)], int))
            new_of_old[g] = len(keep) + k
        self.leaf_of = new_of_old[self.leaf_of]
        self.a0 = np.concatenate([self.a0[keep], np.reshape(p0, (-1, d))])
        self.a1 = np.concatenate([self.a1[keep], np.reshape(p1, (-1, d))])
        self.depth = np.concatenate([self.depth[keep], pdep]).astype(int)
        self.lev = np.concatenate([self.lev[keep], np.reshape(plev, (-1, d))]).astype(int)
        self.splittable = np.concatenate([self.splittable[keep], np.ones(len(groups), bool)])
        self._rebuild()
        return keep, groups

    # ------------------------------------------------------------------ persistence
    def state_dict(self):
        po = np.array([list(k) + list(v) for k, v in self.parent_of.items()], float).reshape(-1, 4 * self.d)
        return dict(a0=self.a0, a1=self.a1, depth=self.depth, lev=self.lev, splittable=self.splittable,
                    leaf_of=self.leaf_of, parent_of=po)

    def load_state_dict(self, s):
        s = dict(s)
        po = np.asarray(s.pop("parent_of"), float).reshape(-1, 4 * self.d)
        self.parent_of = {tuple(map(float, row[:2 * self.d])): tuple(map(float, row[2 * self.d:])) for row in po}
        for k, v in s.items():
            setattr(self, k, np.asarray(v).copy())
        self._rebuild()
