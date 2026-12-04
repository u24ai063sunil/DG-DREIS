"""Collocation samplers: uniform, and the regional DREIS / DG-DREIS sampler.

RegionalSampler implements blocks A (energy refresh), B (grid decision) and C (sampling)
of docs/ARCHITECTURE.md. The paper's method and ours differ only through the switches
`weighting`, `adjacency`, `split_mass`, `dynamic`, `s_kappa`.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp

from .grid import Grid


def _rngs(seed: int, n: int):
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


class UniformSampler:
    name = "uniform"

    def __init__(self, cfg, n_pool, seed):
        self.cfg, self.N = cfg, n_pool
        (self.rng,) = _rngs(seed, 1)

    def refresh(self, step, residual_fn):
        return 0

    def grid_event(self, step):
        return {}

    def sample(self, B, step):
        return self.rng.integers(0, self.N, B), np.ones(B)

    def diagnostics(self):
        return {}

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, s):
        self.rng.bit_generator.state = s["rng"]


def hammersley(n, lo, hi):
    """2-D Hammersley set of n points in the box [lo, hi): (i / n, van der Corput base 2 of i)."""
    i = np.arange(n)
    vdc, f, k = np.zeros(n), 0.5, i.copy()
    while np.any(k):
        vdc += f * (k & 1)
        k >>= 1
        f *= 0.5
    u = np.stack([(i + 0.5) / n, vdc], 1)
    return np.asarray(lo) + u * (np.asarray(hi) - np.asarray(lo))


class QMCSampler:
    """Notebook 22 baseline: quasi-random points fixed for the whole run (Wu et al. 2023, Sec. 2.2.1: "we specify the
    residual points at the beginning of training and never change them"). The trainer replaces the pool by the
    Hammersley set of batch_size points; every step uses all of them with a plain mean."""
    name = "qmc"

    def __init__(self, cfg, n_pool, seed):
        self.cfg, self.N = cfg, n_pool

    def refresh(self, step, residual_fn):
        return 0

    def grid_event(self, step):
        return {}

    def sample(self, B, step):
        return np.arange(self.N), np.ones(self.N)

    def diagnostics(self):
        return {}

    def state_dict(self):
        return {}

    def load_state_dict(self, s):
        pass


class RADSampler:
    """Notebook 22 baseline: residual-based adaptive distribution (Wu et al. 2023, Eq. 2, Algorithm 2).
    Every rad_every steps the residual eps = |r| is evaluated on the whole pool (the dense set S0) and a new set of
    batch_size points is drawn from p ∝ eps^k / mean(eps^k) + c (defaults k = c = 1, the paper's recommended and
    Burgers setting; 2,000 steps between resamplings as in its Burgers runs). The set starts uniform; every step
    trains on the whole set with a plain mean (no importance weights).
    rad_stream (nb 22b): the density is kept and a fresh batch of batch_size points is drawn from it every step (with
    replacement), as every other sampler here does; with rad_every = 100 its probe cost (~1,300 per step) matches
    DREIS's 1,500."""
    name = "rad"

    def __init__(self, cfg, n_pool, seed):
        self.cfg, self.N = cfg, n_pool
        (self.rng,) = _rngs(seed, 1)
        self.idx = self.rng.choice(n_pool, size=cfg.batch_size, replace=False)
        self.n_resample = 0
        self.cdf = None                            # rad_stream: cumulative RAD density over the pool (None = uniform)

    def refresh(self, step, residual_fn):
        c = self.cfg
        if step == 0 or step % c.rad_every != 0:
            return 0
        eps = np.concatenate([np.sqrt(np.maximum(residual_fn(np.arange(s, min(s + c.rad_chunk, self.N)))[0], 0.0))
                              for s in range(0, self.N, c.rad_chunk)])
        ek = eps ** c.rad_k
        p = ek / max(ek.mean(), 1e-300) + c.rad_c
        if c.rad_stream:                           # nb 22b: keep the density; sample() draws a fresh batch from it
            self.cdf = np.cumsum(p / p.sum())
        else:
            self.idx = self.rng.choice(self.N, size=c.batch_size, replace=False, p=p / p.sum())
        self.n_resample += 1
        return self.N

    def grid_event(self, step):
        return {}

    def sample(self, B, step):
        if self.cfg.rad_stream:                    # fresh i.i.d. batch every step, uniform until the first density
            if self.cdf is None:
                idx = self.rng.integers(0, self.N, size=B)
            else:
                idx = np.minimum(np.searchsorted(self.cdf, self.rng.random(B) * self.cdf[-1], side="right"), self.N - 1)
            return idx, np.ones(B)
        return self.idx, np.ones(len(self.idx))

    def diagnostics(self):
        return {"rad_resamples": self.n_resample}

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state, "idx": self.idx, "n": self.n_resample, "cdf": self.cdf}

    def load_state_dict(self, s):
        self.rng.bit_generator.state = s["rng"]
        self.idx, self.n_resample = np.asarray(s["idx"]), s["n"]
        self.cdf = None if s.get("cdf") is None else np.asarray(s["cdf"])


class HAdaptiveSampler:
    """Notebook 24 baseline: h-adaptive collocation (Trynda et al. 2025, J. Comput. Sci. 91, 102684; transcribed from
    docs/paper/trynda2025.pdf, Listings 1-3, Sec. 4.2 and 8).

    * Listing 1: the first population is uniform; the network is trained on it for bh_every steps ("1000 epochs per
      iteration"), then the densities are adapted and a new population is drawn.
    * Listing 2: every adaptation restarts from the coarse mesh T_coarse (here the starting grid) and repeatedly
      breaks every element whose size-normalised residual exceeds threshold1 = bh_tol (1e-3 in 2-D), until none does
      or the dense mesh T_dense (depth D_max) is reached. Elements are broken at the midpoint (2 x 2). There is no
      other coarsening: the next adaptation starts again from T_coarse.
    * Element density d_e = ||r||_{2,e} / m_e, so the roulette probability d_e m_e = ||r||_{2,e} = sqrt(m_e mean_e r^2)
      (Listing 3, statement 7); points are uniform inside the element. Loss: plain sum over the population (here a
      mean: the same up to a constant). No importance weights.
    * The residual is evaluated on the whole pool at each adaptation (the paper integrates it per element with the
      trapezoidal rule); our pool has ~57 points per element of the finest mesh.
    Departures, all shared with every method in our protocol: initial/boundary points stay uniform (the paper also
    adapts boundary densities); fixed training budget instead of stopping at a tolerance; Adam with our schedule.
    bh_stream (nb 24 BHs) keeps the density but draws a fresh batch every step, as nb 22b did for RAD."""
    name = "hadaptive"

    def __init__(self, cfg, grid: Grid, seed):
        self.cfg, self.g = cfg, grid
        (self.rng,) = _rngs(seed, 1)
        self.coarse = grid.state_dict()
        self.rho = np.full(grid.L, 1.0 / grid.L)        # uniform first population (coarse grid is uniform)
        self.idx = self._draw(cfg.batch_size)
        self.n_adapt, self.last = 0, {}

    def _draw(self, B):
        r = np.minimum(np.searchsorted(np.cumsum(self.rho), self.rng.random(B) * self.rho.sum(), side="right"),
                       self.g.L - 1)
        return self.g.sample_in(r, self.rng.random(B))

    def _indicator(self, r2):
        g = self.g
        ms = np.bincount(g.leaf_of, r2, minlength=g.L) / np.maximum(g.n, 1)
        return ms, (ms if self.cfg.bh_indicator == "ms" else np.sqrt(ms))

    def refresh(self, step, residual_fn):
        c, g = self.cfg, self.g
        if step == 0 or step % c.bh_every != 0:
            return 0
        N = len(g.leaf_of)
        r2 = np.concatenate([np.maximum(residual_fn(np.arange(s, min(s + c.rad_chunk, N)))[0], 0.0)
                             for s in range(0, N, c.rad_chunk)])
        g.load_state_dict(self.coarse)                  # Listing 2, statement 2: T = T_coarse
        cap = c.bh_max_cells or np.inf
        a, b = (2, 2) if c.bh_split == "quad" else (None, None)
        span = g.hi - g.lo
        rounds = 0
        while True:
            ms, ind = self._indicator(r2)
            hot = np.nonzero(ind > c.bh_tol)[0]
            parents, kx, kt = [], [], []
            for r in hot[np.argsort(-ind[hot], kind="stable")]:
                if a is None:
                    lx = (g.x1[r] - g.x0[r]) / span[0] >= (g.t1[r] - g.t0[r]) / span[1]
                    sx, st = (2, 1) if lx else (1, 2)
                else:
                    sx, st = a, b
                if max(g.lx[r] + (sx > 1), g.lt[r] + (st > 1)) > c.D_max:       # T_dense reached
                    continue
                if g.L + sum(x * y - 1 for x, y in zip(kx, kt)) + sx * st - 1 > cap:
                    continue
                if g.child_counts(r, sx, st).min() < c.n_child:
                    continue
                parents.append(int(r)); kx.append(sx); kt.append(st)
            if not parents:
                break
            g.split(parents, kx, kt)
            rounds += 1
        ms, ind = self._indicator(r2)
        rho = np.sqrt(g.area * ms)                       # ||r||_{2,e} up to the constant |Omega|^(1/2)
        self.rho = rho / rho.sum() if rho.sum() > 0 else np.full(g.L, 1.0 / g.L)
        if not c.bh_stream:
            self.idx = self._draw(c.batch_size)          # Listing 1: sample a new population
        self.n_adapt += 1
        self.last = {"bh_rounds": rounds, "bh_above_tol": int((ind > c.bh_tol).sum()),
                     "bh_max_ind": float(ind.max()), "bh_max_depth": int(max(g.lx.max(), g.lt.max()))}
        return N

    def grid_event(self, step):
        return {}

    def sample(self, B, step):
        idx = self._draw(B) if self.cfg.bh_stream else self.idx
        return idx, np.ones(len(idx))

    def diagnostics(self):
        return {"leaf_count": int(self.g.L), "bh_adapts": self.n_adapt, **self.last}

    def snapshot(self):
        return {**self.g.state_dict(), "p": self.rho}

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state, "rho": self.rho, "idx": self.idx, "grid": self.g.state_dict(),
                "n": self.n_adapt, "last": self.last}

    def load_state_dict(self, s):
        self.rng.bit_generator.state = s["rng"]
        self.g.load_state_dict(s["grid"])
        self.rho, self.idx = np.asarray(s["rho"]), np.asarray(s["idx"])
        self.n_adapt, self.last = s["n"], dict(s.get("last", {}))


class RegionalSampler:
    name = "regional"

    def __init__(self, cfg, grid: Grid, seed):
        self.cfg, self.grid = cfg, grid
        self.N = len(grid.pts)
        assert (grid.n > 0).all(), "empty cell in initial grid: increase n_pool"
        self.rng_select, self.rng_probe, self.rng_batch = _rngs(seed, 3)
        self.R0 = grid.L
        self.L_max = int(math.floor(cfg.L_max_factor * self.R0))
        self.E = np.ones(grid.L)
        self.p = self.mass_w()
        self.pi = np.zeros(grid.L, int)
        self.pim = np.zeros(grid.L, int)          # merge persistence
        self.counts = np.zeros(grid.L)
        self.n_splits = 0
        self.n_merges = 0
        self.reuse_idx = np.zeros(0, int)
        self.adaptive = cfg.split_dir == "adaptive"
        self.gate = cfg.split_gate == "hetero"
        self.track = self.adaptive or self.gate    # per-leaf probe-strip statistics are collected
        self.benefit = cfg.split_rank == "benefit"  # nb 23: per-quadrant sums of f^2 (f = r^2) between grid events
        self.age = np.zeros(grid.L)                # steps since each leaf was last probed (staleness bonus, nb 23)
        self.n_stale = 0                           # stale leaves probed through the bonus
        self.progress = cfg.energy_mode == "progress"
        self.n_shape = np.zeros(3, int)            # adaptive splits chosen: x only, t only, both
        self.n_blocked = 0                         # hot leaves not split by the heterogeneity gate
        self.n_sim_merges = 0                      # merges of similar (not cold) sibling families
        self.psim = np.zeros(grid.L, int)          # persistence of "my sibling family is similar"
        self.cool = np.zeros(grid.L, int)          # grid events left before a similarity-merged leaf may split
        self.E_slow = np.ones(grid.L) if self.progress else None
        self.gradnorm = cfg.energy_mode == "gradnorm"
        self.Gam = np.ones(grid.L) if self.gradnorm else None   # gradient energy (sampling only; splits still use E)
        self.n_refresh = 0
        self._reset_dir()
        self._reset_ben()

    # ------------------------------------------------------------------ helpers
    def mass_w(self):
        if self.cfg.weighting == "area":
            return self.grid.area / self.grid.area.sum()
        return np.full(self.grid.L, 1.0 / self.grid.L)

    def tau(self, step):
        c = self.cfg
        return c.tau_max * min(1.0, step / c.tau_warmup) if c.tau_warmup > 0 else c.tau_max

    # ------------------------------------------------------------------ A. energy refresh
    def select_regions(self):
        c, L = self.cfg, self.grid.L
        sigma = (1 - c.xi) * self.p + c.xi * self.mass_w()
        k = min(c.B_R, L)
        keys = np.log(np.maximum(sigma, 1e-300)) + self.rng_select.gumbel(size=L)   # Gumbel-top-k
        if c.stale_age > 0:   # nb 23 staleness bonus: the oldest leaves unprobed for >= stale_age steps go first
            stale = np.nonzero(self.age >= c.stale_age)[0]
            ks = min(len(stale), int(c.stale_frac * k))
            if ks > 0:
                old = stale[np.lexsort((-keys[stale], -self.age[stale]))[:ks]]
                keys[old] = np.inf
                self.n_stale += ks
        return np.sort(np.argpartition(-keys, k - 1)[:k])

    def allocate(self, S):
        base = min(self.cfg.min_probe, self.cfg.B_P // max(1, len(S)))
        budget = self.cfg.B_P - base * len(S)
        g = self.p[S] * np.sqrt(self.grid.n[S])
        raw = budget * g / g.sum()
        m = np.floor(raw).astype(int)
        rem = budget - m.sum()
        if rem > 0:
            m[np.argsort(-(raw - m))[:rem]] += 1
        return m + base

    def refresh(self, step, residual_fn, grad_fn=None):
        """One DREIS refresh. residual_fn(idx) -> (rho2, curv2 or None) as numpy arrays. grad_fn(idx) -> estimated
        loss-gradient norms at the probes (energy_mode="gradnorm" only, every gn_every-th refresh)."""
        c = self.cfg
        S = self.select_regions()
        m = self.allocate(S)
        S, m = S[m > 0], m[m > 0]
        reg = np.repeat(S, m)
        idx = self.grid.sample_in(reg, self.rng_probe.random(len(reg)))
        rho2, curv2 = residual_fn(idx)
        score = np.log1p(rho2)
        if c.lambda_c > 0 and curv2 is not None:
            score = score + c.lambda_c * np.log1p(curv2)
        pos = np.repeat(np.arange(len(S)), m)
        Ehat = np.maximum(np.bincount(pos, weights=score, minlength=len(S)) / m, c.E_min)
        if self.gradnorm and grad_fn is not None and self.n_refresh % c.gn_every == 0:
            G = grad_fn(idx)
            gs = np.log1p(G / max(G.mean(), 1e-30))
            Ghat = np.maximum(np.bincount(pos, weights=gs, minlength=len(S)) / m, c.E_min)
            self.Gam = self._ema_fallback(self.Gam, S, Ghat)
        self.n_refresh += 1
        self.age += c.K
        self.age[S] = 0
        self.update(S, Ehat)
        if self.track:
            self._accumulate(idx, reg, score)
        if self.benefit:
            self._accumulate_ben(idx, reg, rho2)
        if c.reuse_frac > 0:   # keep the highest-residual probe points for the next batch
            k = int(round(c.reuse_frac * c.batch_size))
            ranked = idx[np.argsort(-rho2, kind="stable")]
            _, first = np.unique(ranked, return_index=True)      # drop duplicate probe points, keep best rank
            self.reuse_idx = ranked[np.sort(first)][:k]
        return len(idx)

    def _ema_fallback(self, field, S, obs):
        """Eq. 4 for an arbitrary per-leaf field: probed leaves move toward their observation, the others toward the
        (contact-weighted) mean of their neighbours."""
        A = self.grid.A
        deg = np.asarray(A.sum(axis=1)).ravel()
        tgt = np.where(deg > 0, (A @ field) / np.maximum(deg, 1e-300), field)
        tgt[S] = obs
        return self.cfg.beta_E * field + (1 - self.cfg.beta_E) * tgt

    def update(self, S, Ehat):
        """Eq. 4 with (contact-weighted) neighbour fallback, then C6-C8 / Eq. 5."""
        c, A = self.cfg, self.grid.A
        deg = np.asarray(A.sum(axis=1)).ravel()
        nbr = np.where(deg > 0, (A @ self.E) / np.maximum(deg, 1e-300), self.E)
        tgt = nbr
        tgt[S] = Ehat
        self.E = c.beta_E * self.E + (1 - c.beta_E) * tgt
        w = self.mass_w()
        if self.progress:
            self.E_slow = c.lp_beta * self.E_slow + (1 - c.lp_beta) * self.E
            pt = w * (self.progress_score(w) + c.eps) ** c.alpha
        elif self.gradnorm:
            pt = w * (self.Gam + c.eps) ** c.alpha
        else:
            pt = w * (self.E + c.eps) ** c.alpha
        pt /= pt.sum()
        dens = pt / w
        shift = self.E.min() if c.s_kappa > 0 else self.E.max()
        g = np.exp(-c.s_kappa * c.kappa * (self.E - shift))   # W_rr' ∝ c_rr' exp(-s κ E_r')
        M = A + sp.identity(self.grid.L, format="csr")
        pb = w * (M @ (g * dens)) / (M @ g)
        pb /= pb.sum()
        p = (1 - c.eta) * (c.beta_p * self.p + (1 - c.beta_p) * ((1 - c.gamma) * pt + c.gamma * pb)) + c.eta * w
        self.p = p / p.sum()

    # ------------------------------------------------------------------ B. grid decision
    def grid_event(self, step):
        c = self.cfg
        if not c.dynamic or step % c.K_G != 0 or math.isinf(c.theta_split):
            return {}
        if step < c.k_warm:
            self._reset_dir()
            self._reset_ben()
            return {}
        w = self.mass_w()
        S = self.E / ((w * self.E).sum() + c.eps)
        hot = S > c.theta_split
        self.pi = np.where(hot, self.pi + 1, 0)
        g = self.grid
        per_axis = self.adaptive or self.benefit
        room = ((g.lx < c.D_max) | (g.lt < c.D_max)) if per_axis else (g.depth < c.D_max)
        if c.merge_cooldown:
            room = room & (self.cool <= 0)
            self.cool = np.maximum(self.cool - 1, 0)
        elig = np.nonzero(hot & (self.pi >= c.P_split) & room & g.splittable)[0]
        chosen, kxs, kts, L = [], [], [], g.L
        if self.benefit:   # nb 23: same number of added cells as the hot rule, chosen by benefit per added cell
            budget = min(3 * len(elig), max(self.L_max - g.L, 0))
            chosen, kxs, kts = self._benefit_choice(room & g.splittable, budget)
            L += int(np.dot(kxs, kts)) - len(chosen) if chosen else 0
            elig = np.zeros(0, int)
        for r in elig[np.argsort(-S[elig], kind="stable")]:
            if self.gate and not self.heterogeneous(r):
                self.n_blocked += 1
                continue
            kx, kt = self.split_shape(r) if self.adaptive else (c.split_kx, c.split_kt)
            if kx * kt == 1:                       # the informative direction is already at full depth
                continue
            if L + kx * kt - 1 > self.L_max:
                break
            if g.child_counts(r, kx, kt).min() < c.n_child:
                g.splittable[r] = False
                continue
            chosen.append(r); kxs.append(kx); kts.append(kt)
            L += kx * kt - 1
        if chosen:
            old_area, old_n = g.area.copy(), g.n.copy()
            src = g.split(chosen, kxs, kts)
            child = np.arange(g.L) >= g.L - int(np.dot(kxs, kts))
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
            self.psim = np.where(child, -c.P_merge, self.psim[src])   # grace period before a new family can merge
            self.cool = np.where(child, 0, self.cool[src])
            if self.progress:
                self.E_slow = self.E_slow[src]
            if self.gradnorm:
                self.Gam = self.Gam[src]
            self.counts = np.zeros(g.L)
            self.n_splits += len(chosen)
            if self.adaptive or self.benefit:
                for kx, kt in zip(kxs, kts):
                    self.n_shape[0 if kt == 1 else 1 if kx == 1 else 2] += 1
        n_merge = self._merge_phase() if c.merge else 0
        if self.track:
            self._reset_dir()
        self._reset_ben()
        return {"n_split": len(chosen), "n_merge": n_merge}

    # ------------------------------------------------------------------ benefit-ranked splitting ([OURS], nb 23)
    def _reset_ben(self):
        """Per-leaf sums of f^2 (f = r^2) and probe counts in each quadrant, q = 2 * (upper t half) + (right x half)."""
        if self.benefit:
            self.ben_s = np.zeros((self.grid.L, 4))
            self.ben_n = np.zeros((self.grid.L, 4))

    def _accumulate_ben(self, idx, reg, rho2):
        g = self.grid
        p = g.pts[idx]
        q = ((p[:, 0] >= 0.5 * (g.x0[reg] + g.x1[reg])).astype(int)
             + 2 * (p[:, 1] >= 0.5 * (g.t0[reg] + g.t1[reg])).astype(int))
        flat = reg * 4 + q
        self.ben_s += np.bincount(flat, weights=rho2 * rho2, minlength=g.L * 4).reshape(g.L, 4)
        self.ben_n += np.bincount(flat, minlength=g.L * 4).reshape(g.L, 4)

    def split_benefits(self):
        """Estimated benefit of each split shape per leaf, from the probes since the last grid event (MISER-style:
        a split lowers sum_c A_c sqrt(mean_c f^2), the variance proxy of the loss estimate under the best per-leaf
        density). Returns (B_x, B_t, B_xt) per leaf, NaN where some quadrant has fewer than ben_min probes."""
        A, s, n = self.grid.area, self.ben_s, self.ben_n
        rt = lambda ss, nn: np.sqrt(ss / np.maximum(nn, 1))
        V = A * rt(s.sum(1), n.sum(1))
        halves_x = (A / 2) * (rt(s[:, [0, 2]].sum(1), n[:, [0, 2]].sum(1)) + rt(s[:, [1, 3]].sum(1), n[:, [1, 3]].sum(1)))
        halves_t = (A / 2) * (rt(s[:, [0, 1]].sum(1), n[:, [0, 1]].sum(1)) + rt(s[:, [2, 3]].sum(1), n[:, [2, 3]].sum(1)))
        quads = (A / 4) * rt(s, n).sum(1)
        B = np.stack([V - halves_x, V - halves_t, V - quads], 1)
        B[(n < self.cfg.ben_min).any(1)] = np.nan
        return B

    def _benefit_choice(self, ok, budget):
        """Greedy: leaves and shapes by estimated benefit per added cell (x or t half: 1 cell, 2 x 2: 3 cells) until
        budget added cells are used. Only positive benefits; a shape needs depth left on its axes."""
        c, g = self.cfg, self.grid
        chosen, kxs, kts = [], [], []
        if budget <= 0:
            return chosen, kxs, kts
        B = self.split_benefits()
        shapes = ((2, 1, 1), (1, 2, 1), (2, 2, 3))
        allow = np.stack([g.lx < c.D_max, g.lt < c.D_max, (g.lx < c.D_max) & (g.lt < c.D_max)], 1)
        per = np.where(allow & ~np.isnan(B), B, -np.inf) / np.array([1.0, 1.0, 3.0])
        per[~ok] = -np.inf
        best = np.argmax(per, 1)
        val = per[np.arange(g.L), best]
        used = 0
        for r in np.argsort(-val, kind="stable"):
            if not np.isfinite(val[r]) or val[r] <= 0:
                break
            kx, kt, add = shapes[best[r]]
            if used + add > budget:
                continue
            if g.child_counts(r, kx, kt).min() < c.n_child:
                continue
            chosen.append(int(r)); kxs.append(kx); kts.append(kt)
            used += add
        return chosen, kxs, kts

    # ------------------------------------------------------------------ direction-adaptive splitting ([OURS], nb 12)
    def _reset_dir(self):
        """Probe-score accumulators per leaf, collected between two grid events: [leaf, axis (x, t), strip]."""
        if self.track:
            self.acc_s = np.zeros((self.grid.L, 2, self.cfg.dir_bins))
            self.acc_n = np.zeros((self.grid.L, 2, self.cfg.dir_bins))
            self.acc_q = np.zeros((self.grid.L, 2, self.cfg.dir_bins)) if self.gate else None

    def _accumulate(self, idx, reg, score):
        g, nb = self.grid, self.cfg.dir_bins
        p = g.pts[idx]
        bx = np.clip(((p[:, 0] - g.x0[reg]) / (g.x1[reg] - g.x0[reg]) * nb).astype(int), 0, nb - 1)
        bt = np.clip(((p[:, 1] - g.t0[reg]) / (g.t1[reg] - g.t0[reg]) * nb).astype(int), 0, nb - 1)
        size = g.L * 2 * nb
        for axis, b in ((0, bx), (1, bt)):
            flat = (reg * 2 + axis) * nb + b
            self.acc_s += np.bincount(flat, weights=score, minlength=size).reshape(g.L, 2, nb)
            self.acc_n += np.bincount(flat, minlength=size).reshape(g.L, 2, nb)
            if self.gate:
                self.acc_q += np.bincount(flat, weights=score * score, minlength=size).reshape(g.L, 2, nb)

    def split_shape(self, r):
        """(kx, kt) for hot leaf r. The probe scores of r are binned into strips along x and along t; the
        between-strip variance V_d measures how much the residual changes along axis d. Halve along every axis
        with V_d >= dir_rho * max(V_x, V_t) that still has refinement depth left; (1, 1) = do not split.
        Without enough probe points the rule falls back to the quadtree 2 x 2."""
        c, g = self.cfg, self.grid
        room = (g.lx[r] < c.D_max, g.lt[r] < c.D_max)
        n, s = self.acc_n[r], self.acc_s[r]
        tot = n[0].sum()
        if tot < c.dir_min:
            V = np.zeros(2)
        else:
            mu = s[0].sum() / tot
            V = (n * (s / np.maximum(n, 1) - mu) ** 2).sum(1) / tot
        use = V >= c.dir_rho * V.max()
        return (2 if use[0] and room[0] else 1), (2 if use[1] and room[1] else 1)

    def heterogeneous(self, r):
        """Split gate (Q2): does the residual vary inside leaf r? The probe scores of r are binned into dir_bins strips
        along x and along t. On some axis, the highest and lowest strip means must differ by a factor >= gate_spread
        and by more than gate_z standard errors. Strips, not halves, so that a feature in the middle of the leaf
        (equal halves) still counts. A uniformly hard leaf fails the test and is not split. Too few probes -> True."""
        c = self.cfg
        n, s, q = self.acc_n[r], self.acc_s[r], self.acc_q[r]
        if n[0].sum() < c.gate_min:
            return True
        for d in (0, 1):
            ok = n[d] >= 2
            if ok.sum() < 2:
                continue
            m = s[d, ok] / n[d, ok]
            v = np.maximum(q[d, ok] / n[d, ok] - m * m, 0.0) / n[d, ok]
            i, j = int(np.argmax(m)), int(np.argmin(m))
            if m[i] / max(m[j], 1e-12) >= c.gate_spread and m[i] - m[j] > c.gate_z * math.sqrt(v[i] + v[j]):
                return True
        return False

    def progress_score(self, w):
        """Q4: mix of the energy level and its recent decrease (slow EMA minus current energy), each normalised
        to an area-weighted mean of 1. A leaf that stays hard without improving loses weight; one that responds gains."""
        c = self.cfg
        lvl = self.E / ((w * self.E).sum() + c.eps)
        lp = np.maximum(self.E_slow - self.E, 0.0)
        tot = (w * lp).sum()
        if tot <= 0:
            return lvl
        return (1 - c.lp_mix) * lvl + c.lp_mix * lp / tot

    def _merge_phase(self):
        """Coarsens sibling groups whose leaves have all stayed easy (S < theta_merge) for P_merge events."""
        c = self.cfg
        w = self.mass_w()
        S = self.E / ((w * self.E).sum() + c.eps)
        self.pim = np.where(S < c.theta_merge, self.pim + 1, 0)
        fams = list(self.grid.sibling_groups().values())
        if c.merge_similar:
            similar = np.zeros(self.grid.L, bool)
            for g in fams:
                if self.E[g].max() < c.sim_ratio * max(self.E[g].min(), c.eps):
                    similar[g] = True
            self.psim = np.where(similar, self.psim + 1, np.minimum(self.psim, 0))
        groups, n_sim, sim_flag = [], 0, []
        for g in fams:
            if (self.pim[g] >= c.P_merge).all():
                groups.append(g); sim_flag.append(False)
            elif c.merge_similar and (self.psim[g] >= c.P_merge).all():
                groups.append(g); sim_flag.append(True); n_sim += 1
        if not groups:
            return 0
        a = self.grid.area
        E_new = [float((a[g] * self.E[g]).sum() / a[g].sum()) for g in groups]
        p_new = [float(self.p[g].sum()) for g in groups]
        Es_new = [float((a[g] * self.E_slow[g]).sum() / a[g].sum()) for g in groups] if self.progress else None
        Gm_new = [float((a[g] * self.Gam[g]).sum() / a[g].sum()) for g in groups] if self.gradnorm else None
        keep, groups = self.grid.merge(groups)
        self.E = np.concatenate([self.E[keep], E_new])
        self.age = np.concatenate([self.age[keep], [float(self.age[g].min()) for g in groups]])
        self.p = np.concatenate([self.p[keep], p_new])
        self.p /= self.p.sum()
        self.pi = np.concatenate([self.pi[keep], np.zeros(len(groups), int)])
        self.pim = np.concatenate([self.pim[keep], np.zeros(len(groups), int)])
        self.psim = np.concatenate([self.psim[keep], np.zeros(len(groups), int)])
        self.cool = np.concatenate([self.cool[keep], np.array([c.merge_cooldown if f else 0 for f in sim_flag], int)])
        if self.progress:
            self.E_slow = np.concatenate([self.E_slow[keep], Es_new])
        if self.gradnorm:
            self.Gam = np.concatenate([self.Gam[keep], Gm_new])
        self.counts = np.zeros(self.grid.L)
        self.n_merges += len(groups)
        self.n_sim_merges += n_sim
        return len(groups)

    # ------------------------------------------------------------------ C. sampling
    def sample(self, B, step):
        k = min(len(self.reuse_idx), B) if self.cfg.reuse_frac > 0 else 0
        r = self.rng_batch.choice(self.grid.L, size=B - k, p=self.p)
        idx = self.grid.sample_in(r, self.rng_batch.random(B - k))
        np.add.at(self.counts, r, 1)
        q = self.p[r] / self.grid.n[r]
        w = (self.N * q + self.cfg.eps) ** (-self.tau(step))
        w = w / w.mean()
        if k:   # reused high-residual probe points: deliberate emphasis, weight = batch-mean weight (1)
            idx = np.concatenate([idx, self.reuse_idx[:k]])
            w = np.concatenate([w, np.ones(k)])
        return idx, w

    # ------------------------------------------------------------------ diagnostics / state
    def diagnostics(self):
        g, p = self.grid, self.p
        top = np.argsort(-self.E)[: max(1, int(math.ceil(0.1 * g.L)))]
        rps = float(np.corrcoef(p, self.counts)[0, 1]) if self.counts.sum() > 0 and p.std() > 0 else float("nan")
        self.counts = np.zeros(g.L)
        extra = dict(split_x=int(self.n_shape[0]), split_t=int(self.n_shape[1]), split_xt=int(self.n_shape[2]),
                     max_lx=int(g.lx.max()), max_lt=int(g.lt.max())) if self.adaptive else {}
        if self.gate:
            extra["gate_blocked"] = self.n_blocked
        if self.benefit:
            extra.update(split_x=int(self.n_shape[0]), split_t=int(self.n_shape[1]), split_xt=int(self.n_shape[2]))
        if self.cfg.stale_age > 0:
            extra["stale_probed"] = self.n_stale
        extra.update(age_median=float(np.median(self.age)), age_gt10=float((self.age > 10).mean()),
                     age_max=float(self.age.max()))
        if self.cfg.merge_similar:
            extra["merge_similar_total"] = self.n_sim_merges
        return dict(**extra, leaf_count=g.L, max_depth=int(g.depth.max()), split_total=self.n_splits, merge_total=self.n_merges,
                    refined_area_frac=float(g.area[g.depth > 0].sum()),
                    mass_refined=float(p[g.depth > 0].sum()),
                    entropy_p=float(-(p * np.log(p + 1e-300)).sum()), top10_share=float(p[top].sum()),
                    r_pS=rps, mean_E=float(self.E.mean()), max_E=float(self.E.max()))

    def snapshot(self):
        g = self.grid
        return dict(x0=g.x0, x1=g.x1, t0=g.t0, t1=g.t1, depth=g.depth, lx=g.lx, lt=g.lt, n=g.n, E=self.E, p=self.p)

    def state_dict(self):
        return dict(E=self.E, p=self.p, pi=self.pi, pim=self.pim, n_splits=self.n_splits, n_merges=self.n_merges,
                    reuse_idx=self.reuse_idx, grid=self.grid.state_dict(), n_shape=self.n_shape,
                    acc=(np.stack([self.acc_s, self.acc_n] + ([self.acc_q] if self.gate else [])) if self.track else None),
                    age=self.age, n_stale=self.n_stale,
                    ben=(np.stack([self.ben_s, self.ben_n]) if self.benefit else None),
                    psim=self.psim, cool=self.cool, E_slow=self.E_slow, Gam=self.Gam, n_refresh=self.n_refresh, n_blocked=self.n_blocked, n_sim_merges=self.n_sim_merges,
                    rng=[r.bit_generator.state for r in (self.rng_select, self.rng_probe, self.rng_batch)])

    def load_state_dict(self, s):
        self.grid.load_state_dict(s["grid"])
        self.E, self.p, self.pi = (np.asarray(s[k]).copy() for k in ("E", "p", "pi"))
        self.n_splits = int(s["n_splits"])
        self.pim = np.asarray(s.get("pim", np.zeros(self.grid.L, int))).copy()
        self.n_merges = int(s.get("n_merges", 0))
        self.reuse_idx = np.asarray(s.get("reuse_idx", np.zeros(0, int)), int).copy()
        self.counts = np.zeros(self.grid.L)
        self.n_shape = np.asarray(s.get("n_shape", np.zeros(3, int)), int).copy()
        if self.track:
            acc = [np.asarray(a).copy() for a in s["acc"]]
            self.acc_s, self.acc_n = acc[0], acc[1]
            self.acc_q = acc[2] if self.gate else None
        self.psim = np.asarray(s.get("psim", np.zeros(self.grid.L, int)), int).copy()
        self.cool = np.asarray(s.get("cool", np.zeros(self.grid.L, int)), int).copy()
        if self.progress:
            self.E_slow = np.asarray(s["E_slow"]).copy()
        if self.gradnorm:
            self.Gam = np.asarray(s["Gam"]).copy()
        self.n_refresh = int(s.get("n_refresh", 0))
        self.age = np.asarray(s.get("age", np.zeros(self.grid.L))).astype(float).copy()
        self.n_stale = int(s.get("n_stale", 0))
        if self.benefit:
            self.ben_s, self.ben_n = (np.asarray(a).copy() for a in s["ben"])
        self.n_blocked = int(s.get("n_blocked", 0))
        self.n_sim_merges = int(s.get("n_sim_merges", 0))
        for r, st in zip((self.rng_select, self.rng_probe, self.rng_batch), s["rng"]):
            r.bit_generator.state = st
