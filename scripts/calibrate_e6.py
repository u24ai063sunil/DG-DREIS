"""Chooses alpha for E6 (fixed DREIS) so that its sampling mass on the difficult region matches E5 (literal V1).

Region: Burgers shock |x| <= 0.05; VCMS 3-sigma source band. Mass of a leaf in the region is p_r times the
fraction of the leaf's area inside the region (Monte Carlo, 256 points per leaf). For E1 we recompute the
steady-state Eq. 5 distribution from its final energy field for each alpha (energy field held fixed: an
approximation that ignores the feedback of alpha on training)."""
import glob, json, numpy as np, scipy.sparse as sp, sys
sys.path.insert(0, '.')
from dreis_lab.config import make_config
from dreis_lab.pdes import VCMS_PARAMS
from dreis_lab.grid import Grid

R = 'results/v2_all'
rng = np.random.default_rng(0)

def in_region(s, x, t):
    if s == 'burgers':
        return np.abs(x) <= 0.05
    P = VCMS_PARAMS[s]
    return np.abs(x - (P['x0'] + P['v'] * t)) <= 3 * P['sigma']

def frac(z, s):
    u = rng.random((len(z['x0']), 256, 2))
    x = z['x0'][:, None] + u[..., 0] * (z['x1'] - z['x0'])[:, None]
    t = z['t0'][:, None] + u[..., 1] * (z['t1'] - z['t0'])[:, None]
    return in_region(s, x, t).mean(1)

def last(e, s, seed):
    fs = sorted(glob.glob(f'{R}/{e}/{s}/seed{seed}/grid_step*.npz'), key=lambda p: int(p.split('step')[1][:-4]))
    return np.load(fs[-1])

def steady_p(E, A, c, alpha):
    L = len(E); w = np.full(L, 1 / L)
    pt = (E + c.eps) ** alpha; pt /= pt.sum()
    g = np.exp(-c.kappa * (E - E.min())); M = A + sp.identity(L, format='csr')
    pb = (M @ (g * pt)) / (M @ g); pb /= pb.sum()
    mix = (1 - c.gamma) * pt + c.gamma * pb
    p = ((1 - c.eta) * (1 - c.beta_p) * mix + c.eta * w) / (1 - (1 - c.eta) * c.beta_p)
    return p / p.sum()

out = {}
alphas = np.round(np.arange(1.0, 4.01, 0.1), 2)
for s in ['burgers', 'vcms_sd']:
    c = make_config(s)
    t5 = np.mean([(last('E5', s, sd)['p'] * frac(last('E5', s, sd), s)).sum() for sd in range(2000, 2005)])
    a1 = np.mean([(last('E1', s, sd)['p'] * frac(last('E1', s, sd), s)).sum() for sd in range(2000, 2005)])
    curve = []
    for a in alphas:
        m = []
        for sd in range(2000, 2005):
            z = last('E1', s, sd)
            g = Grid.__new__(Grid)   # rebuild adjacency of the paper grid from the snapshot bounds
            g.x0, g.x1, g.t0, g.t1 = z['x0'], z['x1'], z['t0'], z['t1']
            g.lo = np.array([z['x0'].min(), z['t0'].min()]); g.hi = np.array([z['x1'].max(), z['t1'].max()])
            g.connectivity, g.adjacency_mode = c.connectivity, 'unweighted'
            m.append((steady_p(z['E'], g._adjacency(), c, a) * frac(z, s)).sum())
        curve.append(np.mean(m))
    curve = np.array(curve)
    best = float(alphas[np.argmin(np.abs(curve - t5))])
    out[s] = dict(E5_region_mass=round(float(t5), 4), E1_region_mass_actual=round(float(a1), 4),
                  E1_model_at_alpha1=round(float(curve[0]), 4), alpha_for_E6=best,
                  model_mass_at_best=round(float(curve[np.argmin(np.abs(curve - t5))]), 4))
print(json.dumps(out, indent=1))
json.dump(out, open('results/v2_all/e6_calibration.json', 'w'), indent=1)
