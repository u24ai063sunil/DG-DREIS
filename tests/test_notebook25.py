"""Notebook 25: 5-seed reproduction (E0/E1) and the 2-D ring-front Poisson problem."""
import numpy as np
import torch

from dreis_lab.config import SETTINGS
from dreis_lab.experiments import NB25_REPRO_IDS, NB25_REPRO_PDES, get_config
from dreis_lab.pdes import RING_DELTA, PoissonRing, make_pde


def test_ring_exact_field_has_tiny_residual():
    for s in RING_DELTA:
        p = make_pde(s)
        assert isinstance(p, PoissonRing) and p.delta == RING_DELTA[s]
        g = torch.Generator().manual_seed(0)
        x = (torch.rand(5000, generator=g, dtype=torch.float64) * 2 - 1).requires_grad_(True)
        y = (torch.rand(5000, generator=g, dtype=torch.float64) * 2 - 1).requires_grad_(True)
        u = p.u_exact(x, y)[:, 0]
        d = lambda a, b: torch.autograd.grad(a.sum(), b, create_graph=True)[0]
        lap = d(d(u, x), x) + d(d(u, y), y)
        r = lap + p.forcing(x, y)
        assert float(r.detach().abs().max()) < 1e-6 * float(p.forcing(x, y).detach().abs().max())


def test_ring_reference_resolves_front():
    p = make_pde("poisson_ring")
    x, y, u = p.reference("data")
    u = np.asarray(u).ravel()
    assert len(u) == 513 * 513
    assert -1.0 <= u.min() < -0.99 and 0.99 < u.max() <= 1.0     # inside -1, outside +1
    # boundary values are the exact field (Dirichlet), well away from the front
    xb = torch.tensor([-1.0, 1.0, 0.0]); yb = torch.tensor([0.0, 0.0, 1.0])
    assert torch.allclose(p.u_exact(xb, yb)[:, 0], torch.ones(3), atol=1e-6)


def test_registry_and_rules():
    from dreis_lab.analysis import nb25_rules
    assert NB25_REPRO_PDES == ["kdv", "allen_cahn", "vcms_fl"] and NB25_REPRO_IDS == ["E0", "E1"]
    for s in NB25_REPRO_PDES:                      # E1 = DREIS on the paper grid, E0 = uniform
        assert get_config("E1", s).sampler == "regional" and get_config("E0", s).sampler == "uniform"
    for s in RING_DELTA:                           # the dropped pilot stays reproducible
        assert SETTINGS[s]["n_ic"] == 0 and get_config("C3q", s).L_max_factor == 17.3
    r = nb25_rules()
    assert "RA1" in r and "Dropped before these rules" in r and "PENDING" not in r


def _r(e, s, sd, err):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, final={"l2re": err}, wall_clock_s=1.0)


def test_report_verdicts():
    from dreis_lab.analysis import nb25_report
    runs = []
    for sd in range(2000, 2005):
        j = 1 + 0.01 * (sd - 2000)       # small per-seed spread so the CI is finite
        runs += [_r("E0", "kdv", sd, 3.0 * j), _r("E1", "kdv", sd, 2.0 * j),           # 1.5x, DREIS better
                 _r("E0", "allen_cahn", sd, 1.0 * j), _r("E1", "allen_cahn", sd, 1.0 * j),
                 _r("E0", "vcms_fl", sd, 2.7), _r("E1", "vcms_fl", sd, 1.05 if sd % 2 else 0.95)]
    t = nb25_report(runs)
    assert "RA1 kdv DREIS vs uniform: 1.500 (5/5) -> HOLDS (DREIS better); Yu's 1.01 outside our 95% CI" in t
    assert "RA1 allen_cahn DREIS vs uniform: 1.000 (0/5) -> NOT met" in t
    assert "RA1 vcms_fl DREIS vs uniform:" in t and "HOLDS (DREIS better); Yu's 2.7 inside our 95% CI" in t
    # missing seeds are reported, not judged
    t2 = nb25_report([r for r in runs if not (r["exp_id"] == "E0" and r["seed"] == 2004)])
    assert "RA1 kdv: incomplete data (4 seeds)" in t2
