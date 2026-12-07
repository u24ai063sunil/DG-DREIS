"""Notebook 28: fast face adjacency, the (x, y, t) shock problems, configurations and the automatic verdicts."""
import math

import numpy as np
import torch

import dreis_lab.pdes_nd as P
from dreis_lab.experiments import NB28_CANDIDATES, NB28_IDS, get_config
from dreis_lab.grid_nd import GridND


def test_fast_adjacency_equals_all_pairs():
    """The sort-based adjacency (used since 0.22.0) equals the all-pairs one after random octree / k-d splits and
    merges, in 2-D, 3-D and 4-D, with both weightings."""
    rng = np.random.default_rng(0)
    for d, shape in ((2, (4, 4)), (3, (3, 3, 3)), (3, (4, 2, 5)), (4, (2, 3, 2, 2))):
        for mode in ("contact", "unweighted"):
            g = GridND(-np.ones(d), np.ones(d), shape, rng.uniform(-1, 1, (20_000, d)), adjacency=mode)
            for _ in range(4):
                r = rng.choice(g.L, size=max(1, g.L // 4), replace=False)
                shapes = [tuple(int(v) for v in rng.integers(1, 3, d)) for _ in r]
                g.split(r, [s if max(s) > 1 else (2,) + s[1:] for s in shapes])
                A, B = g._adjacency(), g._adjacency_fast()
                assert A.nnz == B.nnz and abs(A - B).max() < 1e-12
            g.merge(list(g.sibling_groups().values())[:5])
            A, B = g._adjacency(), g._adjacency_fast()
            assert A.nnz == B.nnz and abs(A - B).max() < 1e-12


def test_shock3d_equations():
    """A steady viscous shock w = -U tanh(U s / (2 nu1)) solves w w_s = nu1 w_ss, so u = w(s(x, y)) must give a zero
    residual in both problems (checks the x / diagonal reduction and the factor 2 in the diagonal viscosity)."""
    for direction in ("x", "diag"):
        p = P.Shock3D(direction, 0.01 / math.pi)
        f = lambda X: (-0.7 * torch.tanh(0.7 * p._s(X) / (2 * p.nu1)))[:, None]
        X = torch.rand(2000, 3, dtype=torch.float64) * torch.tensor([2, 2, 1.0]) + torch.tensor([-1, -1, 0.0])
        assert float(p.residual(f, X.clone()).detach().max()) ** 0.5 < 1e-9


def test_shock3d_reference_and_table(monkeypatch):
    monkeypatch.setattr(P, "TABLE_SIZE", (257, 11))
    P._CH_TABLE.clear()
    from dreis_lab.reference import solve_burgers_cole_hopf
    px, pd = P.make_pde_nd("shock3d_x"), P.make_pde_nd("shock3d_diag")
    X, U = px.reference(n=(33, 9, 6))
    U = U.reshape(33, 9, 6)
    assert np.abs(U - U[:, :1]).max() == 0                                   # independent of y
    _, _, W = solve_burgers_cole_hopf(0.01 / math.pi, x_eval=np.linspace(-1, 1, 33), t_eval=np.linspace(0, 1, 6))
    assert np.abs(U[:, 0] - W).max() < 1e-12                                  # equals the 1-D Burgers solution
    Xd, Ud = pd.reference(n=(9, 9, 6))
    s = 0.5 * (Xd[:, 0] + Xd[:, 1])
    assert np.abs(Ud[np.isclose(s, 0)]).max() < 1e-12                        # shock on x + y = 0 (odd symmetry)
    # table interpolation agrees with the exact solution on table nodes and is exact at t = 0
    S, T, Wt = P.burgers_table(0.01 / math.pi)
    Xn = torch.tensor(np.c_[S[::16], S[::16], np.full(len(S[::16]), T[5])])    # (x + y)/2 = s
    assert np.abs(pd.exact(Xn).numpy().ravel() - Wt[::16, 5]).max() < 1e-12
    X0 = torch.tensor([[0.3, -0.1, 0.0]], dtype=torch.float64)
    assert abs(float(pd.exact(X0)) + math.sin(math.pi * 0.1)) < 1e-12


def test_registry():
    assert NB28_IDS == ["V0", "V1", "V1c", "V3o", "V3k"]
    for s in NB28_CANDIDATES:
        f, c, o, k = (get_config(e, s, 2000) for e in ("V1", "V1c", "V3o", "V3k"))
        assert (f.grid_nx, f.grid_ny, f.grid_nt) == (16, 16, 16) and (c.grid_nx, c.grid_ny, c.grid_nt) == (4, 4, 4)
        assert int(o.L_max_factor * 64) == 16 ** 3 and o.D_max == 2 and k.split_dir == "adaptive"
        assert f.weighting == "literal" and o.weighting == "area" and f.iterations == 40_000
        assert f.n_pool >= 64 * 16 ** 3                                       # >= 64 points in the smallest cell


def _r(e, s, sd, err, cells=None, secs=60.0):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err}, final={"l2re": err}, wall_clock_s=secs,
                grid={"leaf_count": cells, "split_axes1": 3, "split_axes2": 1, "split_axes3": 0})


def test_selection_rule():
    from dreis_lab.analysis import nb28_select
    runs = []
    for sd in (1998, 1999):
        runs += [_r("V1", "shock3d_x", sd, 0.010), _r("V1c", "shock3d_x", sd, 0.015),            # 1.5x on both: passes
                 _r("V1", "shock3d_diag", sd, 0.010), _r("V1c", "shock3d_diag", sd, 0.030 if sd == 1998 else 0.012),
                 _r("V1", "shock3d_diag_sharp", sd, 0.2), _r("V1c", "shock3d_diag_sharp", sd, 0.9)]  # does not train
    sel, lines = nb28_select(runs)
    assert sel == "shock3d_x"                     # diag has the larger mean ratio but fails on seed 1999 (1.2x)
    assert nb28_select([r for r in runs if r["setting"] != "shock3d_x"])[0] is None


def test_report_verdicts():
    from dreis_lab.analysis import nb28_report
    s, runs = "shock3d_x", []
    for sd in range(2000, 2010):
        j = 1 + 0.01 * (sd - 2000)
        runs += [_r("V0", s, sd, 0.08 * j), _r("V1", s, sd, 0.02 * j, 4096), _r("V1c", s, sd, 0.04 * j, 64),
                 _r("V3o", s, sd, 0.021 * j, 2000), _r("V3k", s, sd, 0.02 * j, 800)]
    t = nb28_report(runs, s, ["SELECTED: shock3d_x"])
    assert "H1 grid matters (V1 vs V1c): 2.000 (10/10)" in t and "-> HOLDS" in t
    assert "H2 rescue, octree (V3o vs V1c): 1.905 (10/10)" in t
    assert "H3 rescue, direction-adaptive (V3k vs V1c): 2.000 (10/10)" in t
    assert "H4 2^d cost: V3k/V3o cells 0.400" in t
    assert "H5 V3o vs V1 (fine grid): 0.952 (0/10)" in t and "HOLDS (non-inferior)" in t
    assert "No candidate passed" in nb28_report(runs, None, [])
