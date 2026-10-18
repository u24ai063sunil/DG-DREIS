"""T4, T5, T7: geometry, coverage, contact weights."""
import numpy as np
import pytest

from dreis_lab.grid import Grid

LO, HI = (0.0, 0.0), (2.0, 1.0)


def grid(nx=4, nt=3, conn=4, adj="contact", N=5000):
    pts = np.random.default_rng(0).uniform(LO, HI, size=(N, 2))
    return Grid(LO, HI, nx, nt, pts, conn, adj)


def check_coverage(g):
    assert g.n.sum() == len(g.pts)
    x, t = g.pts[:, 0], g.pts[:, 1]
    l = g.leaf_of
    assert ((x >= g.x0[l]) & (x < g.x1[l]) & (t >= g.t0[l]) & (t < g.t1[l])).all()
    assert g.area.sum() == pytest.approx(1.0)
    for r in range(g.L):
        assert (g.leaf_of[g.members(r)] == r).all()


def test_T4_T5_coverage_and_geometry_under_random_splits():
    g = grid()
    rng = np.random.default_rng(1)
    check_coverage(g)
    for _ in range(6):
        parents = rng.choice(g.L, 3, replace=False)
        pa = {int(r): (g.x0[r], g.x1[r], g.t0[r], g.t1[r], g.n[r], g.area[r]) for r in parents}
        src = g.split(parents)
        check_coverage(g)
        kids = np.nonzero(np.arange(g.L) >= g.L - 12)[0]
        for r, (x0, x1, t0, t1, n, a) in pa.items():
            c = kids[src[kids] == r]
            assert len(c) == 4
            assert g.n[c].sum() == n and g.area[c].sum() == pytest.approx(a)
            assert g.x0[c].min() == x0 and g.x1[c].max() == x1 and g.t0[c].min() == t0 and g.t1[c].max() == t1


def test_T7_contact_weights_uniform_grid_are_one():
    for conn in (4, 8):
        g = grid(conn=conn)
        A = g.A.toarray()
        assert set(np.unique(A)) <= {0.0, 1.0}
        deg = (A > 0).sum(1)
        interior = 1 * 3 + 1          # cell (1,1) in a 4x3 grid -> index 4
        assert deg[interior] == (4 if conn == 4 else 8)
        assert (A == A.T).all()


def test_T7_contact_weights_coarse_fine_interface():
    g = grid(nx=2, nt=1, conn=4)     # two cells: [0,1)x[0,1) and [1,2)x[0,1)
    src = g.split([0])               # left cell -> 4 children
    right = int(np.nonzero(src == 1)[0][0])
    A = g.A.toarray()
    kids_touching = [c for c in range(g.L) if c != right and A[right, c] > 0]
    assert len(kids_touching) == 2
    np.testing.assert_allclose(A[right, kids_touching], 0.5)       # each child covers half of the side
    np.testing.assert_allclose(A[kids_touching, right], 1.0)       # coarse neighbour covers a child's full side
    g2 = Grid(LO, HI, 2, 1, g.pts, 4, "unweighted"); g2.split([0])
    assert set(np.unique(g2.A.toarray())) <= {0.0, 1.0}


def test_T7_corner_neighbours_8conn():
    g = grid(nx=3, nt=3, conn=8)
    g.split([4])                     # centre cell
    A = g.A.toarray()
    assert (A > 0).sum() == (A.T > 0).sum()
    assert set(np.unique(np.round(A, 12))) <= {0.0, 0.5, 1.0}
