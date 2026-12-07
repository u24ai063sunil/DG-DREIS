"""Notebook 29: plan of the seed extensions and the automatic verdicts."""
from dreis_lab.experiments import NB21_FAMILY, NB29_PLAN


def test_plan():
    runs = [(e, s, sd) for ids, s, seeds in NB29_PLAN for e in ids for sd in seeds]
    assert len(runs) == 65 and len(set(runs)) == 65
    assert {sd for e, s, sd in runs if e == "A_lit"} == set(range(2000, 2010))
    assert {(e, sd) for e, s, sd in runs if s == "schrodinger"} == {("E1", sd) for sd in range(2005, 2010)}
    new_grids = {e for e, s, sd in runs if e.startswith("G")}
    assert new_grids == {x for g in NB21_FAMILY.values() for x in g if x.startswith("G")}


def _r(e, s, sd, err, val=1.0):
    return dict(exp_id=e, setting=s, seed=sd, robust_last20={"l2re": err, "val_residual": val}, final={"l2re": err},
                wall_clock_s=60.0, grid={"leaf_count": 100})


def test_report_verdicts():
    from dreis_lab.analysis import nb29_report
    runs = []
    for sd in range(2000, 2015):
        j = 1 + 0.01 * (sd - 2000)
        runs += [_r("C3q", "burgers", sd, 0.01 * j), _r("C1q", "burgers", sd, 0.015 * j), _r("A_lit", "burgers", sd, 0.03 * j)]
    for sd in range(2000, 2010):
        j = 1 + 0.01 * (sd - 2000)
        runs += [_r("C3q", "schrodinger", sd, 0.02 * j), _r("E1", "schrodinger", sd, 0.021 * j)]
        for f, o in NB21_FAMILY.values():
            if f != "C1q":                         # the 6x6 pair (C1q, C3q) already exists above (ratio 1.5)
                runs += [_r(f, "burgers", sd, 0.012 * j, val=2.0), _r(o, "burgers", sd, 0.010 * j)]
    t = nb29_report(runs)
    assert "Q1a C3q vs A_lit: 3.000 (10/10)" in t and "Q1b C1q vs A_lit: 2.000 (10/10)" in t
    assert "Q2 C3q vs E1 (new seeds): 1.050 (5/5)" in t and "HOLDS (non-inferior)" in t
    assert "Q3a (GF3, new seeds) random grid: ours vs fixed 1.234 (5/5) -> HOLDS" in t     # (1.2^7 x 1.5)^(1/8)
    assert "Q3b never worse (10 seeds, every grid)" in t and "-> HOLDS" in t
    assert "incomplete" not in t.split("## Automatic verdicts (rules fixed before run; ratio")[-1]
