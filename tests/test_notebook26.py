"""Notebook 26: Sharp Burgers rescue on 10 fresh seeds."""
from dreis_lab.experiments import NB26_IDS, NB26_SEEDS, NB26_SETTING, get_config


def test_registry():
    assert NB26_IDS == ["E1", "C1q", "C3q"] and NB26_SETTING == "burgers_sharp"
    assert NB26_SEEDS == list(range(2015, 2025))
    c1, c3, e1 = (get_config(e, NB26_SETTING, 2015) for e in ("C1q", "C3q", "E1"))
    assert (c1.grid_nx, c1.grid_nt) == (6, 6) and (c3.grid_nx, c3.grid_nt) == (6, 6)
    assert (e1.grid_nx, e1.grid_nt) == (25, 25) and c3.L_max_factor == 17.3


def _r(e, sd, err):
    return dict(exp_id=e, setting="burgers_sharp", seed=sd, robust_last20={"l2re": err}, final={"l2re": err},
                wall_clock_s=1.0)


def test_report_verdicts():
    from dreis_lab.analysis import nb26_report, nb26_rules
    assert "RC2" in nb26_rules() and "2015-2024" in nb26_rules()
    runs = []
    for sd in list(range(2000, 2005)) + list(range(2015, 2025)):
        j = 1 + 0.01 * (sd % 7)
        runs += [_r("C1q", sd, 2.0 * j), _r("E1", sd, 1.0 * j), _r("C3q", sd, (1.25 if sd % 5 == 0 else 1.0) * j)]
    t = nb26_report(runs)
    assert "RC1 resolution matters (E1 vs C1q): 2.000 (10/10) -> HOLDS" in t
    assert "RC2 rescue (C3q vs C1q):" in t and "-> HOLDS" in t
    assert "RC3 ours vs paper grid (C3q vs E1):" in t and "HOLDS (non-inferior)" in t
    t2 = nb26_report([r for r in runs if r["seed"] != 2024])
    assert "RC2 rescue (C3q vs C1q): incomplete data (9 fresh seeds)" in t2
