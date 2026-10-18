"""T38-T40: notebook 15 (sensitivity sweep) and notebook 16 (hardware check): registry and reports."""
from dreis_lab.analysis import hardware_report, sensitivity_report
from dreis_lab.experiments import SENSITIVITY, get_config, gpu_tag, hardware_ids


def test_T38_sensitivity_variants_change_one_setting_of_C3q():
    base = get_config("C3q", "burgers").to_dict()
    for e in SENSITIVITY:
        d = get_config(e, "burgers").to_dict()
        changed = {k for k in d if d[k] != base[k]} - {"exp_id"}
        assert changed and (len(changed) == 1 or changed == {"w_ic", "w_bc"}), (e, changed)


def test_T39_hardware_ids_are_tagged_copies():
    assert (gpu_tag("Tesla P100-PCIE-16GB"), gpu_tag("Tesla T4")) == ("P100", "T4")
    for hid, e in zip(hardware_ids("P100"), ("C1q", "C3q")):
        a, b = get_config(hid, "burgers", 2001).to_dict(), get_config(e, "burgers", 2001).to_dict()
        assert hid == f"HWP100_{e}" and {k for k in a if a[k] != b[k]} == {"exp_id"}


def _r(e, sd, err, final=None, wall=1000.0):
    return dict(exp_id=e, setting="burgers", seed=sd, robust_last20={"l2re": err}, final={"l2re": final or err},
                wall_clock_s=wall, grid={})


def test_T40_reports():
    runs = [_r("C3q", sd, 3.0) for sd in range(2010, 2015)]
    for e in SENSITIVITY:
        f = {"H_B1024": 1.3, "H_w3": 0.8}.get(e, 1.02)
        runs += [_r(e, sd, 3.0 * f * (1 + 0.001 * (sd - 2010))) for sd in range(2010, 2015)]
    t = sensitivity_report(runs)
    assert "H_B1024 | batch_size 1024 | 0.768 (0/5) | MATTERS (default better)" in t
    assert "H_w3 | w_ic 3.0, w_bc 3.0 | 1.248 (5/5) | BETTER than default" in t
    assert "H_kap2 | kappa 2.0 | 0.978 (0/5) | insensitive" in t and "incomplete" not in t
    hw = []
    for sd in range(2000, 2005):
        hw += [_r("C1q", sd, 6.0), _r("C3q", sd, 3.5), _r("HWT4_C1q", sd, 6.0), _r("HWT4_C3q", sd, 3.5),
               _r("HWP100_C1q", sd, 6.3), _r("HWP100_C3q", sd, 3.4)]
    t = hardware_report(hw)
    assert "HW1 T4 repeat: 10/10 runs bit-identical -> REPRODUCED EXACTLY" in t
    assert "HW2 P100 vs T4: 0/10 identical; per-run difference median" in t
    assert "HW3 conclusion on P100: C3q vs C1q 1.853 (5/5) -> coarse-start rescue HOLDS" in t
