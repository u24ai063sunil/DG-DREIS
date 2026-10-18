"""Timing benchmarks used by notebooks/00_setup.ipynb to size the compute budget."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

from .config import SETTINGS
from .experiments import get_config
from .trainer import train

MAIN_SETTINGS = ["allen_cahn", "burgers", "kdv", "schrodinger", "vcms_fl", "vcms_sd"]


def bench(settings=MAIN_SETTINGS, exps=("E0", "E1", "E3"), steps=200, data_dir="data", device="auto"):
    """Seconds per training step (single process), keyed 'exp/setting'."""
    out, tmp = {}, tempfile.mkdtemp()
    for s in settings:
        for e in exps:
            cfg = get_config(e, s, 1, iterations=steps, eval_every=steps, ckpt_every=10**9, snapshot_every=10**9,
                             out_dir=tmp, data_dir=data_dir, device=device)
            out[f"{e}/{s}"] = round(train(cfg)["wall_clock_s"] / steps, 5)
    shutil.rmtree(tmp)
    return out


def bench_concurrency(n_list=(1, 2, 3, 4), setting="burgers", steps=300, data_dir="data", device="cuda:0"):
    """Throughput (steps/s summed over processes) when n runs share one device."""
    from .runner import collect, run_batch
    res = {}
    for n in n_list:
        tmp = tempfile.mkdtemp()
        cfgs = run_batch(["E1"], [setting], seeds=list(range(n)), workers_per_device=n, devices=[device],
                         iterations=steps, eval_every=steps, ckpt_every=10**9, snapshot_every=10**9,
                         out_dir=tmp, data_dir=data_dir)
        per = [r["wall_clock_s"] / steps for r in collect(cfgs)]
        res[n] = {"s_per_step_each": round(sum(per) / len(per), 5), "throughput_steps_per_s": round(sum(1 / p for p in per), 2)}
        shutil.rmtree(tmp)
    return res


# Run counts per phase (complete_solution.docx Sec. 11; P0-plan in chat).
PHASE_PLAN = {
    "P3 baseline (E0,E1,E12a x 6 settings, seed 2000) + ~12 tuning runs": dict(exps=["E0", "E1", "E12a"], settings=MAIN_SETTINGS, seeds=1, extra_runs=12),
    "P4 main (E2,E3,E4,E5,E6 x vcms_sd,burgers)": dict(exps=["E2", "E3", "E4", "E5", "E6"], settings=["vcms_sd", "burgers"], seeds=1),
    "P5 ablations (E7,E8,E9a,E9b,E10x8 x vcms_sd)": dict(exps=["E7", "E8", "E9a", "E9b"] + [f"E10_{k}" for k in range(8)], settings=["vcms_sd"], seeds=1),
    "P6 multiseed (E0,E1,E3,E4,E5 x 6 settings x 4 new seeds) + E12b": dict(exps=["E0", "E1", "E3", "E4", "E5"], settings=MAIN_SETTINGS, seeds=4, extra_e12b=True),
}


def estimate_budget(sps: dict, speedup: float = 1.0, n_devices: int = 1) -> dict:
    """GPU-hours per phase from measured seconds/step. speedup = throughput gain from concurrency per device."""
    def s_per_step(e, s):
        key = "E0" if e == "E0" else ("E1" if e in ("E1", "E4", "E6", "E9a", "E12a") else "E3")
        return sps.get(f"{key}/{s}", max(sps.values()))

    out, total = {}, 0.0
    for name, ph in PHASE_PLAN.items():
        sec = 0.0
        for e in ph["exps"]:
            for s in ph["settings"]:
                sec += ph["seeds"] * SETTINGS[s]["iterations"] * s_per_step(e, s)
        if ph.get("extra_runs"):
            sec += ph["extra_runs"] * 20_000 * s_per_step("E1", "burgers")
        if ph.get("extra_e12b"):
            sec += sum(SETTINGS[s]["iterations"] * s_per_step("E3", s) for s in MAIN_SETTINGS)
        run_h = sec / 3600
        out[name] = {"run_hours": round(run_h, 1), "session_hours": round(run_h / (speedup * n_devices), 1)}
        total += run_h
    out["TOTAL"] = {"run_hours": round(total, 1), "session_hours": round(total / (speedup * n_devices), 1)}
    return out


if __name__ == "__main__":
    print(json.dumps(bench(sys.argv[1:] or ["burgers"], steps=100), indent=1))
