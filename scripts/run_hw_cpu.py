"""Notebook 16 on the laptop CPU (HW2): C1q / C3q, Burgers, seeds 2000-2002, tagged HWCPU_*.
Writes results/hw_cpu/v2. Re-run this file to resume: finished runs are skipped, unfinished ones continue from their last checkpoint."""
import os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from dreis_lab.experiments import hardware_ids
from dreis_lab.runner import plan, run_cfgs

if __name__ == "__main__":
    ids = hardware_ids("CPU")
    cfgs = plan(ids, ["burgers"], [2000, 2001, 2002], data_dir=os.path.join(ROOT, "data"),
                out_dir=os.path.join(ROOT, "results", "hw_cpu", "v2"))
    t0 = time.time()
    run_cfgs(cfgs, workers_per_device=2, devices=["cpu"])
    print(f"ALL DONE in {(time.time() - t0) / 3600:.1f} h", flush=True)
