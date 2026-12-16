"""Cost breakdown of one training run, by component (teammate review, Issue 6).

Runs the unmodified trainer (dreis_lab.trainer.train) with timers wrapped around:
  probing     RegionalSampler.refresh: region selection, probe draw, probe residuals, energy update, smoothing
  probe_res   the residual evaluations inside refresh (network forward + autograd derivatives at the probes)
  grid        RegionalSampler.grid_event: split/merge decisions and the grid changes they cause
  rebuild     Grid._rebuild: pool re-indexing by leaf and the adjacency (part of grid, and at start-up)
  adjacency   Grid._adjacency (part of rebuild)
  sample      drawing the training batch and its importance weights
  val         held-out residual (4,096 points every eval_every steps; the tuning criterion, outside the training clock)
Training step (network forward, derivatives, initial/boundary terms, backward, Adam) = training clock minus probing,
grid and sample. Memory: peak resident set size of the process (CPU) or peak allocated GPU memory (CUDA).
On CPU every operation is synchronous, so the timers are exact; on CUDA the wrappers synchronise before and after.

Usage: .venv/bin/python paper_final/scripts/profile_costs.py EXP SETTING SEED [ITERATIONS] [DEVICE]
Writes paper_final/scripts/profile/<EXP>_<SETTING>_<SEED>.json. Run each configuration in its own process."""
import functools
import json
import os
import resource
import sys
import tempfile
import time

import torch

from dreis_lab import grid as G, pdes as P, samplers as S
from dreis_lab.experiments import get_config
from dreis_lab.trainer import train

exp, setting, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
iters = int(sys.argv[4]) if len(sys.argv) > 4 else None
device = sys.argv[5] if len(sys.argv) > 5 else "cpu"
T = dict(probing=0.0, probe_res=0.0, grid=0.0, rebuild=0.0, adjacency=0.0, sample=0.0, val=0.0)
N = dict(probe_res=0, val=0, train_res=0, grid_events_with_change=0, rebuilds=0)
state = {"in_refresh": False}
cuda = device.startswith("cuda")


def sync():
    if cuda:
        torch.cuda.synchronize()


def timed(key, fn, flag=None):
    @functools.wraps(fn)
    def w(*a, **k):
        sync()
        t0 = time.perf_counter()
        if flag:
            state[flag] = True
        try:
            return fn(*a, **k)
        finally:
            if flag:
                state[flag] = False
            sync()
            T[key] += time.perf_counter() - t0
    return w


for cls in (S.RegionalSampler, S.UniformSampler):
    cls.refresh = timed("probing", cls.refresh, flag="in_refresh")
    cls.grid_event = timed("grid", cls.grid_event)
    cls.sample = timed("sample", cls.sample)
_rb = G.Grid._rebuild


def rebuild(self):
    N["rebuilds"] += 1
    return timed("rebuild", _rb)(self)


G.Grid._rebuild = rebuild
G.Grid._adjacency = timed("adjacency", G.Grid._adjacency)

for cls in {type(P.make_pde(s)) for s in ("burgers", "schrodinger", "kdv", "allen_cahn", "burgers_sharp")}:
    _res = cls.residual

    def res(self, model, x, t, curvature=False, _res=_res):
        n = len(x)
        if state["in_refresh"]:
            sync(); t0 = time.perf_counter()
            out = _res(self, model, x, t, curvature)
            sync(); T["probe_res"] += time.perf_counter() - t0
            N["probe_res"] += n
            return out
        if n == 4096:        # held-out residual (training batches are 2,048, probes 1,500)
            sync(); t0 = time.perf_counter()
            out = _res(self, model, x, t, curvature)
            sync(); T["val"] += time.perf_counter() - t0
            N["val"] += n
            return out
        N["train_res"] += n
        return _res(self, model, x, t, curvature)
    cls.residual = res

tmp = tempfile.mkdtemp()
kw = dict(out_dir=tmp, data_dir="data", device=device, ckpt_every=10**9, snapshot_every=10**9)
if iters:
    kw["iterations"] = iters
cfg = get_config(exp, setting, seed, **kw)
if cuda:
    torch.cuda.reset_peak_memory_stats()
t_start = time.perf_counter()
res = train(cfg)
t_total = time.perf_counter() - t_start
clock = res["wall_clock_s"]
other = clock - T["probing"] - T["grid"] - T["sample"]
out = dict(exp=exp, setting=setting, seed=seed, iterations=cfg.iterations, device=device,
           torch_threads=torch.get_num_threads(), cpu=os.uname().machine,
           l2re=res["final"]["l2re"], leaves=(res.get("grid") or {}).get("leaf_count"),
           seconds=dict(training_clock=clock, process_total=t_total, training_step=other,
                        probing=T["probing"], probe_residuals=T["probe_res"],
                        probing_bookkeeping=T["probing"] - T["probe_res"],
                        grid_events=T["grid"], grid_rebuild=T["rebuild"], adjacency=T["adjacency"],
                        batch_sampling=T["sample"], held_out_residual=T["val"]),
           residual_evaluations=dict(training=res["train_evals"], probes=res["probe_evals"],
                                     held_out=N["val"], probe_counted=N["probe_res"]),
           rebuilds=N["rebuilds"],
           peak_memory_mb=(torch.cuda.max_memory_allocated() / 2**20 if cuda
                           else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
os.makedirs("paper_final/scripts/profile", exist_ok=True)
with open(f"paper_final/scripts/profile/{exp}_{setting}_{seed}.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
