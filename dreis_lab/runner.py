"""Batch execution: skip completed runs, several worker processes per GPU, compact REPORT block."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
import traceback

from .experiments import get_config
from .trainer import run_dir, train


def _worker(cfg_dicts, device, q, n_threads=1):
    import torch  # import inside the spawned process
    torch.set_num_threads(n_threads)
    from .config import RunConfig
    for d in cfg_dicts:
        cfg = RunConfig.from_dict(d).replace(device=device)
        tag = f"{cfg.exp_id}/{cfg.setting}/seed{cfg.seed}"
        t0 = time.time()
        try:
            q.put(("start", tag, device))
            res = train(cfg, log=lambda s: q.put(("log", s, device)))
            q.put(("done", tag, f"L2RE={res['final']['l2re']:.3e}  {time.time() - t0:.0f}s"))
        except Exception:
            q.put(("fail", tag, traceback.format_exc()))


def plan(exp_ids, settings, seeds, **overrides):
    return [get_config(e, s, sd, **overrides) for e in exp_ids for s in settings for sd in seeds]


def run_batch(exp_ids, settings, seeds=(2000,), workers_per_device=2, devices=None, only=None, **overrides):
    """Runs every (exp, setting, seed) combination (or only the given (exp, setting) pairs). Completed runs are skipped."""
    cfgs = plan(exp_ids, settings, seeds, **overrides)
    if only is not None:
        keep = set(only)
        cfgs = [c for c in cfgs if (c.exp_id, c.setting) in keep]
    return run_cfgs(cfgs, workers_per_device, devices)


def run_cfgs(cfgs, workers_per_device=2, devices=None):
    """Runs an explicit list of RunConfigs. Completed runs (final.json present) are skipped."""
    import torch
    todo = [c for c in cfgs if not os.path.exists(os.path.join(run_dir(c), "final.json"))]
    print(f"{len(cfgs)} runs planned, {len(cfgs) - len(todo)} already complete, {len(todo)} to run")
    if not todo:
        return cfgs
    if devices is None:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    slots = [d for d in devices for _ in range(workers_per_device)]
    queues = [[] for _ in slots]
    for i, c in enumerate(sorted(todo, key=lambda c: -c.iterations)):   # longest first
        queues[i % len(slots)].append(c.to_dict())
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    n_threads = max(1, (os.cpu_count() or 1) // len(slots))
    procs = [ctx.Process(target=_worker, args=(qq, dev, q, n_threads)) for qq, dev in zip(queues, slots) if qq]
    for p in procs:
        p.start()
    remaining = len(todo)
    import queue as _queue
    while remaining:
        try:
            kind, tag, msg = q.get(timeout=30)
        except _queue.Empty:
            if not any(p.is_alive() for p in procs):
                print(f"all workers exited with {remaining} runs unfinished (crash/OOM?); re-run to resume", flush=True)
                break
            continue
        stamp = time.strftime("%H:%M:%S")
        if kind == "start":
            print(f"{stamp} start {tag} on {msg}", flush=True)
        elif kind == "log":
            print(f"{stamp} {tag}", flush=True)
        elif kind == "done":
            remaining -= 1
            print(f"{stamp} done  {tag}  {msg}   ({remaining} left)", flush=True)
        else:
            remaining -= 1
            print(f"{stamp} FAIL  {tag}\n{msg}", flush=True)
    for p in procs:
        p.join()
    return cfgs


def collect(cfgs):
    rows = []
    for c in cfgs:
        f = os.path.join(run_dir(c), "final.json")
        if os.path.exists(f):
            with open(f) as fh:
                rows.append(json.load(fh))
    return rows


def report(cfgs, title="REPORT", extra=None, end=True):
    """Prints the compact block the user pastes back into the chat."""
    rows = collect(cfgs)
    print("=== REPORT START ===")
    print(f"# {title}  ({len(rows)}/{len(cfgs)} runs complete)")
    print("exp | setting | seed | L2RE final | L2RE median-last20% | MAE | ME | ME at (x,t) | best_L2RE@step | time_s | probes | leaves/depth")
    for r in rows:
        g = r.get("grid") or {}
        lv = f"{g.get('leaf_count')}/{g.get('max_depth')}" if g.get("leaf_count") else "-"
        f, b = r["final"], r["best"]
        rb = (r.get("robust_last20") or {}).get("l2re")
        loc = r.get("me_location") or {}
        loc_s = f"({loc['x']:.3f},{loc['t']:.3f})" if loc else "-"
        print(f"{r['exp_id']} | {r['setting']} | {r['seed']} | {f['l2re']:.3e} | {rb if rb is None else format(rb, '.3e')} | "
              f"{f['mae']:.3e} | {f['me']:.3e} | {loc_s} | "
              f"{b['l2re']:.3e}@{b.get('step')} | {r['wall_clock_s']:.0f} | {r['probe_evals']} | {lv}")
    if extra:
        print(json.dumps(extra, indent=1, default=str))
    if end:
        print("=== REPORT END ===")


def restore_from_inputs(dst="results", input_root="/kaggle/input"):
    """Copies finished/checkpointed runs from attached inputs (previous notebook outputs or results zips).

    Finds run folders by their files (final.json / ckpt.pt) anywhere under input_root, following
    symlinks, and also extracts any attached results_*.zip. Prints what it found for debugging."""
    import shutil
    import zipfile
    n, seen = 0, set()
    for dirpath, dirnames, files in os.walk(input_root, followlinks=True):
        base = os.path.basename(dirpath)
        if base.startswith("seed") and ("final.json" in files or "ckpt.pt" in files):
            parts = dirpath.split(os.sep)
            rel = os.path.join(*parts[-3:])                  # <exp>/<setting>/seed<k>
            target = os.path.join(dst, rel)
            if rel in seen or os.path.exists(os.path.join(target, "final.json")):
                continue
            shutil.copytree(dirpath, target, dirs_exist_ok=True)
            seen.add(rel); n += 1
        for f in files:
            if not (f.startswith("results_") and f.endswith(".zip")):
                continue
            with zipfile.ZipFile(os.path.join(dirpath, f)) as z:
                runs = {}
                for name in z.namelist():
                    parts = name.split("/")
                    if len(parts) >= 4 and parts[-1] and parts[-2].startswith("seed"):
                        runs.setdefault(os.path.join(*parts[-4:-1]), []).append(name)
                for rel, names in runs.items():
                    target = os.path.join(dst, rel)
                    if rel in seen or os.path.exists(os.path.join(target, "final.json")):
                        continue
                    os.makedirs(target, exist_ok=True)
                    for name in names:
                        with z.open(name) as src, open(os.path.join(target, os.path.basename(name)), "wb") as out:
                            shutil.copyfileobj(src, out)
                    seen.add(rel); n += 1
    tops = sorted(os.listdir(input_root)) if os.path.isdir(input_root) else []
    print(f"restored {n} runs from previous outputs (inputs: {tops})")
    return n


def export_results(root="results", zip_path="results_export.zip", runs=None):
    """Zips results without checkpoints (small download for local analysis)."""
    import zipfile
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, files in os.walk(root):
            for f in files:
                if f == "ckpt.pt":
                    continue
                full = os.path.join(dirpath, f)
                z.write(full, os.path.relpath(full, os.path.dirname(root) or "."))
    print("wrote", zip_path, f"{os.path.getsize(zip_path) / 1e6:.1f} MB")
    return zip_path
