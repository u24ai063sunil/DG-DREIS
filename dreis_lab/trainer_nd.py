"""Training loop for (x, y, t) settings (notebook 27). Same protocol as trainer.train (seeded streams, Adam with
exponential decay, importance-weighted residual loss, IC/BC loss, evaluation every eval_every steps, robust metric =
median L2RE over the last 20% of evaluations) and the same final.json keys, so analysis.load_runs/robust work
unchanged. Runs are short (20k steps), so there is no mid-run checkpoint: an interrupted run restarts from step 0."""
from __future__ import annotations

import csv
import json
import os
import platform
import time

import numpy as np
import torch

from . import __version__
from .config import RunConfig
from .grid_nd import GridND
from .metrics import error_metrics
from .pdes_nd import MLPND, make_pde_nd
from .samplers import UniformSampler
from .samplers_nd import RegionalSamplerND


def train_nd(cfg: RunConfig, log=print) -> dict:
    from .trainer import _device, run_dir
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    final_path = os.path.join(out, "final.json")
    if os.path.exists(final_path):
        with open(final_path) as f:
            return json.load(f)
    dev = _device(cfg)
    with open(os.path.join(out, "config.json"), "w") as f:
        f.write(cfg.dumps())
    s_pool, s_init, s_icbc, s_samp, s_val = np.random.SeedSequence(cfg.seed).spawn(5)
    pde = make_pde_nd(cfg.setting)
    lo, hi = np.array(pde.lo), np.array(pde.hi)
    pts = np.random.default_rng(s_pool).uniform(lo, hi, size=(cfg.n_pool, 3))
    pool = torch.tensor(pts, dtype=torch.float32, device=dev)
    torch.manual_seed(int(s_init.generate_state(1)[0]))
    model = MLPND(pde.lo, pde.hi, pde.out_dim, cfg.depth, cfg.width).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, cfg.lr_final_ratio ** (1.0 / cfg.iterations))
    gen = torch.Generator().manual_seed(int(s_icbc.generate_state(1)[0]))
    samp_seed = int(s_samp.generate_state(1)[0])
    if cfg.sampler == "uniform":
        sampler = UniformSampler(cfg, cfg.n_pool, samp_seed)
    elif cfg.sampler == "regional":
        grid = GridND(lo, hi, (cfg.grid_nx, cfg.grid_ny, cfg.grid_nt), pts,
                      adjacency="unweighted" if cfg.adjacency == "unweighted" else "contact")
        sampler = RegionalSamplerND(cfg, grid, samp_seed)
    else:
        raise ValueError(f"sampler {cfg.sampler!r} not supported on (x, y, t)")
    Xr, Ur = pde.reference()
    Xr_t = torch.tensor(Xr, dtype=torch.float32, device=dev)
    vpts = torch.tensor(np.random.default_rng(s_val).uniform(lo, hi, size=(4096, 3)), dtype=torch.float32, device=dev)

    def residual_fn(idx):
        return pde.residual(model, pool[idx].clone()).detach().cpu().numpy().astype(np.float64), None

    def evaluate():
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(Xr_t[i:i + 65536]) for i in range(0, len(Xr_t), 65536)]).cpu().numpy()
        model.train()
        m = error_metrics(pred, Ur)
        m["val_residual"] = float(pde.residual(model, vpts.clone()).detach().mean().item())
        return m, pred

    step, train_time, train_evals, probe_evals = 0, 0.0, 0, 0
    losses = np.zeros(cfg.iterations, np.float32)
    rows, best = [], {"l2re": np.inf}
    while step < cfg.iterations:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if step % cfg.K == 0:
            probe_evals += sampler.refresh(step, residual_fn)
        sampler.grid_event(step)
        idx, w = sampler.sample(cfg.batch_size, step)
        r2 = pde.residual(model, pool[idx].clone())
        loss_pde = (torch.tensor(w, dtype=torch.float32, device=dev) * r2).mean()
        ic, bc = pde.ic_bc_loss(model, cfg.n_ic, cfg.n_bc, gen, dev)
        loss = loss_pde + cfg.w_ic * ic + cfg.w_bc * bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        losses[step] = loss.item()
        train_time += time.perf_counter() - t0
        train_evals += cfg.batch_size
        step += 1
        if step % cfg.eval_every == 0 or step == cfg.iterations:
            m, _ = evaluate()
            row = dict(step=step, train_loss=float(losses[step - 1]), pde_loss=float(loss_pde.item()),
                       ic_loss=float(ic.item()), bc_loss=float(bc.item()), **m, probe_evals=probe_evals,
                       train_evals=train_evals, wall_clock_s=round(train_time, 3), lr=sched.get_last_lr()[0])
            row.update(sampler.diagnostics())
            rows.append(row)
            if m["l2re"] < best["l2re"]:
                best = dict(m, step=step)
            if not np.isfinite(losses[step - 1]):
                log(f"[{cfg.exp_id}/{cfg.setting}/seed{cfg.seed}] non-finite loss at step {step}; stopping")
                break
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out, "log.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    if cfg.sampler == "regional":
        np.savez_compressed(os.path.join(out, "grid_final.npz"), **sampler.snapshot())
    np.savez_compressed(os.path.join(out, "steps.npz"), loss=losses[:step])
    last = rows[-1] if rows else {}
    tail = rows[-max(1, len(rows) // 5):]
    robust = {k: float(np.median([r[k] for r in tail])) for k in ("l2re", "mae", "me", "val_residual")} if rows else {}
    gkeys = ("leaf_count", "max_depth", "split_total", "merge_total", "refined_area_frac", "mass_refined", "top10_share",
             "split_axes1", "split_axes2", "split_axes3", "max_lev0", "max_lev1", "max_lev2", "age_median", "age_gt10")
    final = dict(exp_id=cfg.exp_id, setting=cfg.setting, seed=cfg.seed, steps=step,
                 final={k: last.get(k) for k in ("l2re", "mae", "me", "val_residual")}, best=best,
                 robust_last20=robust, wall_clock_s=train_time, train_evals=train_evals, probe_evals=probe_evals,
                 grid={k: last.get(k) for k in gkeys},
                 device=str(dev), gpu=(torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor()),
                 code_version=__version__)
    with open(final_path, "w") as f:
        json.dump(final, f, indent=2, default=float)
    return final
