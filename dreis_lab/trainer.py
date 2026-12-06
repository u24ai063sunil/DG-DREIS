"""Training loop shared by every method: only the sampler differs between experiments."""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import time

import numpy as np
import torch

from . import __version__
from .config import RunConfig
from .grid import Grid
from .metrics import error_metrics, iso_accuracy, vcms_diagnostics
from .model import MLP
from .pdes import VCMS, make_pde
from .samplers import HAdaptiveSampler, QMCSampler, RADSampler, RegionalSampler, UniformSampler, hammersley


def run_dir(cfg: RunConfig) -> str:
    return os.path.join(cfg.out_dir, cfg.exp_id, cfg.setting, f"seed{cfg.seed}")


def _device(cfg):
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_obs(cfg, xr, tr, Ur, dev):
    """Noisy observations at random reference-grid points (own seed stream: 6th child of the run's SeedSequence)."""
    rng_o = np.random.default_rng(np.random.SeedSequence(cfg.seed).spawn(6)[5])
    oi = rng_o.choice(len(xr), cfg.n_obs, replace=False)
    uo = Ur[oi] + cfg.obs_noise * Ur.std(0) * rng_o.standard_normal((cfg.n_obs, Ur.shape[1]))
    return [torch.tensor(a, dtype=torch.float32, device=dev) for a in (xr[oi], tr[oi], uo)]


def fd_grad_norm(model, pde, x, t, gen, dirs=2, eps=1e-3):
    """Estimate ||d rho^2(z_i) / d theta|| for each point by central differences along `dirs` random weight directions
    v ~ N(0, I): E[(g.v)^2] = ||g||^2. The weights are restored exactly afterwards (copied back, not re-added)."""
    params = list(model.parameters())
    saved = [q.detach().clone() for q in params]
    flags = [q.requires_grad for q in params]
    for q in params:
        q.requires_grad_(False)
    acc = torch.zeros(len(x), device=x.device)
    try:
        for _ in range(dirs):
            vs = [torch.randn(q.shape, generator=gen).to(x.device) for q in params]
            vals = []
            for sgn in (1.0, -1.0):
                with torch.no_grad():
                    for q, q0, v in zip(params, saved, vs):
                        q.copy_(q0 + sgn * eps * v)
                r2, _ = pde.residual(model, x.clone(), t.clone())
                vals.append(r2.detach())
            acc += ((vals[0] - vals[1]) / (2 * eps)) ** 2
    finally:
        with torch.no_grad():
            for q, q0 in zip(params, saved):
                q.copy_(q0)
        for q, f in zip(params, flags):
            q.requires_grad_(f)
    return torch.sqrt(acc / dirs).cpu().numpy().astype(np.float64)


def train(cfg: RunConfig, log=print) -> dict:
    if cfg.grid_ny:                      # notebook 27: (x, y, t) settings (dreis_lab/trainer_nd.py)
        from .trainer_nd import train_nd
        return train_nd(cfg, log)
    if cfg.polish_from:                  # notebook 14b: L-BFGS polishing of a finished run (dreis_lab/polish.py)
        from .polish import polish
        return polish(cfg, log)
    out = run_dir(cfg)
    os.makedirs(out, exist_ok=True)
    final_path = os.path.join(out, "final.json")
    if os.path.exists(final_path):
        with open(final_path) as f:
            return json.load(f)
    dev = _device(cfg)
    with open(os.path.join(out, "config.json"), "w") as f:
        f.write(cfg.dumps())

    # --- seeded streams: pool, torch init, IC/BC points, sampler
    s_pool, s_init, s_icbc, s_samp, s_val = np.random.SeedSequence(cfg.seed).spawn(5)   # first 4 unchanged by adding s_val
    pde = make_pde(cfg.setting, cfg.ac_form)
    lo, hi = np.array(pde.lo), np.array(pde.hi)
    pts = np.random.default_rng(s_pool).uniform(lo, hi, size=(cfg.n_pool, 2))
    if cfg.sampler == "qmc":          # nb 22: the fixed quasi-random set is the whole pool (one batch)
        pts = hammersley(cfg.batch_size, lo, hi)
    pool = torch.tensor(pts, dtype=torch.float32, device=dev)
    torch.manual_seed(int(s_init.generate_state(1)[0]))
    model = MLP(pde.lo, pde.hi, pde.out_dim, cfg.depth, cfg.width).to(dev)
    params = list(model.parameters())
    inv, inv_true = None, None
    if cfg.inverse:                      # unknown PDE coefficient, learned as log(value) with the network
        inv_true = float(getattr(pde, cfg.inv_param))
        inv = torch.nn.Parameter(torch.tensor(math.log(cfg.inv_init), dtype=torch.float32, device=dev))
        params = [{"params": params}, {"params": [inv], "lr": cfg.lr * cfg.inv_lr_mult}]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    if cfg.lr_schedule == "exp":
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, cfg.lr_final_ratio ** (1.0 / cfg.iterations))
    else:
        sched = torch.optim.lr_scheduler.StepLR(opt, cfg.lr_decay_every, cfg.lr_decay)
    gen = torch.Generator().manual_seed(int(s_icbc.generate_state(1)[0]))
    samp_seed = int(s_samp.generate_state(1)[0])
    if cfg.sampler == "uniform":
        sampler = UniformSampler(cfg, cfg.n_pool, samp_seed)
    elif cfg.sampler == "qmc":
        sampler = QMCSampler(cfg, len(pts), samp_seed)
    elif cfg.sampler == "rad":
        sampler = RADSampler(cfg, cfg.n_pool, samp_seed)
    else:
        grid = Grid(lo, hi, cfg.grid_nx, cfg.grid_nt, pts, cfg.connectivity, cfg.adjacency,
                    shift=(cfg.grid_shift_x, cfg.grid_shift_t))
        for _ in range(cfg.init_split):
            grid.split(np.arange(grid.L))
        sampler = (HAdaptiveSampler if cfg.sampler == "hadaptive" else RegionalSampler)(cfg, grid, samp_seed)

    xr, tr, Ur = pde.reference(cfg.data_dir)
    xr_t = torch.tensor(xr, dtype=torch.float32, device=dev)
    tr_t = torch.tensor(tr, dtype=torch.float32, device=dev)
    band = None
    if isinstance(pde, VCMS) and cfg.sampler == "regional":
        band = np.abs(pts[:, 0] - pde.path(pts[:, 1])) <= 3 * pde.P["sigma"]

    obs = make_obs(cfg, xr, tr, Ur, dev) if inv is not None else None

    def set_param():
        if inv is not None:
            setattr(pde, cfg.inv_param, inv.exp())

    use_curv = cfg.lambda_c > 0
    vpts = torch.tensor(np.random.default_rng(s_val).uniform(lo, hi, size=(4096, 2)), dtype=torch.float32, device=dev)

    def val_residual():
        # held-out mean squared residual: the tuning criterion (never uses the reference solution)
        r2, _ = pde.residual(model, vpts[:, 0].clone(), vpts[:, 1].clone())
        return float(r2.detach().mean().item())

    def residual_fn(idx):
        x, t = pool[idx, 0].clone(), pool[idx, 1].clone()
        r2, c2 = pde.residual(model, x, t, curvature=use_curv)
        return r2.detach().cpu().numpy().astype(np.float64), (c2.detach().cpu().numpy().astype(np.float64) if c2 is not None else None)

    grad_fn, gen_dir = None, None
    if cfg.energy_mode == "gradnorm":    # notebook 17c: loss-gradient norm at the probes by random-direction differences
        gen_dir = torch.Generator().manual_seed(int(np.random.SeedSequence(cfg.seed).spawn(9)[8].generate_state(1)[0]))

        def grad_fn(idx):
            return fd_grad_norm(model, pde, pool[idx, 0], pool[idx, 1], gen_dir, cfg.gn_dirs, cfg.gn_eps)

    def predict():
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(xr_t[i:i + 65536], tr_t[i:i + 65536]) for i in range(0, len(xr_t), 65536)]).cpu().numpy()
        model.train()
        return pred

    def evaluate():
        return error_metrics(predict(), Ur)

    # --- state (possibly resumed)
    step, train_time, train_evals, probe_evals = 0, 0.0, 0, 0
    losses = np.zeros(cfg.iterations, np.float32)
    times = np.zeros(cfg.iterations, np.float64)
    rows, best = [], {"l2re": np.inf}
    ckpt_path = os.path.join(out, "ckpt.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        sampler.load_state_dict(ck["sampler"]); gen.set_state(ck["gen"])
        if inv is not None:
            inv.data.copy_(ck["inv"].to(dev))
        if gen_dir is not None:
            gen_dir.set_state(ck["gen_dir"])
        step, train_time, train_evals, probe_evals = ck["step"], ck["train_time"], ck["train_evals"], ck["probe_evals"]
        losses[:step], times[:step] = ck["losses"][:step], ck["times"][:step]
        rows, best = ck["rows"], ck["best"]
        log(f"[{cfg.exp_id}/{cfg.setting}/seed{cfg.seed}] resumed at step {step}")

    def save_ckpt():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        sampler=sampler.state_dict(), gen=gen.get_state(), step=step, train_time=train_time,
                        train_evals=train_evals, probe_evals=probe_evals, losses=losses[:step], times=times[:step],
                        rows=rows, best=best, inv=(inv.detach().cpu() if inv is not None else None),
                        gen_dir=(gen_dir.get_state() if gen_dir is not None else None)), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def write_log():
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(out, "log.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    snaps = {}
    while step < cfg.iterations:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        set_param()
        if step % cfg.K == 0:
            probe_evals += sampler.refresh(step, residual_fn, grad_fn) if grad_fn else sampler.refresh(step, residual_fn)
        ev = sampler.grid_event(step)
        idx, w = sampler.sample(cfg.batch_size, step)
        x, t = pool[idx, 0].clone(), pool[idx, 1].clone()
        r2, _ = pde.residual(model, x, t)
        loss_pde = (torch.tensor(w, dtype=torch.float32, device=dev) * r2).mean()
        ic, bc = pde.ic_bc_loss(model, cfg.n_ic, cfg.n_bc, gen, dev)
        loss = loss_pde + cfg.w_ic * ic + cfg.w_bc * bc
        if obs is not None:
            loss_obs = ((model(obs[0], obs[1]) - obs[2]) ** 2).sum(-1).mean()
            loss = loss + cfg.w_obs * loss_obs
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        losses[step] = loss.item()
        train_time += time.perf_counter() - t0
        times[step] = train_time
        train_evals += cfg.batch_size
        step += 1
        if ev.get("n_split"):
            snaps[f"grid_split_step{step - 1}"] = sampler.snapshot()
        if step % cfg.eval_every == 0 or step == cfg.iterations:
            m = evaluate()
            set_param()
            m["val_residual"] = val_residual()
            if inv is not None:
                v = float(inv.detach().exp().item())
                m.update(obs_loss=float(loss_obs.item()), **{cfg.inv_param: v, "param_err": abs(v - inv_true) / inv_true})
            row = dict(step=step, train_loss=float(losses[step - 1]), pde_loss=float(loss_pde.item()), ic_loss=float(ic.item()),
                       bc_loss=float(bc.item()), **m, probe_evals=probe_evals, train_evals=train_evals,
                       wall_clock_s=round(train_time, 3), lr=sched.get_last_lr()[0])
            row.update(sampler.diagnostics())
            if band is not None:
                row.update(vcms_diagnostics(sampler, pde, band))
            rows.append(row)
            if m["l2re"] < best["l2re"]:
                best = dict(m, step=step)
            if not np.isfinite(losses[step - 1]):
                log(f"[{cfg.exp_id}/{cfg.setting}/seed{cfg.seed}] non-finite loss at step {step}; stopping")
                break
        if cfg.sampler in ("regional", "hadaptive") and (step % cfg.snapshot_every == 0 or step == cfg.iterations):
            snaps[f"grid_step{step}"] = sampler.snapshot()
        if step % cfg.ckpt_every == 0 and step < cfg.iterations:
            write_log(); save_ckpt()
            for k, v in snaps.items():
                np.savez_compressed(os.path.join(out, k + ".npz"), **v)
            snaps = {}
            if cfg.stop_after and step >= cfg.stop_after:
                return {"stopped_at": step}

    write_log()
    for k, v in snaps.items():
        np.savez_compressed(os.path.join(out, k + ".npz"), **v)
    np.savez_compressed(os.path.join(out, "steps.npz"), loss=losses[:step], time=times[:step])
    last = rows[-1] if rows else {}
    pred = predict()
    err = np.sqrt(((pred - Ur) ** 2).sum(-1))
    np.savez_compressed(os.path.join(out, "pred_final.npz"), x=xr, t=tr, pred=pred.astype(np.float32), ref=Ur.astype(np.float32))
    torch.save(model.state_dict(), os.path.join(out, "model_final.pth"))
    tail = rows[-max(1, len(rows) // 5):]
    keys = ("l2re", "mae", "me", "val_residual") + (("param_err",) if inv is not None else ())
    robust = {k: float(np.median([r[k] for r in tail])) for k in keys} if rows else {}
    final = dict(exp_id=cfg.exp_id, setting=cfg.setting, seed=cfg.seed, steps=step,
                 final={k: last.get(k) for k in ("l2re", "mae", "me", "val_residual")}, best=best,
                 robust_last20=robust, me_location={"x": float(xr[err.argmax()]), "t": float(tr[err.argmax()])},
                 wall_clock_s=train_time, train_evals=train_evals, probe_evals=probe_evals,
                 iso_loss=iso_accuracy(losses[:step], times[:step]),
                 grid={k: last.get(k) for k in ("leaf_count", "max_depth", "split_total", "merge_total", "refined_area_frac",
                                               "split_x", "split_t", "split_xt", "max_lx", "max_lt", "gate_blocked", "merge_similar_total",
                                               "mass_refined", "top10_share", "band_precision", "band_recall",
                                               "mass_in_band", "centroid_err", "stale_probed", "age_median", "age_gt10", "age_max",
                                               "bh_adapts", "bh_rounds", "bh_above_tol", "bh_max_depth")},
                 device=str(dev), gpu=(torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor()),
                 code_version=__version__)
    if inv is not None:
        final["inverse"] = dict(param=cfg.inv_param, true=inv_true, init=cfg.inv_init, final=last.get(cfg.inv_param),
                                err_final=last.get("param_err"), err_med=robust.get("param_err"),
                                n_obs=cfg.n_obs, obs_noise=cfg.obs_noise)
    with open(final_path, "w") as f:
        json.dump(final, f, indent=2, default=float)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return final
