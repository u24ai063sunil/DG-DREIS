"""Notebook 14b: L-BFGS polishing of a finished run (inverse problems; Raissi et al. 2019 finish with L-BFGS).

The source run (`polish_from`, same setting/seed/out_dir) provides the trained network, the learned coefficient and
its sampler's final distribution. A fixed collocation set of `n_colloc` points is drawn once from that distribution
(regions by their final probability p, uniform inside each region; uniform sampler: uniform in the domain) and
importance-weighted exactly as in training (w = (density)^-tau, normalised to mean 1). IC/BC points and observations
are fixed too, so the loss is deterministic, as L-BFGS needs. The sampler therefore acts only through where the
fixed residual points lie.
"""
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
from .metrics import error_metrics
from .model import MLP
from .pdes import make_pde


def collocation(src_cfg: RunConfig, src_dir: str, n: int, seed: int, lo, hi):
    """Points (n, 2) and weights (n,) drawn from the source run's final sampling distribution."""
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(7)[6])
    snap = os.path.join(src_dir, f"grid_step{src_cfg.iterations}.npz")
    if src_cfg.sampler == "uniform":
        return rng.uniform(lo, hi, size=(n, 2)), np.ones(n)
    z = np.load(snap)
    p = z["p"] / z["p"].sum()
    w_, h_ = z["x1"] - z["x0"], z["t1"] - z["t0"]
    r = rng.choice(len(p), size=n, p=p)
    u = rng.random((n, 2))
    pts = np.stack([z["x0"][r] + w_[r] * u[:, 0], z["t0"][r] + h_[r] * u[:, 1]], 1)
    dens = p[r] / (w_[r] * h_[r])                            # sampling density at the point
    w = (dens + src_cfg.eps) ** (-src_cfg.tau_max)
    return pts, w / w.mean()


def polish(cfg: RunConfig, log=print) -> dict:
    from .trainer import _device, make_obs, run_dir
    out = run_dir(cfg)
    final_path = os.path.join(out, "final.json")
    if os.path.exists(final_path):
        with open(final_path) as f:
            return json.load(f)
    src = os.path.join(cfg.out_dir, cfg.polish_from, cfg.setting, f"seed{cfg.seed}")
    for f in ("final.json", "config.json", "model_final.pth"):
        if not os.path.exists(os.path.join(src, f)):
            raise FileNotFoundError(f"polish source missing: {os.path.join(src, f)} (attach the source runs)")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        f.write(cfg.dumps())
    with open(os.path.join(src, "final.json")) as f:
        sf = json.load(f)
    with open(os.path.join(src, "config.json")) as f:
        scfg = RunConfig.from_dict(json.load(f))
    dev = _device(cfg)

    pde = make_pde(cfg.setting, cfg.ac_form)
    model = MLP(pde.lo, pde.hi, pde.out_dim, cfg.depth, cfg.width).to(dev)
    model.load_state_dict(torch.load(os.path.join(src, "model_final.pth"), map_location=dev))
    params = list(model.parameters())
    inv, inv_true = None, None
    if cfg.inverse:
        inv_true = float(getattr(pde, cfg.inv_param))
        inv = torch.nn.Parameter(torch.tensor(math.log(sf["inverse"]["final"]), dtype=torch.float32, device=dev))
        params.append(inv)

    xr, tr, Ur = pde.reference(cfg.data_dir)
    xr_t = torch.tensor(xr, dtype=torch.float32, device=dev)
    tr_t = torch.tensor(tr, dtype=torch.float32, device=dev)
    obs = make_obs(cfg, xr, tr, Ur, dev) if inv is not None else None
    pts, w = collocation(scfg, src, cfg.n_colloc, cfg.seed, np.array(pde.lo), np.array(pde.hi))
    xc, tc = (torch.tensor(pts[:, k], dtype=torch.float32, device=dev) for k in (0, 1))
    wc = torch.tensor(w, dtype=torch.float32, device=dev)
    gen = torch.Generator()
    icbc_seed = int(np.random.SeedSequence(cfg.seed).spawn(8)[7].generate_state(1)[0])

    def losses():
        if inv is not None:
            setattr(pde, cfg.inv_param, inv.exp())
        r2, _ = pde.residual(model, xc.clone(), tc.clone())
        gen.manual_seed(icbc_seed)                           # same IC/BC points at every evaluation
        ic, bc = pde.ic_bc_loss(model, cfg.n_ic, cfg.n_bc, gen, dev)
        lp = (wc * r2).mean()
        lo_ = ((model(obs[0], obs[1]) - obs[2]) ** 2).sum(-1).mean() if obs is not None else torch.zeros((), device=dev)
        return lp + cfg.w_ic * ic + cfg.w_bc * bc + cfg.w_obs * lo_, lp, lo_

    def closure():
        opt.zero_grad(set_to_none=True)
        loss, _, _ = losses()
        loss.backward()
        return loss

    def predict():
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(xr_t[i:i + 65536], tr_t[i:i + 65536]) for i in range(0, len(xr_t), 65536)]).cpu().numpy()
        model.train()
        return pred

    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=cfg.lbfgs_chunk, history_size=50, tolerance_grad=1e-9,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")
    rows, t_total, n_iter = [], 0.0, 0

    def record():
        loss, lp, lo_ = losses()
        m = error_metrics(predict(), Ur)
        row = dict(step=scfg.iterations + n_iter, lbfgs_iter=n_iter, loss=float(loss.item()), pde_loss=float(lp.item()),
                   obs_loss=float(lo_.item()), **m, wall_clock_s=round(t_total, 3))
        if inv is not None:
            v = float(inv.detach().exp().item())
            row.update(**{cfg.inv_param: v, "param_err": abs(v - inv_true) / inv_true})
        rows.append(row)
        return row

    start = record()
    good = ({k: v.detach().clone() for k, v in model.state_dict().items()}, inv.detach().clone() if inv is not None else None)
    stop = ""
    while n_iter < cfg.lbfgs_iters:
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.param_groups[0]["max_iter"] = min(cfg.lbfgs_chunk, cfg.lbfgs_iters - n_iter)
        opt.step(closure)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_total += time.perf_counter() - t0
        done = opt.state[opt._params[0]].get("n_iter", 0)
        progressed, n_iter = done > n_iter, done
        row = record()
        if not np.isfinite(row["loss"]):
            model.load_state_dict(good[0])
            if inv is not None:
                inv.data.copy_(good[1])
            rows.pop(); stop = "non-finite loss: restored the last good chunk"
            break
        good = ({k: v.detach().clone() for k, v in model.state_dict().items()}, inv.detach().clone() if inv is not None else None)
        if not progressed or len(rows) >= 2 and rows[-1]["loss"] >= rows[-2]["loss"]:
            stop = "converged (no further decrease)"
            break
    log(f"[{cfg.exp_id}/{cfg.setting}/seed{cfg.seed}] L-BFGS {n_iter} iterations, {t_total:.0f}s; {stop or 'budget used'}")

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out, "log.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    pred = predict()
    np.savez_compressed(os.path.join(out, "pred_final.npz"), x=xr, t=tr, pred=pred.astype(np.float32), ref=Ur.astype(np.float32))
    torch.save(model.state_dict(), os.path.join(out, "model_final.pth"))
    last = rows[-1]
    tail = rows[-max(1, len(rows) // 5):]
    rk = ("l2re", "mae", "me") + (("param_err",) if inv is not None else ())
    final = dict(exp_id=cfg.exp_id, setting=cfg.setting, seed=cfg.seed, steps=last["step"],
                 final={k: last.get(k) for k in ("l2re", "mae", "me")}, best=dict(min(rows, key=lambda r: r["l2re"])),
                 robust_last20={k: float(np.median([r[k] for r in tail])) for k in rk},
                 wall_clock_s=t_total, train_evals=sf.get("train_evals"), probe_evals=sf.get("probe_evals"), grid=sf.get("grid"),
                 polish=dict(source=cfg.polish_from, lbfgs_iters=n_iter, stop=stop or "budget used", n_colloc=cfg.n_colloc,
                             start_l2re=start["l2re"], start_param_err=start.get("param_err"),
                             source_wall_clock_s=sf.get("wall_clock_s")),
                 device=str(dev), gpu=(torch.cuda.get_device_name(dev) if dev.type == "cuda" else platform.processor()),
                 code_version=__version__)
    if inv is not None:
        final["inverse"] = dict(param=cfg.inv_param, true=inv_true, init=sf["inverse"]["final"], final=last.get(cfg.inv_param),
                                err_final=last.get("param_err"), err_med=final["robust_last20"]["param_err"],
                                n_obs=cfg.n_obs, obs_noise=cfg.obs_noise)
    with open(final_path, "w") as f:
        json.dump(final, f, indent=2, default=float)
    return final
