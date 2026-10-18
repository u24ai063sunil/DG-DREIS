import numpy as np


def error_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    """L2RE, MAE, ME (paper Eq. 8). Two-column arrays are treated as (Re, Im) of a complex field."""
    err = np.sqrt(((pred - ref) ** 2).sum(-1))
    mag = np.sqrt((ref ** 2).sum(-1))
    return dict(l2re=float(np.linalg.norm(err) / np.linalg.norm(mag)), mae=float(err.mean()), me=float(err.max()))


def iso_accuracy(loss: np.ndarray, times: np.ndarray, thresholds=(1e-2, 1e-3, 1e-4), window=100, need=90) -> dict:
    """First step at which the loss stays below eps for >= need of `window` consecutive steps (paper Sec. 5.4)."""
    out = {}
    for eps in thresholds:
        below = (loss < eps).astype(int)
        if len(below) < window:
            out[f"{eps:g}"] = None
            continue
        c = np.convolve(below, np.ones(window, int), "valid")
        hit = np.nonzero(c >= need)[0]
        if len(hit):
            s = int(hit[0] + window - 1)
            out[f"{eps:g}"] = {"iters": s + 1, "seconds": float(times[s])}
        else:
            out[f"{eps:g}"] = None
    return out


def vcms_diagnostics(sampler, pde, band_mask: np.ndarray) -> dict:
    """Refinement/tracking diagnostics against the known source path (Sec. 12 of the solution doc)."""
    g = sampler.grid
    leaf = g.leaf_of
    refined = g.depth[leaf] > 0
    frac_in_band = np.bincount(leaf, weights=band_mask, minlength=g.L) / g.n
    out = dict(mass_in_band=float((sampler.p * frac_in_band).sum()))
    if refined.any():
        out["band_precision"] = float((refined & band_mask).sum() / refined.sum())
        out["band_recall"] = float((refined & band_mask).sum() / band_mask.sum())
    E_pt = sampler.E[leaf]
    wgt = np.maximum(E_pt - np.median(sampler.E), 0.0)
    bins = np.minimum((g.pts[:, 1] * 50).astype(int), 49)
    num = np.bincount(bins, weights=wgt * g.pts[:, 0], minlength=50)
    den = np.bincount(bins, weights=wgt, minlength=50)
    ok = den > 0
    if ok.any():
        tc = (np.arange(50) + 0.5) / 50
        out["centroid_err"] = float(np.abs(num[ok] / den[ok] - pde.path(tc[ok])).mean())
    return out
