"""One B4 unit: one block of 64 retain-refresh trajectories, every memory setting, the
pre-declared interval and bias-correction methods. Imports the frozen predecessor generator
read-only. Operation OPTION-B-FINISH-20261010; FINAL protocol B4."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

PREDECESSOR_REL = "studies/2026-09-04_vps_dependence/probe.py"
MASTER_SEED = 20261010
BOOT_B = 200
Z975 = 1.959963984540054
SUPPORT_MARGIN = 0.025
SUPPORT_COUNT = 5
UNDEFINED_MARGIN = 1e-12
LENGTH = 2500
REPLICATES = 64
WINDOWS = (20, 40, 100, 200, 500)
FAMILIES = ("mbb_andrews", "mbb_cuberoot", "stationary_andrews")


def load_base(project: Path):
    spec = importlib.util.spec_from_file_location("frozen_dependence_probe", project / PREDECESSOR_REL)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.CFG = {"prevalences": [0.5, 0.2, 0.05], "middle_masses": [0.2, 0.2, 0.1], "scores": [0.01, 0.25, 0.9],
                "rhos": [0.0, 0.3, 0.6, 0.9], "windows": list(WINDOWS), "length": LENGTH, "replicates_per_block": REPLICATES,
                "margin": UNDEFINED_MARGIN, "master_seed": MASTER_SEED}
    return base


def functional(theta):
    a, b, c = theta[..., 0], theta[..., 1], theta[..., 2]
    good = (a > UNDEFINED_MARGIN) & (a < 1 - UNDEFINED_MARGIN) & (b > UNDEFINED_MARGIN) & (b < 1 - UNDEFINED_MARGIN)
    aa, bb = np.where(good, a, 0.5), np.where(good, b, 0.5)
    out = (c - aa * bb) / np.sqrt(aa * (1 - aa) * bb * (1 - bb))
    return np.where(good, out, np.nan), good


def gradient(theta):
    a, b, c = theta[..., 0], theta[..., 1], theta[..., 2]
    A, B = a * (1 - a), b * (1 - b)
    scale = 1 / np.sqrt(A * B)
    n = c - a * b
    return np.stack([scale * (-b + n * (2 * a - 1) / (2 * A)), scale * (-a + n * (2 * b - 1) / (2 * B)), scale], axis=-1)


def ar1_fit(u):
    """AR(1) coefficient and innovation variance of a scalar series (Yule-Walker)."""
    u = np.asarray(u, dtype=float)
    u = u - u.mean()
    denom = np.sum(u[:-1] ** 2)
    rho = float(np.sum(u[1:] * u[:-1]) / denom) if denom > 0 else 0.0
    rho = float(np.clip(rho, -0.97, 0.97))
    resid = u[1:] - rho * u[:-1]
    sigma2 = float(np.mean(resid**2)) if len(resid) else 0.0
    return rho, sigma2


def andrews_bandwidth(rho, n_eff):
    """Andrews (1991) AR(1) plug-in for the Bartlett kernel: S = 1.1447 (alpha(1) n)^(1/3),
    alpha(1) = 4 rho^2 / ((1 - rho)^2 (1 + rho)^2) for a univariate AR(1)."""
    alpha1 = 4.0 * rho**2 / (((1 - rho) ** 2) * ((1 + rho) ** 2))
    return max(1.0, 1.1447 * (alpha1 * n_eff) ** (1.0 / 3.0)) if alpha1 > 0 else 1.0


def bartlett_hac_variance(v, bandwidth):
    """Long-run variance of the weighted centered scalar series v (sum form) with Bartlett
    weights 1 - l/(S+1), l = 0..floor(S); returns the variance of sum(v)."""
    v = np.asarray(v, dtype=float)
    L = int(math.floor(bandwidth))
    total = float(np.sum(v * v))
    for lag in range(1, min(L, len(v) - 1) + 1):
        total += 2.0 * (1.0 - lag / (bandwidth + 1.0)) * float(np.sum(v[lag:] * v[:-lag]))
    return max(total, 0.0)


def memory_weights(kernel, w, length):
    if kernel == "window":
        wt = np.zeros(length)
        wt[-min(w, length):] = 1.0
    else:
        lam = (w - 1) / (w + 1)
        wt = lam ** np.arange(length - 1, -1, -1, dtype=float)
    return wt / wt.sum()


def block_indices(rng, n, block, n_boot, stationary=False):
    """Index matrix (n_boot, n) of moving-block (fixed length) or stationary (geometric
    lengths, mean block) resamples over positions 0..n-1 (non-circular for MBB, circular
    wrap for the stationary bootstrap as in Politis-Romano)."""
    if not stationary:
        nblocks = int(math.ceil(n / block))
        starts = rng.integers(0, n - block + 1, size=(n_boot, nblocks))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
        return idx
    p = 1.0 / block
    out = np.empty((n_boot, n), dtype=np.int64)
    for r in range(n_boot):
        pos = 0
        while pos < n:
            start = int(rng.integers(0, n))
            length = int(rng.geometric(p))
            length = min(length, n - pos)
            out[r, pos:pos + length] = (start + np.arange(length)) % n
            pos += length
    return out


def analyze_trajectory(z, weights, rng, w, kernel, target):
    """All methods for one trajectory (z: (T,3) observations) and one memory setting."""
    T = len(z)
    L = min(T, 8 * w)
    wt = weights[-L:]
    wt = wt / wt.sum()
    zz = z[-L:]
    theta = wt @ zz
    raw, valid = functional(theta[None, :])
    raw, valid = float(raw[0]), bool(valid[0])
    ess = float(1.0 / np.sum(wt * wt))
    a, b = theta[0], theta[1]
    support = valid and min(a, 1 - a, b, 1 - b) >= SUPPORT_MARGIN and min(b, 1 - b) * ess >= SUPPORT_COUNT
    out = {"raw": raw, "valid": valid, "support": bool(support), "ess": ess, "L": int(L)}
    if not valid:
        for name in ("iid", "hac_l1", "hac_andrews"):
            out[name] = (np.nan, np.nan)
        out["bandwidth_andrews"] = np.nan
        out["ar1_rho"] = np.nan
        for fam in FAMILIES:
            out[fam] = {"low": np.nan, "high": np.nan, "bias": np.nan, "undefined_fraction": np.nan, "block": np.nan}
        out["iid_second_order_correction"] = np.nan
        return out
    g = gradient(theta[None, :])[0]
    u = zz @ g  # scalar linear form
    v = (u - float(wt @ u)) * wt  # weighted centered contributions, variance of sum(v) wanted
    var_iid = float(np.sum(v * v))
    bw_l1 = max(1.0, float(w) ** (1.0 / 3.0))
    var_l1 = bartlett_hac_variance(v, bw_l1)
    rho_hat, _ = ar1_fit(u)
    bw_andrews = andrews_bandwidth(rho_hat, ess)
    var_andrews = bartlett_hac_variance(v, bw_andrews)
    for name, var in (("iid", var_iid), ("hac_l1", var_l1), ("hac_andrews", var_andrews)):
        half = Z975 * math.sqrt(max(var, 0.0))
        out[name] = (raw - half, raw + half)
    out["bandwidth_andrews"] = bw_andrews
    out["ar1_rho"] = rho_hat
    # predecessor-style IID second-order correction (control)
    cov = (zz.T * wt) @ zz - np.outer(theta, theta)
    # Hessian from the frozen predecessor formula
    aa, bb, cc = theta
    A, B = aa * (1 - aa), bb * (1 - bb)
    gsc, n = 1 / math.sqrt(A * B), cc - aa * bb
    ra, rb = (2 * aa - 1) / (2 * A), (2 * bb - 1) / (2 * B)
    da, db = 0.5 / aa**2 + 0.5 / (1 - aa) ** 2, 0.5 / bb**2 + 0.5 / (1 - bb) ** 2
    H = np.array([[gsc * (n * (ra**2 + da) - 2 * bb * ra), gsc * (n * ra * rb - bb * rb - aa * ra - 1), gsc * ra],
                  [gsc * (n * ra * rb - bb * rb - aa * ra - 1), gsc * (n * (rb**2 + db) - 2 * aa * rb), gsc * rb],
                  [gsc * ra, gsc * rb, 0.0]])
    out["iid_second_order_correction"] = float(0.5 * np.trace(H @ cov) / ess)
    block_a = max(2, int(math.ceil(1.1447 * (max(4.0 * rho_hat**2 / (((1 - rho_hat) ** 2) * ((1 + rho_hat) ** 2)), 1e-12) * ess) ** (1.0 / 3.0))))
    block_c = max(2, int(math.ceil(ess ** (1.0 / 3.0))))
    for fam, block, stationary in (("mbb_andrews", block_a, False), ("mbb_cuberoot", block_c, False), ("stationary_andrews", block_a, True)):
        block = min(block, L)
        idx = block_indices(rng, L, block, BOOT_B, stationary=stationary)
        zb = zz[idx]  # (B, L, 3)
        thetas = np.einsum("l,bli->bi", wt, zb)
        fs, oks = functional(thetas)
        defined = fs[oks]
        if len(defined) >= 2:
            low, high = float(np.quantile(defined, 0.025)), float(np.quantile(defined, 0.975))
            bias = float(np.mean(defined) - raw)
        else:
            low = high = bias = np.nan
        out[fam] = {"low": low, "high": high, "bias": bias, "undefined_fraction": float(1.0 - oks.mean()), "block": int(block)}
    return out


def compute_unit(run: Path, job: dict) -> dict:
    project = run.parents[1]
    base = load_base(project)
    di, ri, block = int(job["di"]), int(job["ri"]), int(job["block"])
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, di, ri, block, 0]))
    probs, z6, mu, sigma = base.population(di)
    rho = base.CFG["rhos"][ri]
    R, T = REPLICATES, LENGTH
    fresh = rng.choice(6, size=(R, T), p=probs).astype(np.uint8)
    refresh = rng.random((R, T)) >= rho
    refresh[:, 0] = True
    indices = np.maximum.accumulate(np.where(refresh, np.arange(T), 0), axis=1)
    states = np.take_along_axis(fresh, indices, axis=1)
    target = float(functional(mu[None, :])[0][0])
    settings = [(kernel, w) for w in WINDOWS for kernel in ("window", "fading")]
    weights = {s: memory_weights(s[0], s[1], T) for s in settings}
    names = [f"{k}{w}" for k, w in settings]
    rows = []
    arrays = {key: np.full((R, len(settings)), np.nan) for key in
              ["raw", "ess", "iid_low", "iid_high", "hac_l1_low", "hac_l1_high", "hac_andrews_low", "hac_andrews_high", "bandwidth_andrews", "ar1_rho", "iid_second_order_correction"]}
    for fam in FAMILIES:
        for key in ("low", "high", "bias", "undefined_fraction", "block"):
            arrays[f"{fam}_{key}"] = np.full((R, len(settings)), np.nan)
    valid = np.zeros((R, len(settings)), dtype=bool)
    support = np.zeros((R, len(settings)), dtype=bool)
    for r in range(R):
        zr = z6[states[r]]
        for j, (kernel, w) in enumerate(settings):
            trng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, di, ri, block, r + 1, j]))
            res = analyze_trajectory(zr, weights[(kernel, w)], trng, w, kernel, target)
            valid[r, j], support[r, j] = res["valid"], res["support"]
            arrays["raw"][r, j], arrays["ess"][r, j] = res["raw"], res["ess"]
            for name in ("iid", "hac_l1", "hac_andrews"):
                arrays[f"{name}_low"][r, j], arrays[f"{name}_high"][r, j] = res[name]
            arrays["bandwidth_andrews"][r, j] = res["bandwidth_andrews"]
            arrays["ar1_rho"][r, j] = res["ar1_rho"]
            arrays["iid_second_order_correction"][r, j] = res["iid_second_order_correction"]
            for fam in FAMILIES:
                for key in ("low", "high", "bias", "undefined_fraction", "block"):
                    arrays[f"{fam}_{key}"][r, j] = res[fam][key]
    output = run / "raw" / "units" / f"{di:02d}_{ri:02d}_{block:03d}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".npz.tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, states=states, valid=valid, support=support, setting_names=np.array(names), target=np.array(target),
                            mu=mu, sigma=sigma, **arrays)
    tmp.replace(output)
    h = hashlib.sha256(output.read_bytes()).hexdigest()
    # per-setting summaries for the JSON (full arrays stay in the NPZ)
    summary = []
    for j, name in enumerate(names):
        vj = valid[:, j]
        row = {"setting": name, "kernel": settings[j][0], "w": settings[j][1], "n": int(R), "n_defined": int(vj.sum()), "support_fraction": float(support[:, j].mean())}
        for method in ("iid", "hac_l1", "hac_andrews") + FAMILIES:
            low, high = arrays[f"{method}_low"][:, j], arrays[f"{method}_high"][:, j]
            cov = (low <= target) & (high >= target) & np.isfinite(low) & np.isfinite(high)
            row[f"{method}_covered_count"] = int(cov.sum())
            row[f"{method}_mean_length_defined"] = float(np.nanmean((high - low)[vj])) if vj.any() else None
        summary.append(row)
    return {"unit": f"{di:02d}_{ri:02d}_{block:03d}", "di": di, "ri": ri, "block": block, "prevalence": base.CFG["prevalences"][di], "rho": rho,
            "output": output.relative_to(run).as_posix(), "sha256": h, "target": target, "summary": summary}
