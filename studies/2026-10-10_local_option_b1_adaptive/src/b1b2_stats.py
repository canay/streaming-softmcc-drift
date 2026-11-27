"""Shared inference helpers for the B1/B2 analyses (one estimand: the seed-paired median).
Operation B1B2-PROTOCOL-20261010. BCa bootstrap with 20,000 resamples; the
90 percent and 95 percent intervals come from the same resample set; Holm; Wilcoxon
signed-rank; paired rank-biserial; unpaired Cliff's delta; SHA-256 stable seeds."""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.stats import norm, rankdata, wilcoxon

BOOT_B = 20000
MARGIN = 0.005
BASE_SEED = 20261009
MEMORY_INDEX = {"win20": 1, "win40": 2, "win100": 3, "win200": 4, "win500": 5,
                "fad20": 6, "fad40": 7, "fad100": 8, "fad200": 9, "fad500": 10, "cum": 11}


def stable_seed(*labels) -> int:
    text = "|".join(str(x) for x in labels)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def bca_median_intervals(x, b: int = BOOT_B, seed: int = 0, alphas=(0.05, 0.10)):
    """Seed-paired median with BCa intervals at the requested two-sided alphas from one
    bootstrap sample (same resampling scheme as the historical analyze_results.py)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    theta = float(np.median(x)) if n else float("nan")
    if n < 3 or np.all(x == x[0]):
        return theta, {a: (theta, theta) for a in alphas}, {"degenerate": True, "n": int(n)}
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(x, size=(b, n), replace=True), axis=1)
    prop = float(np.clip(np.mean(boot < theta), 1.0 / (2 * b), 1.0 - 1.0 / (2 * b)))
    z0 = float(norm.ppf(prop))
    jack = np.array([np.median(np.delete(x, i)) for i in range(n)])
    center = jack.mean()
    num = np.sum((center - jack) ** 3)
    den = 6.0 * np.sum((center - jack) ** 2) ** 1.5
    acc = float(num / den) if den > 0 else 0.0
    out = {}
    for a in alphas:
        qs = []
        for q in (a / 2.0, 1.0 - a / 2.0):
            z = norm.ppf(q)
            adj = norm.cdf(z0 + (z0 + z) / (1.0 - acc * (z0 + z)))
            qs.append(float(np.clip(adj, 0.0, 1.0)))
        out[a] = (float(np.quantile(boot, qs[0])), float(np.quantile(boot, qs[1])))
    return theta, out, {"degenerate": False, "n": int(n), "z0": z0, "acceleration": acc, "b": int(b), "seed": int(seed)}


def wilcoxon_p(diff) -> float:
    """Two-sided signed-rank p; 1.0 when no nonzero difference exists (no evidence) or
    when SciPy returns a non-finite value for a degenerate sample."""
    diff = np.asarray(diff, dtype=float)
    if not np.any(diff != 0):
        return 1.0
    try:
        with np.errstate(all="ignore"):
            value = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return 1.0
    return value if math.isfinite(value) else 1.0


def sanitize(obj):
    """Recursively replace non-finite floats with None and numpy scalars with Python scalars."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize(obj.tolist())
    return obj


def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    adjusted = np.empty_like(pvals)
    running = 0.0
    m = len(pvals)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_rank_biserial(diff) -> float:
    diff = np.asarray(diff, dtype=float)
    diff = diff[diff != 0]
    if not len(diff):
        return 0.0
    ranks = rankdata(np.abs(diff))
    return float((ranks[diff > 0].sum() - ranks[diff < 0].sum()) / ranks.sum())


def cliffs_delta(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not len(a) or not len(b):
        return float("nan")
    more = np.sum(a[:, None] > b[None, :])
    less = np.sum(a[:, None] < b[None, :])
    return float((more - less) / (len(a) * len(b)))


def paired_contrast(diff, seed: int, margin: float = MARGIN):
    """All statistics of one seed-paired contrast; positive differences favor the
    second-named (hypothesised better) estimator by convention of the caller."""
    diff = np.asarray(diff, dtype=float)
    theta, intervals, info = bca_median_intervals(diff, seed=seed)
    lo95, hi95 = intervals[0.05]
    lo90, hi90 = intervals[0.10]
    if not (math.isfinite(lo95) and math.isfinite(hi95) and math.isfinite(lo90) and math.isfinite(hi90)):
        lo95 = hi95 = lo90 = hi90 = float("nan")
    return {
        "n_pairs": int(len(diff)), "median": finite(theta), "mean": finite(np.mean(diff)) if len(diff) else None,
        "bca95_low": finite(lo95), "bca95_high": finite(hi95), "bca90_low": finite(lo90), "bca90_high": finite(hi90),
        "wilcoxon_p": wilcoxon_p(diff), "paired_rank_biserial": paired_rank_biserial(diff),
        "positive_count": int(np.sum(diff > 0)), "negative_count": int(np.sum(diff < 0)), "ties": int(np.sum(diff == 0)),
        "tost_equivalent_within_margin": bool(math.isfinite(lo90) and math.isfinite(hi90) and lo90 > -margin and hi90 < margin),
        "entirely_above_margin": bool(math.isfinite(lo95) and lo95 > margin), "entirely_below_margin": bool(math.isfinite(hi95) and hi95 < -margin),
        "bootstrap_seed": int(seed), "bootstrap_b": int(info.get("b", 0)), "degenerate": bool(info.get("degenerate", False)),
    }


def four_way_decision(stats: dict) -> str:
    """The pre-declared B1 kill-question rule (FINAL protocol B1 section 7)."""
    if stats["entirely_above_margin"]:
        return "adaptive_better"
    if stats["entirely_below_margin"]:
        return "fixed_better"
    if stats["tost_equivalent_within_margin"]:
        return "equivalent"
    return "inconclusive"


def superiority_label(stats: dict, holm_p: float) -> str:
    """Directional superiority rule (FINAL protocol B2 section 4)."""
    lo, hi = stats["bca95_low"], stats["bca95_high"]
    if lo is not None and lo > 0 and holm_p < 0.05:
        return "supported"
    if hi is not None and hi < 0 and holm_p < 0.05:
        return "reverse"
    return "not_supported"


def family_label(labels) -> str:
    labels = list(labels)
    if any(x == "reverse" for x in labels):
        return "reverse"
    if labels and all(x == "supported" for x in labels):
        return "supported"
    if any(x == "supported" for x in labels):
        return "partially_supported"
    return "negative"


def finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None
