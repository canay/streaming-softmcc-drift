"""B6 stage B (dedicated interpreter): simulate the theorem design with a new seed, evaluate
the original and refined bounds, coverage and the empirical-Bernstein comparison; apply the
pre-declared placement rule. Writes results/bound_table.csv and results/analysis.json.
Operation OPTION-B-FINISH-20261010."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent

ALPHA = 0.05
DELTA = 0.10
REPS = 400
TAU = 3000
SEED = 20261010
WINDOWS = (20, 40, 100, 200, 500)


def F(theta):
    a, b, c = theta
    den = math.sqrt(a * (1 - a) * b * (1 - b))
    return (c - a * b) / den


def gradient(theta):
    a, b, c = theta
    A, B = a * (1 - a), b * (1 - b)
    g = 1 / math.sqrt(A * B)
    n = c - a * b
    return np.array([(-b + n * (2 * a - 1) / (2 * A)) * g, (-a + n * (2 * b - 1) / (2 * B)) * g, g])


def theta_of(h, low, prevalence=0.5):
    return np.array([prevalence * h + (1 - prevalence) * low, prevalence, prevalence * h])


def draw(rng, reps, n, h, low):
    y = (rng.random((reps, n)) < 0.5).astype(float)
    p = np.where(y == 1.0, h, low)
    return p, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--constants", default=str(RUN / "results" / "hessian_bounds.json"))
    args = parser.parse_args()
    const = json.loads(Path(args.constants).read_text(encoding="utf-8"))
    theta0, theta1 = np.array(const["theta0"]), np.array(const["theta1"])
    assert np.allclose(theta0, theta_of(0.75, 0.25)) and np.allclose(theta1, theta_of(0.55, 0.45))
    g = gradient(theta1)
    assert np.allclose(g, const["gradient_at_theta1"], atol=1e-9)
    R_g = const["R_g"]
    C_delta = const["C_delta_original"]
    cells = {(r["w"], r["k"], r["kernel"]): r for r in const["cells"]}
    f1 = F(theta1)
    rng = np.random.default_rng(SEED)
    rows = []
    for w in WINDOWS:
        lam = (w - 1) / (w + 1)
        for k in sorted({max(1, w // 2), w, 2 * w}):
            p0, y0 = draw(rng, REPS, TAU, 0.75, 0.25)
            p1, y1 = draw(rng, REPS, k, 0.55, 0.45)
            p = np.concatenate([p0, p1], axis=1)
            y = np.concatenate([y0, y1], axis=1)
            for kernel in ("window", "fading"):
                if kernel == "window":
                    weights = np.zeros(TAU + k)
                    weights[-w:] = 1.0
                else:
                    weights = lam ** np.arange(TAU + k - 1, -1, -1, dtype=float)
                v = weights / weights.sum()
                ess = 1.0 / np.sum(v * v)
                cell = cells[(w, k, kernel)]
                q = cell["q_k"]
                assert abs(ess - cell["ess"]) < 1e-6, (ess, cell["ess"])
                a = (p * v).sum(axis=1)
                b = (y * v).sum(axis=1)
                c = (p * y * v).sum(axis=1)
                valid = (a >= DELTA) & (a <= 1 - DELTA) & (b >= DELTA) & (b <= 1 - DELTA)
                est = np.array([F((ai, bi, ci)) if ok else np.nan for ai, bi, ci, ok in zip(a, b, c, valid)])
                err = np.abs(est - f1)
                eps_h = math.sqrt(math.log(6.0 / ALPHA) / (2.0 * ess))
                bound_original = C_delta * (q * float(np.abs(theta0 - theta1).sum()) + 3.0 * eps_h)
                eps = cell["eps"]
                H = cell["hessian_frobenius_sup"]
                bias_term = abs(q * float(g @ (theta0 - theta1)))
                linear_term = R_g * eps
                remainder = 0.5 * H * (q * float(np.linalg.norm(theta0 - theta1)) + math.sqrt(3.0) * eps) ** 2
                bound_refined = bias_term + linear_term + remainder
                # empirical-Bernstein comparison for the window kernel (equal weights)
                eb_term = None
                if kernel == "window":
                    u = g[0] * p[:, -w:] + g[1] * y[:, -w:] + g[2] * p[:, -w:] * y[:, -w:]
                    var = u.var(axis=1, ddof=1)
                    L = math.log(8.0 / ALPHA)
                    eb = np.sqrt(2.0 * var * L / w) + 7.0 * L / (3.0 * (w - 1))
                    eb_term = float(np.max(eb))  # worst replicate; a valid data-dependent term must hold per replicate
                covered = (err <= bound_refined + 1e-12)
                rows.append({
                    "w": w, "k": k, "kernel": kernel, "q_k": q, "ess": ess, "valid_replicates": int(valid.sum()),
                    "margin_failures": int((~valid).sum()), "F_theta1": f1,
                    "bound_original": bound_original, "bound_refined": bound_refined, "bias_term": bias_term,
                    "linear_term": linear_term, "remainder_term": remainder, "hessian_sup": H, "eps": eps,
                    "eb_linear_term_window_max": eb_term, "eb_beats_hoeffding": (eb_term < linear_term) if eb_term is not None else None,
                    "coverage_refined": float(covered[valid].mean()) if valid.any() else None,
                    "max_error": float(np.nanmax(err[valid])) if valid.any() else None,
                    "median_error": float(np.nanmedian(err[valid])) if valid.any() else None,
                    "max_error_over_refined_bound": float(np.nanmax(err[valid]) / bound_refined) if valid.any() else None,
                    "refined_below_one": bool(bound_refined < 1.0),
                })
    df = pd.DataFrame(rows)
    results = RUN / "results"
    results.mkdir(exist_ok=True)
    df.to_csv(results / "bound_table.csv", index=False, lineterminator="\n")
    big = df[(df.w >= 200) & (df.k >= df.w)]
    main_text = bool((big.bound_refined < 1.0).all()) and bool((df.coverage_refined.dropna() >= 1 - ALPHA).all())
    coverage_min = float(df.coverage_refined.min())
    analysis = {
        "operation_id": "OPTION-B-FINISH-20261010", "seed": SEED, "reps": REPS, "alpha": ALPHA, "delta": DELTA,
        "placement_rule": "main_text if refined bound < 1 at w in {200, 500} for every k >= w (both kernels) and coverage >= 1 - alpha in every cell; else supplement",
        "placement": "main_text" if main_text else "supplement",
        "cells_w_ge_200_k_ge_w": big[["w", "k", "kernel", "bound_refined", "bound_original", "max_error"]].to_dict("records"),
        "min_coverage_refined": coverage_min, "all_cells_cover": bool((df.coverage_refined.dropna() >= 1 - ALPHA).all()),
        "max_ratio_error_to_refined_bound": float(df.max_error_over_refined_bound.max()),
        "refined_below_one_count": int(df.refined_below_one.sum()), "cells": int(len(df)),
        "original_bound_range": [float(df.bound_original.min()), float(df.bound_original.max())],
        "refined_bound_range": [float(df.bound_refined.min()), float(df.bound_refined.max())],
        "eb_beats_hoeffding_any": bool(df.eb_beats_hoeffding.dropna().any()),
        "margin_failure_rate": float(df.margin_failures.sum() / (df.margin_failures.sum() + df.valid_replicates.sum())),
        "R_g": R_g, "C_delta_original": C_delta, "gradient_at_theta1": g.tolist(),
    }
    (results / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in analysis.items() if k != "cells_w_ge_200_k_ge_w"}, indent=2))
    print(df[["w", "k", "kernel", "bound_original", "bound_refined", "max_error", "coverage_refined"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
