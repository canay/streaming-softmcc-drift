"""One B2 synthetic unit: stream generation, fixed estimators in three metric families,
per-unit endpoint rows. Operation B1B2-PROTOCOL-20261010; FINAL protocol B2."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from b1b2_estimators import (
    JOINT_MAPS, WINDOWS, ap_cumulative, ap_positions, ap_window, apply_calibration_map,
    hard_mcc, hard_probabilities, matched_lambda, run_traces, soft_mcc, weighted_ap,
)
from memsoftmcc_matched import atomic_npz, make_synthetic, sha256_file

HORIZON = 1000
TAIL = 1000
D = 10
ARMS = ("abrupt", "gradual", "recurring", "stationary", "joint_under", "joint_over", "joint_shift")


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def parse_method(name: str):
    if name == "cum":
        return "cumulative", 0, 1.0
    w = int(name[3:])
    return ("window" if name.startswith("win") else "fading"), w, matched_lambda(w)


def concept_vector(seed: int):
    """First draw of the generator: the concept vector, recomputed independently."""
    rng = np.random.default_rng(int(seed))
    return rng.normal(size=D)


def finite_or_none(x):
    x = float(x)
    return x if math.isfinite(x) else None


def endpoint_rows(arm, regime, seed, family, traces, target, eval_start, batch_full):
    rows = []
    for name, trace in traces.items():
        kernel, w, lam = parse_method(name)
        segment = trace[eval_start:eval_start + HORIZON]
        tail = trace[-TAIL:]
        defined = np.isfinite(segment)
        tail_mean = float(np.nanmean(tail)) if np.isfinite(tail).any() else float("nan")
        rows.append({
            "arm": arm, "regime": regime, "seed": int(seed), "family": family,
            "estimator": name, "kernel": kernel, "w": int(w), "lambda": float(lam),
            "target": finite_or_none(target),
            "mate": finite_or_none(np.mean(np.abs(segment[defined] - target))) if defined.any() else None,
            "mate_undefined_count": int((~defined).sum()),
            "mate_positions": int(len(segment)),
            "tail_gap": finite_or_none(abs(tail_mean - target)),
            "trace_sd": finite_or_none(np.nanstd(tail)) if np.isfinite(tail).any() else None,
            "undefined_rate": float(np.mean(~np.isfinite(trace))),
            "stationary_abs_dev": finite_or_none(abs(tail_mean - batch_full)),
            "eval_start": int(eval_start),
        })
    return rows


def compute_unit(run: Path, job: dict) -> dict:
    arm, seed = job["arm"], int(job["seed"])
    assert arm in ARMS, arm
    regime = "abrupt" if arm.startswith("joint") else arm
    p, y, t0, eval_start, meta = make_synthetic(regime, seed)
    map_params = None
    if arm.startswith("joint"):
        map_params = dict(JOINT_MAPS[arm])
        p = apply_calibration_map(p, t0, map_params["g"], map_params["b0"])
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(p)

    soft = run_traces(p, y, windows=WINDOWS)
    hard = run_traces(hard_probabilities(p), y, windows=WINDOWS)
    names = list(soft)
    target_soft = soft_mcc(y[eval_start:], p[eval_start:])
    target_hard = hard_mcc(y[eval_start:], p[eval_start:])
    target_ap = weighted_ap(y[eval_start:].astype(int), p[eval_start:])
    batch_full_soft = soft_mcc(y, p)
    batch_full_hard = hard_mcc(y, p)

    rows = []
    rows += endpoint_rows(arm, regime, seed, "soft_mcc", soft, target_soft, eval_start, batch_full_soft)
    rows += endpoint_rows(arm, regime, seed, "hard_mcc", hard, target_hard, eval_start, batch_full_hard)

    positions = ap_positions(eval_start, HORIZON, 10)
    ap_cum = np.asarray([ap_cumulative(p, y, t) for t in positions], dtype=float)
    ap_win = np.vstack([[ap_window(p, y, t, w) for t in positions] for w in WINDOWS])
    ap_traces = {"cum": ap_cum}
    for k, w in enumerate(WINDOWS):
        ap_traces[f"win{w}"] = ap_win[k]
    for name, values in ap_traces.items():
        kernel, w, lam = parse_method(name)
        defined = np.isfinite(values)
        rows.append({
            "arm": arm, "regime": regime, "seed": seed, "family": "ap",
            "estimator": name, "kernel": kernel, "w": int(w), "lambda": float(lam),
            "target": finite_or_none(target_ap),
            "mate": finite_or_none(np.mean(np.abs(values[defined] - target_ap))) if defined.any() and math.isfinite(target_ap) else None,
            "mate_undefined_count": int((~defined).sum()),
            "mate_positions": int(len(values)),
            "tail_gap": None, "trace_sd": None,
            "undefined_rate": float(np.mean(~defined)),
            "stationary_abs_dev": None,
            "eval_start": int(eval_start),
        })

    output = run / "raw" / "units" / f"{arm}_{seed}.npz"
    metadata = {"arm": arm, "regime": regime, "seed": seed, "t0": int(t0), "eval_start": int(eval_start),
                "generator_meta": meta, "map": map_params, "n": int(n), "windows": list(WINDOWS)}
    atomic_npz(
        output, p=p, y=y, t0=np.array(t0), eval_start=np.array(eval_start),
        method_names=np.array(names), soft_traces=np.vstack([soft[k] for k in names]),
        hard_traces=np.vstack([hard[k] for k in names]), ap_positions=np.asarray(positions),
        ap_cum=ap_cum, ap_win=ap_win, metadata_json=np.array(json.dumps(metadata)),
    )
    return {
        "unit": f"{arm}_{seed}", "arm": arm, "regime": regime, "seed": seed,
        "output": output.relative_to(run).as_posix(), "sha256": sha256_file(output).lower(),
        "p_sha256": digest(p), "y_sha256": digest(y), "t0": int(t0), "eval_start": int(eval_start),
        "concept_w_a": concept_vector(seed).tolist(), "flip": meta["flip"],
        "first_p": float(p[0]), "first_y": float(y[0]), "map": map_params,
        "targets": {"soft_mcc": finite_or_none(target_soft), "hard_mcc": finite_or_none(target_hard),
                    "ap": finite_or_none(target_ap), "batch_full_soft": finite_or_none(batch_full_soft)},
        "rows": rows,
    }
