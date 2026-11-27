"""One B1 unit: synthetic (new estimators on the B2 stream set, identity-checked) or
ordered (new estimators on the stored historical prequential arrays).
Operation B1B2-PROTOCOL-20261010; FINAL protocol B1."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from b1b2_estimators import WINDOWS, matched_lambda, run_new_traces, run_traces, soft_mcc
from memsoftmcc_matched import atomic_npz, make_synthetic, sha256_file

HORIZON = 1000
TAIL = 1000
WIDTH_CHECKPOINTS = (250, 500, 1000)
ORDERED_HORIZON = 500
ORDERED_STRIDE = 500
ORDERED_WARMUP = 500


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def finite_or_none(x):
    x = float(x)
    return x if math.isfinite(x) else None


def parse_method(name: str):
    if name == "cum":
        return "cumulative", 0, 1.0
    if name.startswith("win") or name.startswith("fad"):
        w = int(name[3:])
        return ("window" if name.startswith("win") else "fading"), w, matched_lambda(w)
    if name.startswith("adwin"):
        return "adwin", 0, float(name[5:])
    return name, 0, float("nan")


def synthetic_rows(regime, seed, t0, eval_start, traces, widths, alarms, target):
    rows = []
    n = None
    for name, trace in traces.items():
        n = len(trace)
        kernel, w, param = parse_method(name)
        segment = trace[eval_start:eval_start + HORIZON]
        tail = trace[-TAIL:]
        defined = np.isfinite(segment)
        tail_mean = float(np.nanmean(tail)) if np.isfinite(tail).any() else float("nan")
        row = {
            "regime": regime, "seed": int(seed), "estimator": name, "kernel": kernel,
            "w": int(w), "param": float(param) if math.isfinite(param) else None,
            "target": finite_or_none(target),
            "mate": finite_or_none(np.mean(np.abs(segment[defined] - target))) if defined.any() else None,
            "mate_undefined_count": int((~defined).sum()),
            "tail_gap": finite_or_none(abs(tail_mean - target)),
            "trace_sd": finite_or_none(np.nanstd(tail)) if np.isfinite(tail).any() else None,
            "undefined_rate": float(np.mean(~np.isfinite(trace))),
            "eval_start": int(eval_start), "t0": int(t0),
        }
        if name in widths:
            width = widths[name]
            for k in WIDTH_CHECKPOINTS:
                idx = eval_start + k - 1
                row[f"width_at_{k}"] = int(width[idx]) if idx < len(width) else None
            row["width_final"] = int(width[-1])
        if name in alarms and kernel != "adwin":
            a = alarms[name]
            after = a[a > t0]
            row["n_alarms"] = int(len(a))
            row["alarms_before_t0"] = int((a <= t0).sum())
            row["first_alarm_delay_after_t0"] = int(after[0] - t0) if len(after) else None
        rows.append(row)
    return rows


def compute_synthetic(run: Path, job: dict) -> dict:
    regime, seed = job["regime"], int(job["seed"])
    p, y, t0, eval_start, meta = make_synthetic(regime, seed)
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    p_hash, y_hash = digest(p), digest(y)
    if p_hash != job["expected_p_sha256"] or y_hash != job["expected_y_sha256"]:
        raise RuntimeError(f"stream identity mismatch for {regime}_{seed}")
    fixed = run_traces(p, y, windows=WINDOWS)
    new, widths, alarms = run_new_traces(p, y)
    target = soft_mcc(y[eval_start:], p[eval_start:])
    traces = {**fixed, **new}
    rows = synthetic_rows(regime, seed, t0, eval_start, traces, widths, alarms, target)
    names = list(traces)
    output = run / "raw" / "units" / f"{regime}_{seed}.npz"
    metadata = {"regime": regime, "seed": seed, "t0": int(t0), "eval_start": int(eval_start),
                "generator_meta": meta, "fixed_names": list(fixed), "new_names": list(new)}
    atomic_npz(
        output, p=p, y=y, t0=np.array(t0), eval_start=np.array(eval_start),
        method_names=np.array(names), traces=np.vstack([traces[k] for k in names]),
        width_names=np.array(list(widths)), widths=np.vstack([widths[k] for k in widths]),
        alarms_json=np.array(json.dumps({k: v.tolist() for k, v in alarms.items()})),
        metadata_json=np.array(json.dumps(metadata)),
    )
    fixed_mate = {name: row["mate"] for row in rows for name in [row["estimator"]] if name in fixed}
    return {
        "unit": f"{regime}_{seed}", "kind": "synthetic", "regime": regime, "seed": seed,
        "output": output.relative_to(run).as_posix(), "sha256": sha256_file(output).lower(),
        "p_sha256": p_hash, "y_sha256": y_hash, "identity_check": "pass",
        "fixed_mate_for_crosscheck": fixed_mate, "rows": rows,
        "n_cuts": {k: int(np.sum(np.diff(widths[k]) < 0)) for k in widths},
    }


def _load_json_array(npz, key):
    return json.loads(str(npz[key].item()))


def compute_ordered(run: Path, job: dict) -> dict:
    path = run.parents[1] / job["path"]
    if sha256_file(path).lower() != job["expected_sha256"]:
        raise RuntimeError(f"ordered input hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as dat:
        p = np.asarray(dat["p"], dtype=float)
        y = np.asarray(dat["y"], dtype=float)
        stored_names = list(dat["method_names"].astype(str))
        stored_traces = np.asarray(dat["traces"], dtype=float)
        meta = _load_json_array(dat, "metadata_json")
    dataset, learner = job["dataset"], job["learner"]
    fixed = run_traces(p, y, windows=WINDOWS)
    recomputed = np.vstack([fixed[k] for k in stored_names])
    equal = np.array_equal(np.isfinite(recomputed), np.isfinite(stored_traces)) and np.allclose(
        np.nan_to_num(recomputed, nan=-9.0), np.nan_to_num(stored_traces, nan=-9.0), rtol=0.0, atol=0.0)
    if not equal:
        raise RuntimeError(f"fixed-estimator traces differ from the stored historical traces: {path.name}")
    new, widths, alarms = run_new_traces(p, y)
    traces = {**fixed, **new}
    names = list(traces)
    first_anchor = max(WINDOWS)
    anchor_rows, summary_rows = [], []
    anchors = list(range(first_anchor, len(p) - ORDERED_HORIZON + 1, ORDERED_STRIDE))
    targets = {a: soft_mcc(y[a:a + ORDERED_HORIZON], p[a:a + ORDERED_HORIZON]) for a in anchors}
    for name in names:
        kernel, w, param = parse_method(name)
        gaps = []
        for a in anchors:
            current = float(traces[name][a - 1])
            target = targets[a]
            gap = abs(current - target) if (math.isfinite(current) and math.isfinite(target)) else float("nan")
            gaps.append(gap)
            anchor_rows.append({
                "dataset": dataset, "learner": learner, "anchor": int(a + ORDERED_WARMUP),
                "estimator": name, "kernel": kernel, "w": int(w),
                "param": float(param) if math.isfinite(param) else None,
                "current_value": finite_or_none(current), "future_target": finite_or_none(target),
                "future_gap": finite_or_none(gap),
            })
        gaps = np.asarray(gaps, dtype=float)
        valid = np.isfinite(gaps)
        summary = {
            "dataset": dataset, "learner": learner, "estimator": name, "kernel": kernel, "w": int(w),
            "param": float(param) if math.isfinite(param) else None,
            "n_anchors": int(len(anchors)), "n_valid_anchors": int(valid.sum()),
            "mean_future_gap": finite_or_none(np.mean(gaps[valid])) if valid.any() else None,
            "median_future_gap": finite_or_none(np.median(gaps[valid])) if valid.any() else None,
            "undefined_trace_rate": float(np.mean(~np.isfinite(traces[name]))),
            "eligible": bool(valid.sum() >= max(2, math.ceil(0.5 * len(anchors)))),
        }
        if name in widths:
            summary["width_final"] = int(widths[name][-1])
            summary["median_width"] = float(np.median(widths[name]))
        if name in alarms and kernel != "adwin":
            summary["n_alarms"] = int(len(alarms[name]))
        summary_rows.append(summary)
    output = run / "raw" / "units" / f"{dataset}_{learner}.npz"
    metadata = {"dataset": dataset, "learner": learner, "source": path.as_posix(),
                "source_sha256": job["expected_sha256"], "historical_meta": meta,
                "warmup_offset_in_anchor": ORDERED_WARMUP, "n": int(len(p))}
    atomic_npz(
        output, p=p, y=y, method_names=np.array(names), traces=np.vstack([traces[k] for k in names]),
        width_names=np.array(list(widths)), widths=np.vstack([widths[k] for k in widths]),
        alarms_json=np.array(json.dumps({k: v.tolist() for k, v in alarms.items()})),
        metadata_json=np.array(json.dumps(metadata)),
    )
    return {
        "unit": f"{dataset}_{learner}", "kind": "ordered", "dataset": dataset, "learner": learner,
        "output": output.relative_to(run).as_posix(), "sha256": sha256_file(output).lower(),
        "source_sha256": job["expected_sha256"], "stored_trace_identity": "pass",
        "n_observations": int(len(p)), "n_anchors": int(len(anchors)),
        "anchor_rows": anchor_rows, "summary_rows": summary_rows,
    }
