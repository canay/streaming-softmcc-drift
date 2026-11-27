"""One B3 unit = one (dataset, learner) stratum: prequential probabilities from the online
learner (predict-then-update after a 500-observation warm-up), the eleven fixed memory
estimators and the five B1 estimators, 500-observation anchors with future-500 targets,
per-estimator eligibility. Operation OPTION-B-FINISH-20261010; FINAL protocol B3."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import b3_data
from b1b2_estimators import WINDOWS, matched_lambda, run_new_traces, run_traces, soft_mcc
from memsoftmcc_matched import atomic_npz, load_ordered_dataset, online_probabilities, sha256_file

WARMUP = 500
HORIZON = 500
STRIDE = 500
LEARNER_SEED = 20260826
LEARNERS = ("gaussian_nb", "sgd_logistic", "sgd_modified_huber", "mlp_online")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def finite_or_none(x):
    x = float(x)
    return x if math.isfinite(x) else None


def new_learner_probabilities(x, y, learner_name, warmup=WARMUP, seed=LEARNER_SEED):
    """Same protocol as the frozen online_probabilities: warm-up fits imputer, scaler and the
    learner on the first `warmup` observations; afterwards strictly predict-then-update."""
    if len(y) <= warmup:
        raise ValueError("stream shorter than warm-up")
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_warm = scaler.fit_transform(imputer.fit_transform(x[:warmup]))
    classes = np.array([0, 1])
    if learner_name == "sgd_modified_huber":
        learner = SGDClassifier(loss="modified_huber", alpha=1e-4, average=True, learning_rate="constant", eta0=0.001,
                                random_state=seed, max_iter=1, tol=None)
        for _ in range(10):
            learner.partial_fit(x_warm, y[:warmup], classes=classes)
    elif learner_name == "mlp_online":
        learner = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", solver="adam", learning_rate_init=0.001,
                                random_state=seed, max_iter=1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(10):
                learner.partial_fit(x_warm, y[:warmup], classes=classes)
    else:
        raise ValueError(learner_name)
    probs = np.full(len(y), np.nan, dtype=float)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(warmup, len(y)):
            xi = scaler.transform(imputer.transform(x[i:i + 1]))
            probs[i] = float(learner.predict_proba(xi)[0, 1])
            learner.partial_fit(xi, y[i:i + 1], classes=classes)
    return probs


def probabilities(x, y, learner_name):
    if learner_name in ("gaussian_nb", "sgd_logistic"):
        return online_probabilities(x, y, learner_name, warmup=WARMUP, seed=LEARNER_SEED)
    return new_learner_probabilities(x, y, learner_name)


def parse_method(name):
    if name == "cum":
        return "cumulative", 0, 1.0
    if name.startswith(("win", "fad")):
        w = int(name[3:])
        return ("window" if name.startswith("win") else "fading"), w, matched_lambda(w)
    if name.startswith("adwin"):
        return "adwin", 0, float(name[5:])
    return name, 0, float("nan")


def compute_unit(run: Path, job: dict) -> dict:
    dataset, learner = job["dataset"], job["learner"]
    x, y, meta = b3_data.load(dataset, load_ordered_dataset)
    assert len(y) == job["n_declared"] or job.get("cap") == len(y), (len(y), job)
    probs = probabilities(x, y, learner)
    p, yy = probs[WARMUP:], y[WARMUP:].astype(float)
    identity = None
    if job.get("historical_npz"):
        hist = run.parents[1] / job["historical_npz"]
        assert sha256_file(hist).lower() == job["historical_sha256"], hist
        with np.load(hist, allow_pickle=False) as d:
            identity = {"p_byte_equal": np.asarray(d["p"]).tobytes() == np.asarray(p).tobytes(), "y_byte_equal": np.asarray(d["y"]).tobytes() == np.asarray(yy).tobytes(),
                        "max_abs_p_difference": float(np.nanmax(np.abs(np.asarray(d["p"]) - p)))}
    fixed = run_traces(p, yy, windows=WINDOWS)
    new, widths, alarms = run_new_traces(p, yy)
    traces = {**fixed, **new}
    names = list(traces)
    first_anchor = max(WINDOWS)
    anchors = list(range(first_anchor, len(p) - HORIZON + 1, STRIDE))
    targets = {a: soft_mcc(yy[a:a + HORIZON], p[a:a + HORIZON]) for a in anchors}
    anchor_rows, summary_rows = [], []
    for name in names:
        kernel, w, param = parse_method(name)
        gaps = []
        for a in anchors:
            current = float(traces[name][a - 1])
            target = targets[a]
            gap = abs(current - target) if (math.isfinite(current) and math.isfinite(target)) else float("nan")
            gaps.append(gap)
            anchor_rows.append({"dataset": dataset, "learner": learner, "anchor": int(a + WARMUP), "estimator": name, "kernel": kernel, "w": int(w),
                                "param": float(param) if math.isfinite(param) else None, "current_value": finite_or_none(current),
                                "future_target": finite_or_none(target), "future_gap": finite_or_none(gap)})
        gaps = np.asarray(gaps, dtype=float)
        valid = np.isfinite(gaps)
        n_valid = int(valid.sum())
        summary = {"dataset": dataset, "learner": learner, "estimator": name, "kernel": kernel, "w": int(w),
                   "param": float(param) if math.isfinite(param) else None, "n_observations": int(len(p)), "n_anchors": int(len(anchors)),
                   "n_valid_anchors": n_valid, "mean_future_gap": finite_or_none(np.mean(gaps[valid])) if valid.any() else None,
                   "median_future_gap": finite_or_none(np.median(gaps[valid])) if valid.any() else None,
                   "undefined_trace_rate": float(np.mean(~np.isfinite(traces[name]))),
                   "eligible_half_rule": bool(n_valid >= max(2, math.ceil(0.5 * len(anchors)))),
                   "support_label": "adequate" if n_valid >= 10 else "insufficient_support"}
        if name in widths:
            summary["width_final"] = int(widths[name][-1])
            summary["median_width"] = float(np.median(widths[name]))
        if name in alarms and kernel != "adwin":
            summary["n_alarms"] = int(len(alarms[name]))
        summary_rows.append(summary)
    output = run / "raw" / "units" / f"{dataset}_{learner}.npz"
    metadata = {"dataset": dataset, "learner": learner, "n": int(len(p)), "warmup": WARMUP, "positive_rate": float(np.mean(yy)),
                "dataset_meta": {k: v for k, v in meta.items() if k != "source_files"}, "source_files": meta.get("source_files"),
                "learner_identity_check": identity}
    atomic_npz(output, p=p, y=yy, method_names=np.array(names), traces=np.vstack([traces[k] for k in names]),
               width_names=np.array(list(widths)), widths=np.vstack([widths[k] for k in widths]),
               alarms_json=np.array(json.dumps({k: v.tolist() for k, v in alarms.items()})), metadata_json=np.array(json.dumps(metadata)))
    return {"unit": f"{dataset}_{learner}", "kind": "ordered", "dataset": dataset, "learner": learner, "output": output.relative_to(run).as_posix(),
            "sha256": sha256_file(output).lower(), "p_sha256": digest(p), "y_sha256": digest(yy), "n_observations": int(len(p)), "n_anchors": int(len(anchors)),
            "positive_rate": float(np.mean(yy)), "identity_check": identity, "anchor_rows": anchor_rows, "summary_rows": summary_rows}
