"""B3 pre-freeze checks: historical learner identity on two strata (byte-for-byte prequential
probabilities), new-learner timing on a mid-size stream, one full unit in a temporary folder
(not evidence). Operation OPTION-B-FINISH-20261010."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import b3_data  # noqa: E402
import b3_unit  # noqa: E402
from memsoftmcc_matched import load_ordered_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    project = Path(args.project).resolve()
    report = {}
    hist = project / "studies/2026-08-26_local_kais_memory_matched/raw/ordered_units"
    for dataset, learner in (("ozone_level", "gaussian_nb"), ("insects_gradual_balanced", "sgd_logistic")):
        x, y, meta = b3_data.load(dataset, load_ordered_dataset)
        t = time.perf_counter()
        probs = b3_unit.probabilities(x, y, learner)
        secs = time.perf_counter() - t
        with np.load(hist / f"{dataset}_{learner}.npz", allow_pickle=False) as d:
            equal = np.asarray(d["p"]).tobytes() == probs[b3_unit.WARMUP:].tobytes()
        report[f"identity_{dataset}_{learner}"] = {"byte_equal": bool(equal), "seconds": secs, "pass": bool(equal)}
    x, y, meta = b3_data.load("weather")
    timing = {}
    for learner in ("sgd_modified_huber", "mlp_online"):
        t = time.perf_counter()
        probs = b3_unit.probabilities(x, y, learner)
        timing[learner] = {"seconds": time.perf_counter() - t, "n": int(len(y)), "mean_prob": float(np.nanmean(probs)), "finite": bool(np.isfinite(probs[b3_unit.WARMUP:]).all())}
    report["timing_weather_new_learners"] = timing
    report["timing_weather_new_learners"]["pass"] = all(v["finite"] for v in timing.values())
    with tempfile.TemporaryDirectory(prefix="b3_timing_") as tmp:
        run = Path(tmp) / "experiments" / "timing"
        (run / "src").mkdir(parents=True)
        t = time.perf_counter()
        data = b3_unit.compute_unit(run, {"id": "weather_gaussian_nb", "stage": "b3", "dataset": "weather", "learner": "gaussian_nb", "n_declared": 18159})
        report["one_unit_weather_gnb_seconds"] = time.perf_counter() - t
        report["one_unit_summary_fad100"] = [r for r in data["summary_rows"] if r["estimator"] == "fad100"][0]
    report["all_pass"] = all(v.get("pass", True) for v in report.values() if isinstance(v, dict))
    Path(args.out).write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "one_unit_summary_fad100"}, indent=2, default=float))
    return 0 if report["all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
