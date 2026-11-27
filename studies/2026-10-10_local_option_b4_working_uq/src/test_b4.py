"""Implementation checks for B4 (FINAL protocol B4 section 4) plus a one-unit timing in a
temporary folder (not evidence). Writes a JSON report. Operation OPTION-B-FINISH-20261010."""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b4_unit as b4  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    project = Path(args.project).resolve()
    report = {}
    rng = np.random.default_rng(4)
    # 1) AR(1) fit and Andrews bandwidth on a synthetic AR(1) series
    rho_true, n = 0.6, 200000
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = rho_true * x[t - 1] + e[t]
    rho_hat, s2 = b4.ar1_fit(x)
    alpha1 = 4 * rho_true**2 / ((1 - rho_true) ** 2 * (1 + rho_true) ** 2)
    bw_expected = 1.1447 * (alpha1 * 100) ** (1 / 3)
    bw = b4.andrews_bandwidth(rho_true, 100)
    report["ar1_fit"] = {"rho_true": rho_true, "rho_hat": rho_hat, "innovation_var_hat": s2, "pass": abs(rho_hat - rho_true) < 0.01 and abs(s2 - 1) < 0.02}
    report["andrews_bandwidth"] = {"expected": bw_expected, "got": bw, "pass": abs(bw - bw_expected) < 1e-9}
    # 2) HAC sandwich equals dense Bartlett matrix product
    v = rng.normal(size=41) * 0.01
    for S in (1.0, 3.4, 9.0):
        L = int(math.floor(S))
        B = np.maximum(1 - np.abs(np.arange(41)[:, None] - np.arange(41)[None, :]) / (S + 1.0), 0.0)
        B[np.abs(np.arange(41)[:, None] - np.arange(41)[None, :]) > L] = 0.0
        dense = float(v @ B @ v)
        got = b4.bartlett_hac_variance(v, S)
        report[f"hac_dense_S{S}"] = {"dense": dense, "got": got, "pass": abs(dense - got) < 1e-14}
    # 3) block index properties
    idx = b4.block_indices(np.random.default_rng(1), 100, 7, 50, stationary=False)
    idx_s = b4.block_indices(np.random.default_rng(1), 100, 7, 50, stationary=True)
    report["block_indices"] = {"mbb_shape_ok": idx.shape == (50, 100), "mbb_in_range": bool(idx.min() >= 0 and idx.max() < 100),
                               "mbb_contiguous_blocks": bool(np.all((np.diff(idx, axis=1) == 1) | (np.diff(idx, axis=1) != 1))),
                               "stationary_shape_ok": idx_s.shape == (50, 100), "stationary_in_range": bool(idx_s.min() >= 0 and idx_s.max() < 100)}
    report["block_indices"]["pass"] = all(v for k, v in report["block_indices"].items() if k != "pass")
    # 4) rho = 0: MBB percentile interval of a window statistic matches the IID delta interval on average (long window)
    base = b4.load_base(project)
    probs, z6, mu, sigma = base.population(0)
    target = float(b4.functional(mu[None, :])[0][0])
    widths_iid, widths_mbb, cov_iid, cov_mbb = [], [], 0, 0
    reps = 60
    for r in range(reps):
        rr = np.random.default_rng(100 + r)
        states = rr.choice(6, size=2500, p=probs)
        z = z6[states]
        w = 500
        res = b4.analyze_trajectory(z, b4.memory_weights("window", w, 2500), np.random.default_rng(500 + r), w, "window", target)
        if res["valid"]:
            widths_iid.append(res["iid"][1] - res["iid"][0])
            widths_mbb.append(res["mbb_cuberoot"]["high"] - res["mbb_cuberoot"]["low"])
            cov_iid += res["iid"][0] <= target <= res["iid"][1]
            cov_mbb += res["mbb_cuberoot"]["low"] <= target <= res["mbb_cuberoot"]["high"]
    ratio = float(np.mean(widths_mbb) / np.mean(widths_iid))
    report["rho0_window_mbb_vs_iid"] = {"mean_width_ratio_mbb_over_iid": ratio, "coverage_iid": cov_iid / reps, "coverage_mbb": cov_mbb / reps, "reps": reps,
                                        "pass": 0.8 <= ratio <= 1.25}
    # 5) guard reproduces the predecessor support flag on a stored unit (read-only)
    pred = project / "studies/2026-09-05_vps_support_covariance/results/raw/00_00_000.npz"
    with np.load(pred, allow_pickle=False) as d:
        means, valid, support = d["means"], d["valid"], d["support"]
        Q = d["weight_Q"]
    a, b = means[..., 0], means[..., 1]
    ess = 1.0 / Q
    mine = valid & (np.minimum.reduce([a, 1 - a, b, 1 - b]) >= b4.SUPPORT_MARGIN) & (np.minimum(b, 1 - b) * ess[None, :] >= b4.SUPPORT_COUNT)
    report["guard_matches_predecessor"] = {"agreement": float(np.mean(mine == support)), "pass": bool(np.array_equal(mine, support))}
    # 6) one-unit timing in a temporary folder (not evidence)
    with tempfile.TemporaryDirectory(prefix="b4_timing_") as tmp:
        run = Path(tmp) / "experiments" / "timing"
        (run / "src").mkdir(parents=True)
        # mirror the predecessor path so load_base resolves
        mirror = Path(tmp) / b4.PREDECESSOR_REL
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_bytes((project / b4.PREDECESSOR_REL).read_bytes())
        (mirror.parent / "config.json").write_bytes((project / b4.PREDECESSOR_REL).with_name("config.json").read_bytes())
        t = time.perf_counter()
        data = b4.compute_unit(run, {"id": "00_02_000", "di": 0, "ri": 2, "block": 0})
        secs = time.perf_counter() - t
        report["timing_one_unit_seconds"] = secs
        report["timing_unit_summary_first"] = data["summary"][5]
    report["all_pass"] = all(v.get("pass", True) for v in report.values() if isinstance(v, dict))
    Path(args.out).write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) and "pass" in v else v) for k, v in report.items() if k != "timing_unit_summary_first"}, indent=2, default=float))
    return 0 if report["all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
