"""Implementation checks that gate the B1/B2 canonical runs (assessment section B.8,
FINAL protocol B1 section 8, B2 section 6). Writes a JSON report; exit 0 only when every
required check passes. Operation B1B2-PROTOCOL-20261010."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from b1b2_estimators import (  # noqa: E402
    ADWIN2, ADWIN2Explicit, ADWIN_DELTAS, DDM, WINDOWS, AdwinSoftMCC, Cumulative, DetectorResetSoftMCC,
    PageHinkley, Window, ap_window, apply_calibration_map, contribution, hard_mcc, hard_probabilities,
    mcc_from_counts, run_traces, soft_correctness, soft_mcc, weighted_ap,
)
from memsoftmcc_matched import make_synthetic  # noqa: E402

CORE_SHA256 = "68490f4a6f6669e37acca132854ff3d04dcde046b69a78b2bb18b5276aff6d20"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def test_sequences():
    """60 sequences: 5 types x 4 seeds x 3 deltas."""
    seqs = []
    for seed in range(4):
        rng = np.random.default_rng(777 + seed)
        seqs.append(("bernoulli_stationary", rng.random(3000) < 0.5))
        seqs.append(("bernoulli_shift_0.8_0.4", np.r_[rng.random(1000) < 0.8, rng.random(1000) < 0.4]))
        ramp = np.linspace(0.9, 0.3, 3000)
        seqs.append(("bernoulli_ramp", rng.random(3000) < ramp))
        seqs.append(("beta_shift", np.r_[rng.beta(2, 5, 1500), rng.beta(5, 2, 1500)]))
        p, y, t0, es, _ = make_synthetic("abrupt", 1000 + seed)
        s = np.asarray([soft_correctness(a, b) for a, b in zip(p, y)])
        seqs.append(("synthetic_abrupt_soft_correctness", s))
    out = []
    for delta in ADWIN_DELTAS:
        for name, x in seqs:
            out.append((name, float(delta), np.asarray(x, dtype=float)))
    return out


def check_adwin_reference(report):
    results = []
    worst = 0.0
    for name, delta, x in test_sequences():
        a = ADWIN2(delta)
        b = ADWIN2Explicit(delta)
        widths_a, widths_b, counts_gap = [], [], 0.0
        for t, value in enumerate(x):
            c = contribution(value, 1.0)  # arbitrary count vector tied to the value
            a.update(value, c)
            b.update(value, c)
            widths_a.append(a.width)
            widths_b.append(b.width)
            if t % 97 == 0 or t == len(x) - 1:
                counts_gap = max(counts_gap, float(np.max(np.abs(a.counts() - b.counts()))))
                n, s, m2 = a.window_stats()
                vals = np.asarray(b.values)
                counts_gap = max(counts_gap, abs(s - vals.sum()), abs(m2 / n - vals.var()) if n else 0.0)
        equal = widths_a == widths_b and a.n_cuts == b.n_cuts
        worst = max(worst, counts_gap)
        results.append({"sequence": name, "delta": delta, "n": int(len(x)), "widths_identical": bool(equal),
                        "cuts_compressed": int(a.n_cuts), "cuts_explicit": int(b.n_cuts),
                        "final_width": int(a.width), "max_aggregate_gap": counts_gap})
    report["adwin_reference_agreement"] = {
        "sequences": len(results), "all_identical": all(r["widths_identical"] for r in results),
        "max_aggregate_gap": worst, "aggregate_tolerance": 1e-9, "detail": results}
    return report["adwin_reference_agreement"]["all_identical"] and worst <= 1e-9


def check_adwin_reduction(report):
    p, y, t0, es, _ = make_synthetic("abrupt", 1000)
    gaps = {}
    ok = True
    for delta in ADWIN_DELTAS:
        est = AdwinSoftMCC(delta)
        cum = Cumulative()
        first_cut = None
        gap = 0.0
        for i in range(t0):  # stationary pre-drift half
            v_adwin, width = est.update(p[i], y[i])
            v_cum = cum.update(p[i], y[i])
            if est.adwin.n_cuts and first_cut is None:
                first_cut = i
                break
            if np.isfinite(v_adwin) and np.isfinite(v_cum):
                gap = max(gap, abs(v_adwin - v_cum))
            elif np.isfinite(v_adwin) != np.isfinite(v_cum):
                ok = False
        gaps[str(delta)] = {"positions_without_cut": int(first_cut if first_cut is not None else t0),
                            "max_abs_gap_to_cumulative": gap, "first_cut_index": first_cut}
        if gap > 1e-10:
            ok = False
    report["adwin_no_cut_equals_cumulative"] = {"tolerance": 1e-10, "detail": gaps, "pass": ok}
    return ok


def check_adwin_paper_example(report):
    """Paper example (mean 0.8 -> 0.4 at t = 1000, delta 0.002): the retained width must fall
    below the pre-change width within 100 observations and the window at t = 2000 must cover
    approximately the post-change segment (width 900-1100). Stationary Bernoulli(0.5) of
    length 10,000: final width >= 5,000; the cut count is recorded."""
    rng = np.random.default_rng(2007)
    x = np.r_[rng.random(1000) < 0.8, rng.random(1000) < 0.4].astype(float)
    a = ADWIN2(0.002)
    widths = []
    first_cut = None
    for t, v in enumerate(x, 1):
        if a.update(v, np.zeros(4)) and first_cut is None:
            first_cut = t
        widths.append(a.width)
    rng = np.random.default_rng(1950)
    s = (rng.random(10000) < 0.5).astype(float)
    b = ADWIN2(0.002)
    for v in s:
        b.update(v, np.zeros(4))
    shift_pass = widths[1099] < 1000 and 900 <= widths[1999] <= 1100
    report["adwin_paper_example"] = {
        "shift_0.8_to_0.4_at_1000": {"width_at_1000": widths[999], "width_at_1100": widths[1099], "width_at_1200": widths[1199],
                                      "width_at_2000": widths[1999], "first_cut_t": first_cut, "last_cut_t": a.last_cut_t,
                                      "n_cuts": a.n_cuts, "criterion": "width_at_1100 < 1000 and 900 <= width_at_2000 <= 1100",
                                      "pass": bool(shift_pass)},
        "stationary_bernoulli_0.5_n10000": {"final_width": b.width, "n_cuts": b.n_cuts, "pass": b.width >= 5000}}
    return shift_pass and b.width >= 5000


def run_detector_with_reset(detector, stream):
    """Emulate the reset-on-alarm estimator: record every alarm and reset the detector."""
    alarms = []
    for t, v in enumerate(stream, 1):
        if detector.update(v):
            alarms.append(t)
            detector.reset()
    return alarms


def check_detectors(report):
    rng = np.random.default_rng(2004)
    e = np.r_[rng.random(2000) < 0.1, rng.random(2000) < 0.4].astype(float)
    ddm_alarms = run_detector_with_reset(DDM(), e)
    ddm_after = [t for t in ddm_alarms if t > 2000]
    stationary = (np.random.default_rng(1).random(5000) < 0.1).astype(float)
    ddm_stationary_alarms = run_detector_with_reset(DDM(), stationary)
    s = np.r_[rng.random(2000) < 0.9, rng.random(2000) < 0.6].astype(float)
    ph_alarms = run_detector_with_reset(PageHinkley(), s)
    ph_after = [t for t in ph_alarms if t > 2000]
    stationary_s = (np.random.default_rng(2).random(5000) < 0.9).astype(float)
    ph_stationary_alarms = run_detector_with_reset(PageHinkley(), stationary_s)
    # reset semantics: counts restart at the alarm observation (estimate undefined there)
    p, y, t0, es, _ = make_synthetic("abrupt", 1001)
    est = DetectorResetSoftMCC("ddm")
    trace = np.empty(len(p))
    for i in range(len(p)):
        trace[i], _ = est.update(p[i], y[i])
    restart_ok = all(np.isnan(trace[t - 1]) for t in est.alarms)
    ddm_pass = bool(ddm_after) and ddm_after[0] <= 2300
    ph_pass = bool(ph_after) and ph_after[0] <= 2300
    report["detectors"] = {
        "ddm_step_0.1_to_0.4": {"alarms": ddm_alarms, "alarms_before_step": [t for t in ddm_alarms if t <= 2000],
                                 "first_alarm_after_step": ddm_after[0] if ddm_after else None,
                                 "delay": (ddm_after[0] - 2000) if ddm_after else None, "pass": ddm_pass,
                                 "note": "alarms before the step are the known small-n minimum sensitivity of standard DDM (warm start 30); counted, not forbidden"},
        "ddm_stationary_0.1_n5000_alarms": ddm_stationary_alarms,
        "ph_step_0.9_to_0.6": {"alarms": ph_alarms, "first_alarm_after_step": ph_after[0] if ph_after else None,
                                "delay": (ph_after[0] - 2000) if ph_after else None, "pass": ph_pass},
        "ph_stationary_0.9_n5000_alarms": ph_stationary_alarms,
        "ddm_reset_estimator_alarms_on_abrupt_1001": est.alarms, "counts_restart_at_alarm": restart_ok}
    return ddm_pass and ph_pass and restart_ok


def check_hard_and_ap(report):
    p, y, t0, es, _ = make_synthetic("abrupt", 1002)
    ph = hard_probabilities(p)
    traces = run_traces(ph, y, windows=WINDOWS)
    worst_cum, worst_win = 0.0, 0.0
    for t in range(50, len(p), 331):
        ref = hard_mcc(y[:t + 1], p[:t + 1])
        val = traces["cum"][t]
        if np.isfinite(ref) and np.isfinite(val):
            worst_cum = max(worst_cum, abs(ref - val))
        for w in WINDOWS:
            ref_w = hard_mcc(y[max(0, t + 1 - w):t + 1], p[max(0, t + 1 - w):t + 1])
            val_w = traces[f"win{w}"][t]
            if np.isfinite(ref_w) and np.isfinite(val_w):
                worst_win = max(worst_win, abs(ref_w - val_w))
    soft_traces = run_traces(p, y, windows=WINDOWS)
    worst_soft = max(abs(soft_mcc(y[:t + 1], p[:t + 1]) - soft_traces["cum"][t]) for t in range(50, len(p), 331))
    ap_one_class = weighted_ap(np.zeros(10, dtype=int), np.linspace(0.1, 0.9, 10))
    ap_w = ap_window(p, y, 3500, 100)
    ap_ref = weighted_ap(y[3400:3500].astype(int), p[3400:3500])
    mapped = apply_calibration_map(p, t0, 1.0, 0.0)
    identity_gap = float(np.max(np.abs(mapped - p)))
    pre_untouched = bool(np.array_equal(apply_calibration_map(p, t0, 2.2, 0.0)[:t0], p[:t0]))
    mono = apply_calibration_map(p, t0, 0.45, 1.1)[t0:]
    order = np.argsort(p[t0:])
    monotone = bool(np.all(np.diff(mono[order]) >= 0))
    report["hard_mcc_and_ap"] = {
        "hard_cumulative_max_gap": worst_cum, "hard_window_max_gap": worst_win, "soft_cumulative_max_gap": worst_soft,
        "ap_one_class_is_nan": bool(np.isnan(ap_one_class)), "ap_window_equals_explicit": bool(ap_w == ap_ref),
        "joint_map_identity_gap": identity_gap, "joint_map_pre_drift_untouched": pre_untouched, "joint_map_monotone": monotone}
    return worst_cum <= 1e-12 and worst_win <= 1e-12 and worst_soft <= 1e-12 and np.isnan(ap_one_class) and ap_w == ap_ref and identity_gap <= 1e-12 and pre_untouched and monotone


def check_streams(report, project):
    seeds = {"abrupt": range(1000, 1030), "gradual": range(2000, 2030), "recurring": range(3000, 3030),
             "stationary": range(4000, 4030), "joint_under": range(6000, 6030), "joint_over": range(6100, 6130),
             "joint_shift": range(6200, 6230)}
    all_seeds = [s for r in seeds.values() for s in r]
    unique = len(set(all_seeds)) == len(all_seeds)
    vectors = {}
    for s in all_seeds:
        rng = np.random.default_rng(s)
        vectors[s] = rng.normal(size=10)
    mats = np.vstack([vectors[s] for s in all_seeds])
    dist = np.min([np.max(np.abs(mats[i] - mats[j])) for i in range(len(all_seeds)) for j in range(i + 1, len(all_seeds))])
    historical = project / "studies/2026-08-26_local_kais_memory_matched/raw/synthetic_units"
    abrupt_equal = True
    for s in range(1000, 1030):
        p, y, t0, es, meta = make_synthetic("abrupt", s)
        with np.load(historical / f"abrupt_{s}.npz", allow_pickle=False) as z:
            abrupt_equal &= np.asarray(p).tobytes() == z["p"].tobytes() and np.asarray(y).tobytes() == z["y"].tobytes()
    # same-seed sharing (the defect the correction removes), documented
    pa, ya, *_ = make_synthetic("abrupt", 1000)
    pg, yg, *_ = make_synthetic("gradual", 1000)
    report["streams"] = {"seeds_unique": unique, "n_units_planned": len(all_seeds),
                         "min_pairwise_max_abs_concept_difference": float(dist),
                         "abrupt_1000_1029_byte_equal_to_historical": bool(abrupt_equal),
                         "same_seed_abrupt_gradual_share_pre_drift_half": bool(np.array_equal(pa[:3000], pg[:3000]) and np.array_equal(ya[:3000], yg[:3000]))}
    return unique and dist > 1e-6 and abrupt_equal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    project = Path(args.project).resolve()
    report = {"operation_id": "B1B2-PROTOCOL-20261010", "python": sys.version, "numpy": np.__version__,
              "core_sha256": sha(HERE / "memsoftmcc_matched.py"), "core_expected": CORE_SHA256,
              "estimators_sha256": sha(HERE / "b1b2_estimators.py")}
    started = time.perf_counter()
    checks = {
        "core_hash": report["core_sha256"] == CORE_SHA256,
        "adwin_reference": check_adwin_reference(report),
        "adwin_reduction": check_adwin_reduction(report),
        "adwin_paper_example": check_adwin_paper_example(report),
        "detectors": check_detectors(report),
        "hard_and_ap": check_hard_and_ap(report),
        "streams": check_streams(report, project),
    }
    report["checks"] = checks
    report["all_pass"] = all(checks.values())
    report["elapsed_seconds"] = time.perf_counter() - started
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n", encoding="utf-8")
    print(json.dumps({"checks": checks, "all_pass": report["all_pass"], "elapsed_seconds": report["elapsed_seconds"]}, indent=2))
    return 0 if report["all_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
