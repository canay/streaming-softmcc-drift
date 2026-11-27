"""Retrospective recompute of the combined 2500-unit Stage 4 intervals.

Change MCC-DRIFT-20261016-STAGE4-COMBINED-INTERVALS, operation
SOFTMCC-ROUND-B-INTERVAL-RECOMPUTE-20261016. The plan is
RETROSPECTIVE_ANALYSIS_PLAN.md in this run folder, hash-locked in
[internal project file] before this script produced any value.
Reads the stored unit outputs only; runs no simulation; writes only inside this
run folder. Exit codes: 0 done, 3 plan lock, 4 input identity, 5 positive
control or invariant, 6 independent-method check.
"""
import ast
import csv
import hashlib
import inspect
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

PROJECT = Path("<controlled-workspace>")
RUN = PROJECT / "studies/2026-10-16_local_stage4_combined_interval_recompute"
SRC_RUN = PROJECT / "studies/2026-08-27_local_finite_ess_bias"
B5C_STDOUT = PROJECT / "studies/2026-10-09_local_option_b5c/analysis/stage4_new/stdout.log"
PLAN = RUN / "RETROSPECTIVE_ANALYSIS_PLAN.md"
CHANGE_ID = "MCC-DRIFT-20261016-STAGE4-COMBINED-INTERVALS"
LOCK_TOOL = Path("<pipeline-tools>/methodology_protocol_lock.py")

EXPECTED_SHA = {
    "evidence/stage4_raw.json": "da1b421df46c9f4b46d26bd076ca97834f355ddd9a68bef9976ce1c3ce8a7e34",
    "evidence/stage4b_raw.json": "661ca8c3a1d88a6c58a70f65fe15443d882ff195a97f611934783035d9f1f53b",
    "evidence/stage4_summary.json": "94b5c9607949592469ea31124f06bf17e2398161e75a4ced3594f0841da44b40",
    "evidence/stage4_combined_k5.json": "7b98ac497692075c8228725e652ea047c39e9642d3165a239f237e7e0bd79d68",
    "src/analyze_stage4.py": "20db1f44190b506ed4ff461869239c6c34d9f357ddfb04e75aab4c56408fd521",
}
B5C_STDOUT_SHA = "0a70b981d6037fabb2dae56dfde6830e48ac67eb5b2a4165e3b1a00da6f8be60"
WINDOWS = [20, 40, 100, 200, 500]
NBOOT = 20000
SEED = 20260827
SCIPY_SEED = 20261016
SENS_SEEDS = [20261016, 20261017, 20261018, 20261019]
TOL = 1e-12
SCIPY_REL_TOL = 0.05

# Manuscript numerals of Section 5.4 before this operation (manuscript/main.tex
# 81aa7983..., lines 1525-1537), used only to report which numerals change.
MANUSCRIPT_NOW = {
    "E1_point": {"20": "-0.0066", "40": "-0.0029"},
    "E2_point": {"20": "0.0006", "40": "0.0004"},
    "E3": {"20": ["-0.0060", "-0.0073", "-0.0032"], "40": ["-0.0026", "-0.0033", "-0.0007"]},
    "E4": {"20": ["-0.00036", "-0.00063", "-0.00007"], "40": ["-0.00006", "-0.00019", "0.00007"]},
    "E5_range": ["1.00", "1.01"],
}

T0 = time.perf_counter()


def hb(stage, **kw):
    extra = " ".join(f"{k}={v}" for k, v in kw.items())
    print(f"[HB] {datetime.now(timezone.utc).isoformat()} t={time.perf_counter() - T0:.1f}s stage={stage} {extra}",
          flush=True)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- copied verbatim from studies/2026-08-27_local_finite_ess_bias/src/analyze_stage4.py ----
def bca(x, nboot=20000, alpha=0.05, seed=20260827):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = x.size; theta = x.mean()
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, n, size=(nboot, n))].mean(axis=1)
    fr = (boots < theta).mean()
    z0 = stats.norm.ppf(fr) if 0 < fr < 1 else 0.0
    jack = (x.sum() - x) / (n - 1); jbar = jack.mean()
    den = 6.0 * (((jbar - jack) ** 2).sum() ** 1.5)
    acc = ((jbar - jack) ** 3).sum() / den if den else 0.0
    adj = lambda z: stats.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))  # noqa: E731
    return theta, np.percentile(boots, 100 * adj(stats.norm.ppf(alpha / 2))), \
        np.percentile(boots, 100 * adj(stats.norm.ppf(1 - alpha / 2)))
# ---- end of verbatim copy ----


def bca_engine(columns, stat, nboot=NBOOT, alpha=0.05, seed=SEED, chunk=1000):
    """BCa for a statistic of column means, with the draw and conventions of `bca`.

    `stat` maps a sequence of column means (one array per column, broadcastable)
    to the statistic. Resampling is joint across columns (paired by unit).
    """
    cols = [np.asarray(c, float) for c in columns]
    n = cols[0].size
    assert all(c.shape == (n,) and np.isfinite(c).all() for c in cols), "TOOL FAULT: column shape/finite"
    theta = float(stat([c.mean() for c in cols]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(nboot, n))
    boots = np.empty(nboot)
    for start in range(0, nboot, chunk):
        part = idx[start:start + chunk]
        boots[start:start + chunk] = stat([c[part].mean(axis=1) for c in cols])
    del idx
    fr = (boots < theta).mean()
    z0 = stats.norm.ppf(fr) if 0 < fr < 1 else 0.0
    jack = stat([(c.sum() - c) / (n - 1) for c in cols])
    jbar = jack.mean()
    den = 6.0 * (((jbar - jack) ** 2).sum() ** 1.5)
    acc = ((jbar - jack) ** 3).sum() / den if den else 0.0
    adj = lambda z: stats.norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))  # noqa: E731
    lo = float(np.percentile(boots, 100 * adj(stats.norm.ppf(alpha / 2))))
    hi = float(np.percentile(boots, 100 * adj(stats.norm.ppf(1 - alpha / 2))))
    return theta, lo, hi, {"z0": float(z0), "acceleration": float(acc), "share_below": float(fr)}


def mean_stat(m):
    return m[0]


def magnitude_stat(m):
    # columns are (dev_raw, dev_corr): |mean corrected| - |mean raw|
    return np.abs(m[1]) - np.abs(m[0])


def scipy_bca(data, statistic, paired, seed):
    kw = {"n_resamples": NBOOT, "confidence_level": 0.95, "method": "BCa",
          "vectorized": True, "batch": 500, "paired": paired}
    params = inspect.signature(stats.bootstrap).parameters
    kw["rng" if "rng" in params else "random_state"] = np.random.default_rng(seed)
    res = stats.bootstrap(data, statistic, **kw)
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def sp_mean(x, axis=-1):
    return np.mean(x, axis=axis)


def sp_magnitude(r, c, axis=-1):
    return np.abs(np.mean(c, axis=axis)) - np.abs(np.mean(r, axis=axis))


def fmt(x, d):
    s = f"{x:.{d}f}"
    return "0." + "0" * d if s in ("-0." + "0" * d,) else s


def columns(rows, w):
    key = str(w)
    sel = [r for r in rows if key in r["w"]]
    get = lambda name: np.array([r["w"][key][name] for r in sel], float)  # noqa: E731
    return len(rows) - len(sel), get("dev_raw"), get("dev_corr"), get("raw_sd"), get("corr_sd")


def straddles(lo, hi):
    return lo <= 0.0 <= hi


def excludes(lo, hi):
    return (lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0)


def main():
    hb("start", python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    # Plan lock: fail closed unless the plan still hashes to its recorded lock.
    lock = subprocess.run([sys.executable, str(LOCK_TOOL), "verify", str(PROJECT), "--change-id", CHANGE_ID,
                           "--protocol", str(PLAN)], capture_output=True, text=True)
    print("plan_lock:", lock.stdout.strip(), lock.stderr.strip(), "rc=%d" % lock.returncode, flush=True)
    if lock.returncode != 0:
        return 3

    # PC3 input identity.
    got = {rel: sha_file(SRC_RUN / rel) for rel in EXPECTED_SHA}
    bad = {rel: got[rel] for rel in EXPECTED_SHA if got[rel] != EXPECTED_SHA[rel]}
    b5c_sha = sha_file(B5C_STDOUT)
    if bad or b5c_sha != B5C_STDOUT_SHA:
        print("TOOL FAULT input identity:", bad, b5c_sha)
        return 4
    s4 = json.loads((SRC_RUN / "evidence/stage4_raw.json").read_text(encoding="utf-8"))
    s4b = json.loads((SRC_RUN / "evidence/stage4b_raw.json").read_text(encoding="utf-8"))
    summary = json.loads((SRC_RUN / "evidence/stage4_summary.json").read_text(encoding="utf-8"))
    archived = json.loads((SRC_RUN / "evidence/stage4_combined_k5.json").read_text(encoding="utf-8"))
    seeds_a = [r["seed"] for r in s4["rows"]]
    seeds_b = [r["seed"] for r in s4b["rows"]]
    pc3 = {
        "hashes_match": True,
        "n_stage4": len(seeds_a), "n_stage4b": len(seeds_b),
        "seeds_stage4": [min(seeds_a), max(seeds_a)], "seeds_stage4b": [min(seeds_b), max(seeds_b)],
        "unique_seeds": len(set(seeds_a)) == len(seeds_a) and len(set(seeds_b)) == len(seeds_b),
        "disjoint": not (set(seeds_a) & set(seeds_b)),
        "windows_stage4": s4["windows"], "windows_stage4b": s4b["windows"],
    }
    ok3 = (pc3["n_stage4"] == 500 and pc3["n_stage4b"] == 2000 and pc3["unique_seeds"] and pc3["disjoint"]
           and pc3["seeds_stage4"] == [2000, 2499] and pc3["seeds_stage4b"] == [5000, 6999]
           and s4["windows"] == WINDOWS and s4b["windows"] == WINDOWS)
    print("PC3 input identity:", "PASS" if ok3 else "FAIL", json.dumps(pc3), flush=True)
    if not ok3:
        return 4

    # Verbatim check of the copied bca source against the archived script.
    archived_src = (SRC_RUN / "src/analyze_stage4.py").read_text(encoding="utf-8")
    tree = ast.parse(archived_src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "bca")
    arch_bca = ast.get_source_segment(archived_src, node).strip()
    my_bca = inspect.getsource(bca).strip()
    bca_identical = arch_bca == my_bca
    print("bca source identical to archived analyze_stage4.py:", bca_identical, flush=True)
    if not bca_identical:
        return 5

    samples = {"P500": s4["rows"], "P2500": s4["rows"] + s4b["rows"]}

    # PC1: bca on P500 reproduces stage4_summary.json (45 numeric fields).
    hb("PC1")
    pc1_diffs = []
    for w in WINDOWS:
        _, raw, cor, rsd, csd = columns(samples["P500"], w)
        tr, lr, hr = bca(raw)
        tc, lc, hc = bca(cor)
        red = 100 * (1 - abs(tc) / abs(tr)) if tr else float("nan")
        mine = [tr, lr, hr, tc, lc, hc, red, float(rsd.mean()), float(csd.mean())]
        s = summary[str(w)]
        ref = [s["raw"], s["raw_ci"][0], s["raw_ci"][1], s["corr"], s["corr_ci"][0], s["corr_ci"][1],
               s["reduction_pct"], s["raw_sd"], s["corr_sd"]]
        pc1_diffs += [abs(float(a) - float(b)) for a, b in zip(mine, ref)]
    pc1 = {"fields": len(pc1_diffs), "max_abs_diff": max(pc1_diffs)}
    ok1 = pc1["fields"] == 45 and pc1["max_abs_diff"] <= TOL
    print("PC1 stage4_summary reproduction:", "PASS" if ok1 else "FAIL", json.dumps(pc1), flush=True)
    if not ok1:
        return 5

    # PC2: point estimates on P2500 equal the archived raw/cor/obs.
    pc2_diffs = []
    for w in WINDOWS:
        _, raw, cor, _, _ = columns(samples["P2500"], w)
        a = archived[str(w)]
        e1, e2 = raw.mean(), cor.mean()
        pc2_diffs += [abs(e1 - a["raw"]), abs(e2 - a["cor"]), abs((abs(e2) - abs(e1)) - a["obs"])]
        assert a["n"] == raw.size == 2500, "TOOL FAULT: archived n"
    pc2 = {"fields": len(pc2_diffs), "max_abs_diff": max(pc2_diffs)}
    ok2 = pc2["fields"] == 15 and pc2["max_abs_diff"] <= TOL
    print("PC2 combined point estimates:", "PASS" if ok2 else "FAIL", json.dumps(pc2), flush=True)
    if not ok2:
        return 5

    # PC4: E4 on P500 at w=20,40 equals the B5c stdout of the unchanged script (six decimals).
    stdout_lines = B5C_STDOUT.read_text(encoding="utf-8").splitlines()
    pc4 = {}
    ok4 = True
    for w in (20, 40):
        _, raw, cor, _, _ = columns(samples["P500"], w)
        t, lo, hi = bca(np.abs(cor) - np.abs(raw))
        mine = "w=%-4d eslesmis |duzeltilmis|-|ham| = %+.6f  [%+.6f, %+.6f]" % (w, t, lo, hi)
        found = any(mine in line for line in stdout_lines)
        pc4[str(w)] = {"line": mine, "found_in_b5c_stdout": found}
        ok4 &= found
    print("PC4 B5c stdout reproduction:", "PASS" if ok4 else "FAIL", json.dumps(pc4), flush=True)
    if not ok4:
        return 5

    # Invariant: generalized engine with the plain mean reproduces bca (E1, both samples, all windows).
    inv = []
    for name, rows in samples.items():
        for w in WINDOWS:
            _, raw, _, _, _ = columns(rows, w)
            a = bca(raw)
            b = bca_engine([raw], mean_stat)
            inv.append(max(abs(float(a[k]) - b[k]) for k in range(3)))
    ok_inv = max(inv) <= TOL
    print("engine invariant (mean via engine == bca):", "PASS" if ok_inv else "FAIL", "max_abs_diff=%.3e" % max(inv),
          flush=True)
    if not ok_inv:
        return 5

    # Primary computation.
    results = {}
    csv_rows = []
    for name, rows in samples.items():
        results[name] = {}
        for w in WINDOWS:
            hb("primary", sample=name, w=w)
            missing, raw, cor, rsd, csd = columns(rows, w)
            n = int(raw.size)
            e1 = bca(raw)
            e2 = bca(cor)
            e4 = bca(np.abs(cor) - np.abs(raw))
            e3 = bca_engine([raw, cor], magnitude_stat)
            e5 = float(csd.mean() / rsd.mean())
            cell = {
                "n_units": n, "units_missing_window": missing,
                "E1_raw_bias": {"point": float(e1[0]), "lo": float(e1[1]), "hi": float(e1[2])},
                "E2_corrected_bias": {"point": float(e2[0]), "lo": float(e2[1]), "hi": float(e2[2])},
                "E3_magnitude_reduction": {"point": e3[0], "lo": e3[1], "hi": e3[2], "bca_terms": e3[3]},
                "E4_per_unit_abs_change": {"point": float(e4[0]), "lo": float(e4[1]), "hi": float(e4[2])},
                "E5_trace_sd_ratio": e5,
            }
            cell["readings"] = {
                "raw_interval_excludes_zero": excludes(cell["E1_raw_bias"]["lo"], cell["E1_raw_bias"]["hi"]),
                "corrected_interval_contains_zero": straddles(cell["E2_corrected_bias"]["lo"],
                                                              cell["E2_corrected_bias"]["hi"]),
                "reduction_credible_upper_below_zero": cell["E3_magnitude_reduction"]["hi"] < 0.0,
                "per_unit_change_interval_contains_zero": straddles(cell["E4_per_unit_abs_change"]["lo"],
                                                                    cell["E4_per_unit_abs_change"]["hi"]),
            }
            results[name][str(w)] = cell
            for est in ("E1_raw_bias", "E2_corrected_bias", "E3_magnitude_reduction", "E4_per_unit_abs_change"):
                csv_rows.append([name, w, est, "bca_primary", SEED, n, cell[est]["point"], cell[est]["lo"],
                                 cell[est]["hi"]])
            csv_rows.append([name, w, "E5_trace_sd_ratio", "point", "", n, e5, "", ""])

    # Independent second method on P2500.
    hb("scipy")
    scipy_check = {}
    ok6 = True
    for w in WINDOWS:
        _, raw, cor, _, _ = columns(samples["P2500"], w)
        cell = results["P2500"][str(w)]
        checks = {
            "E1_raw_bias": ((raw,), sp_mean, False, float(sp_mean(raw))),
            "E2_corrected_bias": ((cor,), sp_mean, False, float(sp_mean(cor))),
            "E4_per_unit_abs_change": ((np.abs(cor) - np.abs(raw),), sp_mean, False,
                                       float(sp_mean(np.abs(cor) - np.abs(raw)))),
            "E3_magnitude_reduction": ((raw, cor), sp_magnitude, True, float(sp_magnitude(raw, cor))),
        }
        scipy_check[str(w)] = {}
        for est, (data, fn, paired, point) in checks.items():
            lo, hi = scipy_bca(data, fn, paired, SCIPY_SEED)
            prim = cell[est]
            width = prim["hi"] - prim["lo"]
            d_lo, d_hi, d_pt = abs(lo - prim["lo"]), abs(hi - prim["hi"]), abs(point - prim["point"])
            passed = d_pt <= TOL and d_lo <= SCIPY_REL_TOL * width and d_hi <= SCIPY_REL_TOL * width
            ok6 &= passed
            scipy_check[str(w)][est] = {"lo": lo, "hi": hi, "point": point, "abs_diff_lo": d_lo, "abs_diff_hi": d_hi,
                                        "diff_over_width_lo": d_lo / width, "diff_over_width_hi": d_hi / width,
                                        "pass": passed}
            csv_rows.append(["P2500", w, est, "scipy_bca_independent", SCIPY_SEED, int(raw.size), point, lo, hi])
    print("independent scipy BCa check:", "PASS" if ok6 else "FAIL", flush=True)
    if not ok6:
        print(json.dumps(scipy_check, indent=1))
        return 6

    # Monte Carlo seed sensitivity of the primary E3 interval (descriptive).
    hb("sensitivity")
    sensitivity = {}
    for w in WINDOWS:
        _, raw, cor, _, _ = columns(samples["P2500"], w)
        los, his = [results["P2500"][str(w)]["E3_magnitude_reduction"]["lo"]], \
            [results["P2500"][str(w)]["E3_magnitude_reduction"]["hi"]]
        for sd in SENS_SEEDS:
            _, lo, hi, _ = bca_engine([raw, cor], magnitude_stat, seed=sd)
            los.append(lo)
            his.append(hi)
            csv_rows.append(["P2500", w, "E3_magnitude_reduction", "bca_sensitivity", sd, int(raw.size),
                             results["P2500"][str(w)]["E3_magnitude_reduction"]["point"], lo, hi])
        sensitivity[str(w)] = {"seeds": [SEED] + SENS_SEEDS, "lo": los, "hi": his,
                               "sd_lo": float(np.std(los, ddof=1)), "sd_hi": float(np.std(his, ddof=1))}

    # Comparison with the archived combined intervals (R2).
    comparison = {}
    for w in WINDOWS:
        a = archived[str(w)]
        m = results["P2500"][str(w)]["E3_magnitude_reduction"]
        comparison[str(w)] = {}
        for k_arch, k_mine in (("obs", "point"), ("lo", "lo"), ("hi", "hi")):
            d = abs(a[k_arch] - m[k_mine])
            cls = "EXACT" if d <= TOL else ("SAME_AT_REPORTED_PRECISION" if fmt(a[k_arch], 4) == fmt(m[k_mine], 4)
                                            else "DIFFERENT")
            comparison[str(w)][k_arch] = {"archived": a[k_arch], "recomputed": m[k_mine], "abs_diff": d,
                                          "class": cls}

    # Manuscript mapping (R3/R4): proposed numerals at the existing precision.
    p = results["P2500"]
    mapping = {
        "E1_point": {w: fmt(p[w]["E1_raw_bias"]["point"], 4) for w in ("20", "40")},
        "E2_point": {w: fmt(p[w]["E2_corrected_bias"]["point"], 4) for w in ("20", "40")},
        "E3": {w: [fmt(p[w]["E3_magnitude_reduction"][k], 4) for k in ("point", "lo", "hi")] for w in ("20", "40")},
        "E4": {w: [fmt(p[w]["E4_per_unit_abs_change"][k], 5) for k in ("point", "lo", "hi")] for w in ("20", "40")},
        "E5_range": [fmt(min(p[w]["E5_trace_sd_ratio"] for w in p), 2),
                     fmt(max(p[w]["E5_trace_sd_ratio"] for w in p), 2)],
        "readings": {w: p[w]["readings"] for w in ("20", "40")},
    }
    changed = {}
    for key, now in MANUSCRIPT_NOW.items():
        if changed.get(key) is None:
            changed[key] = now != mapping[key]
    mapping["changed_vs_manuscript"] = changed
    mapping["manuscript_now"] = MANUSCRIPT_NOW

    raw_files = {f"studies/2026-08-27_local_finite_ess_bias/{rel}": got[rel]
                 for rel in ("evidence/stage4_raw.json", "evidence/stage4b_raw.json")}
    digest_text = "".join(f"{v}  {k}\n" for k, v in sorted(raw_files.items()))
    payload = {
        "run_id": RUN.name,
        "change_id": CHANGE_ID,
        "operation_id": "SOFTMCC-ROUND-B-INTERVAL-RECOMPUTE-20261016",
        "plan": {"path": PLAN.relative_to(PROJECT).as_posix(), "sha256": sha_file(PLAN),
                 "lock_verify": lock.stdout.strip()},
        "evidence_kind": "retrospective-recompute",
        "produced_after_results": True,
        "code": {"path": Path(__file__).resolve().relative_to(PROJECT.resolve()).as_posix(),
                 "sha256": sha_file(__file__), "bca_source_identical_to_archived": bca_identical},
        "environment": {"python": sys.version, "executable": sys.executable, "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform(), "host": platform.node()},
        "settings": {"nboot": NBOOT, "seed": SEED, "scipy_seed": SCIPY_SEED, "sensitivity_seeds": SENS_SEEDS,
                     "alpha": 0.05, "tolerance": TOL, "scipy_relative_tolerance": SCIPY_REL_TOL},
        "population_contract": {
            "aggregation_unit": "one seeded stationary stream; per window: mean over its ten evaluation positions minus its own reference",
            "population_rule": "every row of the two raw files; window w included when str(w) is present (analyze_stage4.py rule)",
            "included_population": {"P2500": "seeds 2000-2499 and 5000-6999", "P500": "seeds 2000-2499"},
            "excluded_population": {s: {str(w): results[s][str(w)]["units_missing_window"] for w in WINDOWS}
                                    for s in results},
            "weighting_and_denominator": "equal weight per unit; denominator = units with the window",
        },
        "positive_controls": {"PC1": pc1, "PC2": pc2, "PC3": pc3, "PC4": pc4,
                              "engine_invariant_max_abs_diff": max(inv)},
        "results": results,
        "independent_method": scipy_check,
        "mc_sensitivity_E3_P2500": sensitivity,
        "comparison_with_archived_E3": comparison,
        "manuscript_mapping": mapping,
        "verified_artifacts": [
            {"path": "studies/2026-08-27_local_finite_ess_bias/evidence/stage4_combined_k5.json",
             "sha256": got["evidence/stage4_combined_k5.json"]},
            {"path": "studies/2026-08-27_local_finite_ess_bias/evidence/stage4_summary.json",
             "sha256": got["evidence/stage4_summary.json"]},
        ],
        "raw_input_digest": {"files": raw_files,
                             "manifest_sha256": hashlib.sha256(digest_text.encode("ascii")).hexdigest(),
                             "cell_count": 2500, "unit_window_cells": 2500 * len(WINDOWS)},
        "elapsed_seconds": time.perf_counter() - T0,
    }
    out_dir = RUN / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis.json").write_bytes(json.dumps(payload, indent=1).encode("utf-8"))
    with open(out_dir / "intervals.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["sample", "w", "estimand", "method", "seed", "n_units", "point", "lo", "hi"])
        wr.writerows(csv_rows)

    hb("report")
    for name in ("P2500", "P500"):
        print("=" * 100)
        print(f"{name}: E1 raw bias | E2 corrected bias | E3 |E2|-|E1| | E4 mean(|corr|-|raw|) | E5 SD ratio")
        for w in WINDOWS:
            c = results[name][str(w)]
            e1, e2, e3, e4 = (c["E1_raw_bias"], c["E2_corrected_bias"], c["E3_magnitude_reduction"],
                              c["E4_per_unit_abs_change"])
            print(f" w={w:<4d} n={c['n_units']} E1 {e1['point']:+.6f} [{e1['lo']:+.6f}, {e1['hi']:+.6f}]"
                  f" E2 {e2['point']:+.6f} [{e2['lo']:+.6f}, {e2['hi']:+.6f}]"
                  f" E3 {e3['point']:+.6f} [{e3['lo']:+.6f}, {e3['hi']:+.6f}]"
                  f" E4 {e4['point']:+.6f} [{e4['lo']:+.6f}, {e4['hi']:+.6f}] E5 {c['E5_trace_sd_ratio']:.4f}")
            print(f"        readings {json.dumps(c['readings'])}")
    print("=" * 100)
    print("comparison with archived E3 (P2500):", json.dumps(comparison))
    print("manuscript mapping:", json.dumps(mapping))
    print("analysis.json sha256:", sha_file(out_dir / "analysis.json"))
    print("intervals.csv sha256:", sha_file(out_dir / "intervals.csv"))
    hb("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
