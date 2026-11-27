"""Aggregate analysis of the Stage 4 confirmation (change MCC-DRIFT-20261016-STAGE4-CONFIRMATION,
operation SOFTMCC-ROUND-B-STAGE4-CONFIRMATION-20261016).

Reads only verified block outputs of this run and the hash-bound historical inputs; runs no
simulation; writes only results/ of this run. Protocol: PROTOCOL_FROZEN.md of this run, locked in
[internal project file] before any unit existed.
Exit codes: 0 done, 3 protocol lock, 4 input identity, 5 positive control or invariant,
6 independent-method check.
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

RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[1]
SRC_RUN = PROJECT / "studies/2026-08-27_local_finite_ess_bias"
REC_RUN = PROJECT / "studies/2026-10-16_local_stage4_combined_interval_recompute"
PROTOCOL = RUN / "PROTOCOL_FROZEN.md"
CHANGE_ID = "MCC-DRIFT-20261016-STAGE4-CONFIRMATION"
LOCK_TOOL = Path("<pipeline-tools>/methodology_protocol_lock.py")
WINDOWS = [20, 40, 100, 200, 500]
PRIMARY_WINDOWS = [20, 40]
NBOOT = 20000
SEED = 20260827
SCIPY_SEED = 20261016
SENS_SEEDS = [20261016, 20261017, 20261018, 20261019]
TOL = 1e-12
SCIPY_REL_TOL = 0.05
SEED_LO, SEED_HI, N_BLOCKS, BLOCK = 7000, 11999, 100, 50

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


# ---- copied verbatim from studies/2026-10-16_local_stage4_combined_interval_recompute/src/recompute_stage4_intervals.py ----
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
# ---- end of verbatim copy ----


def fmt(x, d):
    s = f"{x:.{d}f}"
    return "0." + "0" * d if s == "-0." + "0" * d else s


def columns(rows, w):
    key = str(w)
    sel = [r for r in rows if key in r["w"]]
    get = lambda name: np.array([r["w"][key][name] for r in sel], float)  # noqa: E731
    return len(rows) - len(sel), get("dev_raw"), get("dev_corr"), get("raw_sd"), get("corr_sd")


def straddles(lo, hi):
    return lo <= 0.0 <= hi


def excludes(lo, hi):
    return (lo > 0.0 and hi > 0.0) or (lo < 0.0 and hi < 0.0)


def estimands(rows, w):
    missing, raw, cor, rsd, csd = columns(rows, w)
    e1 = bca(raw)
    e2 = bca(cor)
    e4 = bca(np.abs(cor) - np.abs(raw))
    e3 = bca_engine([raw, cor], magnitude_stat)
    cell = {
        "n_units": int(raw.size), "units_missing_window": missing,
        "E1_raw_bias": {"point": float(e1[0]), "lo": float(e1[1]), "hi": float(e1[2])},
        "E2_corrected_bias": {"point": float(e2[0]), "lo": float(e2[1]), "hi": float(e2[2])},
        "E3_magnitude_reduction": {"point": e3[0], "lo": e3[1], "hi": e3[2], "bca_terms": e3[3]},
        "E4_per_unit_abs_change": {"point": float(e4[0]), "lo": float(e4[1]), "hi": float(e4[2])},
        "E5_trace_sd_ratio": float(csd.mean() / rsd.mean()),
    }
    cell["readings"] = {
        "raw_interval_excludes_zero": excludes(cell["E1_raw_bias"]["lo"], cell["E1_raw_bias"]["hi"]),
        "corrected_interval_contains_zero": straddles(cell["E2_corrected_bias"]["lo"], cell["E2_corrected_bias"]["hi"]),
        "reduction_upper_below_zero": cell["E3_magnitude_reduction"]["hi"] < 0.0,
        "per_unit_change_interval_contains_zero": straddles(cell["E4_per_unit_abs_change"]["lo"],
                                                            cell["E4_per_unit_abs_change"]["hi"]),
    }
    return cell


def verbatim_checks():
    out = {}
    for name, path in (("bca", SRC_RUN / "src/analyze_stage4.py"),
                       ("bca_engine", REC_RUN / "src/recompute_stage4_intervals.py")):
        text = path.read_text(encoding="utf-8")
        node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
        archived = ast.get_source_segment(text, node).strip()
        mine = inspect.getsource(globals()[name]).strip()
        out[name] = archived == mine
    return out


def main():
    hb("start", python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    lock = subprocess.run([sys.executable, str(LOCK_TOOL), "verify", str(PROJECT), "--change-id", CHANGE_ID,
                           "--protocol", str(PROTOCOL)], capture_output=True, text=True)
    print("protocol_lock:", lock.stdout.strip(), lock.stderr.strip(), "rc=%d" % lock.returncode, flush=True)
    if lock.returncode != 0:
        return 3

    verb = verbatim_checks()
    print("verbatim engine sources:", json.dumps(verb), flush=True)
    if not all(verb.values()):
        return 5

    # PC2 input identity.
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    ver = json.loads((RUN / "results/verification_units.json").read_text(encoding="utf-8"))
    problems = []
    for rel, digest in config["historical_inputs"].items():
        if sha_file(PROJECT / rel) != digest:
            problems.append(f"historical drift {rel}")
    for rel, digest in config["immutable_inputs"].items():
        if sha_file(RUN / rel) != digest:
            problems.append(f"frozen input drift {rel}")
    rows, block_files = [], {}
    for job in config["jobs"]:
        cp = json.loads((RUN / "checkpoints" / f"{job['id']}.json").read_text(encoding="utf-8"))
        path = RUN / cp["npz"]
        digest = sha_file(path)
        if digest != cp["npz_sha256"] or cp["status"] != "complete" or cp["job"] != job:
            problems.append(f"block {job['id']}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        block_files[cp["npz"]] = digest
        rows.extend(payload["rows"])
    seeds = [r["seed"] for r in rows]
    pc2 = {"verification_units_pass": bool(ver.get("pass")), "blocks": len(config["jobs"]), "units": len(rows),
           "unique_seeds": len(set(seeds)) == len(seeds), "seed_range": [min(seeds), max(seeds)],
           "problems": problems}
    ok2 = (pc2["verification_units_pass"] and pc2["blocks"] == N_BLOCKS and pc2["units"] == N_BLOCKS * BLOCK
           and pc2["unique_seeds"] and sorted(seeds) == list(range(SEED_LO, SEED_HI + 1)) and not problems)
    print("PC2 input identity:", "PASS" if ok2 else "FAIL", json.dumps(pc2), flush=True)
    if not ok2:
        return 4

    # PC1: the same functions reproduce the recompute run on P2500 and P500.
    hb("PC1")
    s4 = json.loads((SRC_RUN / "evidence/stage4_raw.json").read_text(encoding="utf-8"))
    s4b = json.loads((SRC_RUN / "evidence/stage4b_raw.json").read_text(encoding="utf-8"))
    rec = json.loads((REC_RUN / "results/analysis.json").read_text(encoding="utf-8"))
    hist = {"P500": s4["rows"], "P2500": s4["rows"] + s4b["rows"]}
    pc1_diffs, pc1_fields = [], 0
    hist_results = {}
    for name, hrows in hist.items():
        hist_results[name] = {}
        for w in WINDOWS:
            cell = estimands(hrows, w)
            hist_results[name][str(w)] = cell
            ref = rec["results"][name][str(w)]
            for est in ("E1_raw_bias", "E2_corrected_bias", "E3_magnitude_reduction", "E4_per_unit_abs_change"):
                for k in ("point", "lo", "hi"):
                    pc1_diffs.append(abs(cell[est][k] - ref[est][k]))
                    pc1_fields += 1
    pc1 = {"fields": pc1_fields, "max_abs_diff": max(pc1_diffs)}
    ok1 = pc1_fields == 2 * len(WINDOWS) * 12 and pc1["max_abs_diff"] <= TOL
    print("PC1 recompute reproduction:", "PASS" if ok1 else "FAIL", json.dumps(pc1), flush=True)
    if not ok1:
        return 5

    # PC3 engine invariant on the new sample.
    inv = []
    for w in WINDOWS:
        _, raw, _, _, _ = columns(rows, w)
        a = bca(raw)
        b = bca_engine([raw], mean_stat)
        inv.append(max(abs(float(a[k]) - b[k]) for k in range(3)))
    ok3 = max(inv) <= TOL
    print("PC3 engine invariant:", "PASS" if ok3 else "FAIL", "max_abs_diff=%.3e" % max(inv), flush=True)
    if not ok3:
        return 5

    # Primary computation on the new sample N5000.
    results = {}
    csv_rows = []
    for w in WINDOWS:
        hb("primary", w=w)
        cell = estimands(rows, w)
        results[str(w)] = cell
        for est in ("E1_raw_bias", "E2_corrected_bias", "E3_magnitude_reduction", "E4_per_unit_abs_change"):
            csv_rows.append(["N5000", w, est, "bca_primary", SEED, cell["n_units"], cell[est]["point"], cell[est]["lo"],
                             cell[est]["hi"]])
        csv_rows.append(["N5000", w, "E5_trace_sd_ratio", "point", "", cell["n_units"], cell["E5_trace_sd_ratio"], "", ""])

    # Independent second method.
    hb("scipy")
    scipy_check, ok6 = {}, True
    for w in WINDOWS:
        _, raw, cor, _, _ = columns(rows, w)
        cell = results[str(w)]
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
            scipy_check[str(w)][est] = {"lo": lo, "hi": hi, "point": point, "diff_over_width_lo": d_lo / width,
                                        "diff_over_width_hi": d_hi / width, "pass": passed}
            csv_rows.append(["N5000", w, est, "scipy_bca_independent", SCIPY_SEED, int(raw.size), point, lo, hi])
    print("independent scipy BCa check:", "PASS" if ok6 else "FAIL", flush=True)
    if not ok6:
        print(json.dumps(scipy_check, indent=1))
        return 6

    # Monte Carlo sensitivity (descriptive).
    hb("sensitivity")
    sensitivity = {}
    for w in WINDOWS:
        _, raw, cor, _, _ = columns(rows, w)
        los = [results[str(w)]["E3_magnitude_reduction"]["lo"]]
        his = [results[str(w)]["E3_magnitude_reduction"]["hi"]]
        for sd in SENS_SEEDS:
            _, lo, hi, _ = bca_engine([raw, cor], magnitude_stat, seed=sd)
            los.append(lo)
            his.append(hi)
            csv_rows.append(["N5000", w, "E3_magnitude_reduction", "bca_sensitivity", sd, int(raw.size),
                             results[str(w)]["E3_magnitude_reduction"]["point"], lo, hi])
        sensitivity[str(w)] = {"seeds": [SEED] + SENS_SEEDS, "lo": los, "hi": his,
                               "sd_lo": float(np.std(los, ddof=1)), "sd_hi": float(np.std(his, ddof=1))}

    # Pre-declared directional decision (protocol section 5).
    criteria, verdicts = [], {}
    for w in PRIMARY_WINDOWS:
        e3 = results[str(w)]["E3_magnitude_reduction"]
        verdict = "confirmed" if e3["hi"] < 0.0 else ("reverse" if e3["lo"] > 0.0 else "not_confirmed")
        verdicts[str(w)] = verdict
        criteria.append({"criterion_id": f"C-{w}", "statistic": "E3 = |mean dev_corr| - |mean dev_raw|",
                         "window": w, "point": e3["point"], "ci95": [e3["lo"], e3["hi"]],
                         "rule": "confirmed if upper < 0; reverse if lower > 0; otherwise not_confirmed",
                         "threshold": 0.0, "direction": {"expected": "negative",
                                                         "observed": "negative" if e3["point"] < 0 else "nonnegative"},
                         "result": verdict, "discriminator": True,
                         "contributes_to": "H5 overall label"})
    vs = list(verdicts.values())
    if "reverse" in vs:
        label = "reverse"
    elif all(v == "confirmed" for v in vs):
        label = "confirmed"
    elif vs.count("confirmed") == 1:
        label = "partially_confirmed"
    else:
        label = "not_confirmed"
    k5 = {"applies_to_windows_not_confirmed": [w for w in PRIMARY_WINDOWS if verdicts[str(w)] != "confirmed"],
          "correction_not_shown_practically_useful": label in ("not_confirmed", "reverse")}

    r = results
    mapping = {
        "P500_E3": {w: [fmt(rec["results"]["P500"][w]["E3_magnitude_reduction"][k], 4) for k in ("point", "lo", "hi")]
                    for w in ("20", "40")},
        "N5000_E1_point": {w: fmt(r[w]["E1_raw_bias"]["point"], 4) for w in ("20", "40")},
        "N5000_E2_point": {w: fmt(r[w]["E2_corrected_bias"]["point"], 4) for w in ("20", "40")},
        "N5000_E3": {w: [fmt(r[w]["E3_magnitude_reduction"][k], 4) for k in ("point", "lo", "hi")] for w in ("20", "40")},
        "N5000_E4": {w: [fmt(r[w]["E4_per_unit_abs_change"][k], 5) for k in ("point", "lo", "hi")] for w in ("20", "40")},
        "N5000_E5_range": [fmt(min(r[w]["E5_trace_sd_ratio"] for w in r), 2), fmt(max(r[w]["E5_trace_sd_ratio"] for w in r), 2)],
        "N5000_readings": {w: r[w]["readings"] for w in ("20", "40")},
    }
    digest_text = "".join(f"{v}  {k}\n" for k, v in sorted(block_files.items()))
    payload = {
        "run_id": RUN.name, "change_id": CHANGE_ID, "operation_id": "SOFTMCC-ROUND-B-STAGE4-CONFIRMATION-20261016",
        "protocol": {"path": PROTOCOL.relative_to(PROJECT).as_posix(), "sha256": sha_file(PROTOCOL),
                     "lock_verify": lock.stdout.strip()},
        "evidence_kind": "prospective-confirmation",
        "code": {"path": Path(__file__).resolve().relative_to(PROJECT.resolve()).as_posix(), "sha256": sha_file(__file__),
                 "verbatim_engine_sources": verb},
        "environment": {"python": sys.version, "executable": sys.executable, "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform(), "host": platform.node()},
        "settings": {"nboot": NBOOT, "seed": SEED, "scipy_seed": SCIPY_SEED, "sensitivity_seeds": SENS_SEEDS,
                     "alpha": 0.05, "tolerance": TOL, "scipy_relative_tolerance": SCIPY_REL_TOL},
        "population_contract": {
            "aggregation_unit": "one seeded stationary stream; per window the mean over its ten evaluation positions minus its own 200,000-observation reference",
            "population_rule": "every unit of the 100 verified blocks; window w included when str(w) is present",
            "included_population": {"N5000": "seeds 7000-11999", "units": len(rows)},
            "excluded_population": {str(w): results[str(w)]["units_missing_window"] for w in WINDOWS},
            "weighting_and_denominator": "equal weight per unit; denominator = units with the window",
        },
        "positive_controls": {"PC1": pc1, "PC2": pc2, "PC3_engine_invariant_max_abs_diff": max(inv)},
        "historical_reproduction": hist_results,
        "results": {"N5000": results},
        "decision": {"criteria": criteria, "per_window": verdicts, "h5_label": label, "k5": k5},
        "h5_label": label,
        "independent_method": scipy_check,
        "mc_sensitivity_E3": sensitivity,
        "manuscript_mapping": mapping,
        "raw_input_digest": {"files": block_files, "manifest_sha256": hashlib.sha256(digest_text.encode("ascii")).hexdigest(),
                             "cell_count": len(rows), "unit_window_cells": len(rows) * len(WINDOWS)},
        "elapsed_seconds": time.perf_counter() - T0,
    }
    out = RUN / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_bytes(json.dumps(payload, indent=1).encode("utf-8"))
    (out / "decision_criteria.json").write_bytes(json.dumps(
        {"run_id": RUN.name, "change_id": CHANGE_ID, "criteria": criteria, "h5_label": label, "k5": k5},
        indent=1).encode("utf-8"))
    with open(out / "intervals.csv", "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["sample", "w", "estimand", "method", "seed", "n_units", "point", "lo", "hi"])
        wr.writerows(csv_rows)
    hb("report")
    for w in WINDOWS:
        c = results[str(w)]
        e1, e2, e3, e4 = (c["E1_raw_bias"], c["E2_corrected_bias"], c["E3_magnitude_reduction"], c["E4_per_unit_abs_change"])
        print(f" w={w:<4d} n={c['n_units']} E1 {e1['point']:+.6f} [{e1['lo']:+.6f}, {e1['hi']:+.6f}]"
              f" E2 {e2['point']:+.6f} [{e2['lo']:+.6f}, {e2['hi']:+.6f}]"
              f" E3 {e3['point']:+.6f} [{e3['lo']:+.6f}, {e3['hi']:+.6f}]"
              f" E4 {e4['point']:+.6f} [{e4['lo']:+.6f}, {e4['hi']:+.6f}] E5 {c['E5_trace_sd_ratio']:.4f}")
    print("decision:", json.dumps(payload["decision"]))
    print("manuscript mapping:", json.dumps(mapping))
    print("analysis.json sha256:", sha_file(out / "analysis.json"))
    hb("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
