"""B1 analysis (FINAL protocol B1 sections 6-7). Reads units/*.json of a completed run,
cross-checks the fixed-estimator MATE values against the B2 run, applies the four-way
kill-question rule to the primary pair and writes the secondary tables. Frozen before results.
Operation B1B2-PROTOCOL-20261010."""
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
sys.path.insert(0, str(HERE))

from b1b2_stats import (  # noqa: E402
    BASE_SEED, BOOT_B, MARGIN, MEMORY_INDEX, bca_median_intervals, finite, four_way_decision, holm,
    paired_contrast, sanitize, stable_seed,
)

WINDOWS = (20, 40, 100, 200, 500)
LOCAL = [f"win{w}" for w in WINDOWS] + [f"fad{w}" for w in WINDOWS]
NEW = ["adwin0.002", "adwin0.02", "adwin0.2", "ddm_reset", "ph_reset"]
PRIMARY_FIXED = "fad100"
PRIMARY_ADAPTIVE = "adwin0.002"


def load(run: Path):
    syn_rows, anchor_rows, summary_rows, units = [], [], [], []
    for path in sorted((run / "units").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["kind"] == "synthetic":
            syn_rows.extend(data["rows"])
        else:
            anchor_rows.extend(data["anchor_rows"])
            summary_rows.extend(data["summary_rows"])
        units.append({k: v for k, v in data.items() if k not in ("rows", "anchor_rows", "summary_rows")})
    return pd.DataFrame(syn_rows), pd.DataFrame(anchor_rows), pd.DataFrame(summary_rows), units


def crosscheck_with_b2(syn, b2_run: Path):
    """The fixed estimators were recomputed in B1 on the same streams; they must equal the
    B2 values (same code, same inputs) to within 1e-12, read from the B2 unit JSON files."""
    rows = []
    for path in sorted((b2_run / "units").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["arm"] in ("abrupt", "gradual", "recurring", "stationary"):
            rows.extend(r for r in data["rows"] if r["family"] == "soft_mcc")
    b2 = pd.DataFrame(rows)
    fixed = syn[syn.estimator.isin(["cum"] + LOCAL)]
    merged = fixed.merge(b2[["arm", "seed", "estimator", "mate", "tail_gap", "trace_sd"]], left_on=["regime", "seed", "estimator"],
                         right_on=["arm", "seed", "estimator"], suffixes=("_b1", "_b2"))
    gaps = {}
    for col in ("mate", "tail_gap", "trace_sd"):
        a = merged[f"{col}_b1"].to_numpy(dtype=float)
        b = merged[f"{col}_b2"].to_numpy(dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        gaps[col] = {"max_abs_difference": float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0,
                     "nan_pattern_equal": bool(np.array_equal(np.isfinite(a), np.isfinite(b))), "rows": int(len(merged))}
    ok = all(g["max_abs_difference"] <= 1e-12 and g["nan_pattern_equal"] for g in gaps.values()) and len(merged) == len(fixed) and len(fixed) > 0
    return {"rows_compared": int(len(merged)), "expected_rows": int(len(fixed)), "tolerance": 1e-12, "gaps": gaps, "pass": bool(ok)}


def contrast(pivot, fixed, new, seed):
    pair = pivot[[fixed, new]].dropna()
    diff = (pair[fixed] - pair[new]).to_numpy()  # positive favors the adaptive / reset estimator
    stats = paired_contrast(diff, seed=seed)
    stats.update({"fixed": fixed, "new": new, "decision_four_way": four_way_decision(stats) if len(pair) else "no_defined_pairs",
                  "mean_fixed_mate": finite(pair[fixed].mean()), "mean_new_mate": finite(pair[new].mean()),
                  "median_fixed_mate": finite(pair[fixed].median()), "median_new_mate": finite(pair[new].median()),
                  "dropped_units_undefined": int(len(pivot) - len(pair))})
    return stats


def synthetic_analysis(syn):
    out = {"regimes": {}}
    for regime in ("abrupt", "gradual", "recurring", "stationary"):
        sub = syn[syn.regime == regime]
        pivot_mate = sub.pivot(index="seed", columns="estimator", values="mate")
        pivot_sd = sub.pivot(index="seed", columns="estimator", values="trace_sd")
        reg = {}
        if regime == "abrupt":
            primary = contrast(pivot_mate, PRIMARY_FIXED, PRIMARY_ADAPTIVE, BASE_SEED + 100)
            reg["primary"] = primary
            reg["primary_decision"] = primary["decision_four_way"]
            reg["delta_sensitivity"] = [contrast(pivot_mate, PRIMARY_FIXED, n, stable_seed("b1", "sensitivity", n)) for n in ("adwin0.02", "adwin0.2")]
        if regime != "stationary":
            families = {}
            for new in NEW:
                rows = [contrast(pivot_mate, fixed, new, BASE_SEED + MEMORY_INDEX[fixed] if regime == "abrupt" else stable_seed("b1", regime, new, fixed)) for fixed in LOCAL]
                adjusted = holm([r["wilcoxon_p"] for r in rows])
                for r, hp in zip(rows, adjusted):
                    r["holm_p"] = float(hp)
                cum = contrast(pivot_mate, "cum", new, BASE_SEED + MEMORY_INDEX["cum"] if regime == "abrupt" else stable_seed("b1", regime, new, "cum"))
                cum["holm_p"] = None
                cum["note"] = "separate unadjusted comparison"
                families[new] = {"local_family": rows, "cumulative_contrast": cum,
                                 "decisions": {r["fixed"]: r["decision_four_way"] for r in rows}}
            reg["secondary_families"] = families
        else:
            sd_rows = []
            for new in NEW:
                for fixed in LOCAL + ["cum"]:
                    pair = pivot_sd[[fixed, new]].dropna()
                    stats = paired_contrast((pair[fixed] - pair[new]).to_numpy(), seed=stable_seed("b1", "stationary_sd", new, fixed))
                    stats.update({"fixed": fixed, "new": new, "median_fixed_sd": finite(pair[fixed].median()), "median_new_sd": finite(pair[new].median())})
                    sd_rows.append(stats)
            reg["trace_sd_contrasts"] = sd_rows
        # descriptive per estimator
        desc = []
        for est, g in sub.groupby("estimator"):
            row = {"regime": regime, "estimator": est, "n_units": int(len(g)), "median_mate": finite(g.mate.median()),
                   "mean_mate": finite(g.mate.mean()), "median_tail_gap": finite(g.tail_gap.median()),
                   "median_trace_sd": finite(g.trace_sd.median()), "mean_undefined_rate": finite(g.undefined_rate.mean()),
                   "units_with_undefined_mate": int(g.mate.isna().sum())}
            if est.startswith("adwin"):
                for k in (250, 500, 1000):
                    col = f"width_at_{k}"
                    if col in g:
                        vals = g[col].dropna().to_numpy(dtype=float)
                        row[f"width_at_{k}_median"] = finite(np.median(vals)) if len(vals) else None
                        row[f"width_at_{k}_q25"] = finite(np.quantile(vals, 0.25)) if len(vals) else None
                        row[f"width_at_{k}_q75"] = finite(np.quantile(vals, 0.75)) if len(vals) else None
                        row[f"width_at_{k}_min"] = finite(np.min(vals)) if len(vals) else None
                        row[f"width_at_{k}_max"] = finite(np.max(vals)) if len(vals) else None
                if "width_final" in g:
                    row["width_final_median"] = finite(g.width_final.median())
            if est in ("ddm_reset", "ph_reset") and "n_alarms" in g:
                row["n_alarms_median"] = finite(g.n_alarms.median())
                row["n_alarms_mean"] = finite(g.n_alarms.mean())
                row["alarms_before_t0_mean"] = finite(g.alarms_before_t0.mean()) if "alarms_before_t0" in g else None
                delays = g.first_alarm_delay_after_t0.dropna().to_numpy(dtype=float) if "first_alarm_delay_after_t0" in g else np.array([])
                row["first_alarm_delay_median"] = finite(np.median(delays)) if len(delays) else None
                row["first_alarm_delay_q25"] = finite(np.quantile(delays, 0.25)) if len(delays) else None
                row["first_alarm_delay_q75"] = finite(np.quantile(delays, 0.75)) if len(delays) else None
                row["units_without_alarm_after_t0"] = int(len(g) - len(delays))
            desc.append(row)
        reg["descriptive"] = desc
        out["regimes"][regime] = reg
    return out


def ordered_analysis(anchors, summary):
    strata = summary.to_dict("records")
    paired = []
    if len(anchors):
        for (dataset, learner), g in anchors.groupby(["dataset", "learner"]):
            pivot = g.pivot(index="anchor", columns="estimator", values="future_gap")
            n_anchors = int(len(pivot))
            need = max(2, math.ceil(0.5 * n_anchors))
            for new in NEW:
                if new not in pivot:
                    continue
                for fixed in ["cum"] + LOCAL:
                    if fixed not in pivot:
                        continue
                    pair = pivot[[fixed, new]].dropna()
                    diff = (pair[fixed] - pair[new]).to_numpy()
                    paired.append({"dataset": dataset, "learner": learner, "fixed": fixed, "new": new,
                                   "n_anchors": n_anchors, "n_common_valid": int(len(pair)), "eligible_pair": bool(len(pair) >= need),
                                   "mean_gap_fixed_common": finite(pair[fixed].mean()) if len(pair) else None,
                                   "mean_gap_new_common": finite(pair[new].mean()) if len(pair) else None,
                                   "mean_difference_fixed_minus_new": finite(np.mean(diff)) if len(diff) else None,
                                   "new_better_anchors": int(np.sum(diff > 0)), "fixed_better_anchors": int(np.sum(diff < 0)),
                                   "direction": ("adaptive_better" if np.mean(diff) > 0 else "fixed_better" if np.mean(diff) < 0 else "tie") if len(diff) else "no_common_valid_anchor"})
    counts = {}
    for row in paired:
        if row["eligible_pair"] and row["direction"] in ("adaptive_better", "fixed_better"):
            key = row["new"]
            counts.setdefault(key, {"adaptive_better": 0, "fixed_better": 0, "eligible_pairs": 0})
            counts[key][row["direction"]] += 1
            counts[key]["eligible_pairs"] += 1
    return {"strata": strata, "paired_common_valid": paired, "eligible_pair_counts": counts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--b2-run", required=True, help="B2 run folder (units/*.json) for the fixed-estimator cross-check")
    args = parser.parse_args()
    run = Path(args.run).resolve()
    syn, anchors, summary, units = load(run)
    results = run / "results"
    results.mkdir(exist_ok=True)
    syn.to_csv(results / "units.csv", index=False, lineterminator="\n")
    anchors.to_csv(results / "ordered_anchors.csv", index=False, lineterminator="\n")
    summary.to_csv(results / "ordered_strata.csv", index=False, lineterminator="\n")
    cross = crosscheck_with_b2(syn, Path(args.b2_run))
    synthetic = synthetic_analysis(syn)
    ordered = ordered_analysis(anchors, summary)
    pd.DataFrame(ordered["paired_common_valid"]).to_csv(results / "ordered_paired_common_valid.csv", index=False, lineterminator="\n")
    abrupt = synthetic["regimes"]["abrupt"]
    pd.DataFrame([abrupt["primary"]] + abrupt["delta_sensitivity"]).to_csv(results / "primary_pair_and_sensitivity.csv", index=False, lineterminator="\n")
    sec_rows = []
    for regime, reg in synthetic["regimes"].items():
        for new, fam in reg.get("secondary_families", {}).items():
            for r in fam["local_family"] + [fam["cumulative_contrast"]]:
                sec_rows.append({"regime": regime, **r})
    pd.DataFrame(sec_rows).to_csv(results / "secondary_fixed_vs_new.csv", index=False, lineterminator="\n")
    pd.DataFrame([d for reg in synthetic["regimes"].values() for d in reg["descriptive"]]).to_csv(results / "descriptive_summary.csv", index=False, lineterminator="\n")
    analysis = {
        "operation_id": "B1B2-PROTOCOL-20261010", "run_id": run.name,
        "settings": {"bootstrap_b": BOOT_B, "margin": MARGIN, "base_seed": BASE_SEED, "primary_pair": [PRIMARY_FIXED, PRIMARY_ADAPTIVE],
                     "primary_bootstrap_seed": BASE_SEED + 100, "decision_rule": "adaptive_better: bca95_low > +margin; fixed_better: bca95_high < -margin; equivalent: 90% BCa inside (-margin, +margin); otherwise inconclusive"},
        "b2_crosscheck": cross, "synthetic": synthetic, "ordered": ordered,
        "primary_decision": abrupt["primary_decision"],
        "n_synthetic_units": int(syn[["regime", "seed"]].drop_duplicates().shape[0]), "n_ordered_units": int(len(summary[["dataset", "learner"]].drop_duplicates())) if len(summary) else 0,
    }
    analysis = sanitize(analysis)
    (results / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"primary_decision": abrupt["primary_decision"], "primary": {k: abrupt["primary"][k] for k in ("median", "bca95_low", "bca95_high", "bca90_low", "bca90_high", "wilcoxon_p", "n_pairs")},
                      "b2_crosscheck_pass": cross["pass"], "n_synthetic_units": analysis["n_synthetic_units"], "n_ordered_units": analysis["n_ordered_units"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
