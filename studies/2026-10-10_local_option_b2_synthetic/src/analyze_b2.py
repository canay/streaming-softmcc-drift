"""B2 analysis (FINAL protocol B2 sections 3-4). Reads units/*.json of a completed run and
writes results/units.csv, results/analysis.json and the CSV tables. Frozen before results.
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
    BASE_SEED, BOOT_B, MARGIN, MEMORY_INDEX, bca_median_intervals, cliffs_delta, family_label, finite, holm,
    paired_contrast, sanitize, stable_seed, superiority_label,
)

WINDOWS = (20, 40, 100, 200, 500)
LOCAL_SOFT = [f"win{w}" for w in WINDOWS] + [f"fad{w}" for w in WINDOWS]
LOCAL_AP = [f"win{w}" for w in WINDOWS]


def load_units(run: Path):
    rows, units = [], []
    for path in sorted((run / "units").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(data["rows"])
        units.append({k: v for k, v in data.items() if k != "rows"})
    return pd.DataFrame(rows), units


def local_vs_cumulative(df, arm, family, locals_, seed_rule):
    """Seed-paired cumulative-minus-local MATE contrasts; positive favors local."""
    sub = df[(df.arm == arm) & (df.family == family)]
    pivot = sub.pivot(index="seed", columns="estimator", values="mate")
    contrasts = []
    for name in locals_:
        pair = pivot[["cum", name]].dropna()
        diff = (pair["cum"] - pair[name]).to_numpy()
        stats = paired_contrast(diff, seed=seed_rule(name))
        stats.update({
            "arm": arm, "family": family, "local_estimator": name, "comparator": "cum",
            "mean_cumulative_mate": finite(pair["cum"].mean()), "mean_local_mate": finite(pair[name].mean()),
            "median_cumulative_mate": finite(pair["cum"].median()), "median_local_mate": finite(pair[name].median()),
            "closure_percent": finite(100.0 * (1.0 - pair[name].mean() / pair["cum"].mean())) if finite(pair["cum"].mean()) else None,
            "cliffs_delta_local_vs_cumulative": cliffs_delta(pair[name].to_numpy(), pair["cum"].to_numpy()),
            "dropped_units_undefined": int(len(pivot) - len(pair)),
        })
        contrasts.append(stats)
    adjusted = holm([c["wilcoxon_p"] for c in contrasts])
    for c, hp in zip(contrasts, adjusted):
        c["holm_p"] = float(hp)
        c["label"] = superiority_label(c, hp)
    return {"arm": arm, "family": family, "n_contrasts": len(contrasts),
            "family_label": family_label(c["label"] for c in contrasts), "contrasts": contrasts}


def kernel_shape(df, arm, family):
    """Window minus fading MATE at matched memory; positive favors fading (Table 3 convention);
    TOST at +/- 0.005 on the 90 percent BCa interval of the seed-paired median."""
    sub = df[(df.arm == arm) & (df.family == family)]
    pivot = sub.pivot(index="seed", columns="estimator", values="mate")
    contrasts = []
    for w in WINDOWS:
        pair = pivot[[f"win{w}", f"fad{w}"]].dropna()
        diff = (pair[f"win{w}"] - pair[f"fad{w}"]).to_numpy()
        stats = paired_contrast(diff, seed=BASE_SEED + MEMORY_INDEX[f"win{w}"])
        stats.update({"arm": arm, "family": family, "w": int(w), "contrast": f"win{w}_minus_fad{w}",
                      "fading_better_count": stats["positive_count"], "window_better_count": stats["negative_count"],
                      "margin": MARGIN, "dropped_units_undefined": int(len(pivot) - len(pair))})
        contrasts.append(stats)
    adjusted = holm([c["wilcoxon_p"] for c in contrasts])
    for c, hp in zip(contrasts, adjusted):
        c["holm_p"] = float(hp)
        c["equivalence_label"] = "equivalent_within_margin" if c["tost_equivalent_within_margin"] else "equivalence_not_shown"
    return {"arm": arm, "family": family, "margin": MARGIN,
            "all_five_equivalent": all(c["tost_equivalent_within_margin"] for c in contrasts), "contrasts": contrasts}


def descriptive(df):
    rows = []
    for (arm, family, est), g in df.groupby(["arm", "family", "estimator"]):
        rows.append({"arm": arm, "family": family, "estimator": est, "n_units": int(len(g)),
                     "median_mate": finite(g.mate.median()), "mean_mate": finite(g.mate.mean()),
                     "median_tail_gap": finite(g.tail_gap.median()), "median_trace_sd": finite(g.trace_sd.median()),
                     "mean_undefined_rate": finite(g.undefined_rate.mean()),
                     "mean_mate_undefined_count": finite(g.mate_undefined_count.mean()),
                     "units_with_undefined_mate": int(g.mate.isna().sum())})
    return rows


def stationary_deviation(df):
    sub = df[(df.arm == "stationary") & (df.family == "soft_mcc")]
    rows = []
    for est, g in sub.groupby("estimator"):
        dev = g.stationary_abs_dev.dropna().to_numpy()
        sd = g.trace_sd.dropna().to_numpy()
        theta, intervals, _ = bca_median_intervals(dev, seed=stable_seed("b2", "stationary", est, "absdev"))
        rows.append({"estimator": est, "n_units": int(len(g)), "median_abs_dev_vs_batch": theta,
                     "bca95_low": intervals[0.05][0], "bca95_high": intervals[0.05][1],
                     "mean_abs_dev_vs_batch": finite(np.mean(dev)) if len(dev) else None,
                     "median_trace_sd": finite(np.median(sd)) if len(sd) else None,
                     "mean_trace_sd": finite(np.mean(sd)) if len(sd) else None})
    return rows


def joint_probe(df):
    out = []
    for arm in ("joint_under", "joint_over", "joint_shift"):
        sub = df[(df.arm == arm) & (df.family == "soft_mcc")]
        pivot = sub.pivot(index="seed", columns="estimator", values="mate")
        for est in ["cum"] + LOCAL_SOFT:
            g = sub[sub.estimator == est]
            vals = g.mate.dropna().to_numpy()
            theta, intervals, _ = bca_median_intervals(vals, seed=stable_seed("b2", arm, est, "mate"))
            row = {"arm": arm, "estimator": est, "n_units": int(len(g)), "median_mate": theta,
                   "mate_bca95_low": intervals[0.05][0], "mate_bca95_high": intervals[0.05][1],
                   "median_tail_gap": finite(g.tail_gap.median()), "median_trace_sd": finite(g.trace_sd.median()),
                   "mean_undefined_rate": finite(g.undefined_rate.mean())}
            if est != "cum":
                pair = pivot[["cum", est]].dropna()
                stats = paired_contrast((pair["cum"] - pair[est]).to_numpy(), seed=stable_seed("b2", arm, est, "cum_minus_local"))
                row.update({"paired_cum_minus_local_median": stats["median"], "paired_bca95_low": stats["bca95_low"],
                            "paired_bca95_high": stats["bca95_high"], "paired_wilcoxon_p_unadjusted": stats["wilcoxon_p"],
                            "local_better_count": stats["positive_count"]})
            out.append(row)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    df, units = load_units(run)
    results = run / "results"
    results.mkdir(exist_ok=True)
    df.to_csv(results / "units.csv", index=False, lineterminator="\n")

    def primary_seed(name):
        return BASE_SEED + MEMORY_INDEX[name]

    primary = local_vs_cumulative(df, "abrupt", "soft_mcc", LOCAL_SOFT, primary_seed)
    secondary = {
        "abrupt_hard_mcc": local_vs_cumulative(df, "abrupt", "hard_mcc", LOCAL_SOFT, lambda n: stable_seed("b2", "abrupt", "hard_mcc", n)),
        "abrupt_ap": local_vs_cumulative(df, "abrupt", "ap", LOCAL_AP, lambda n: stable_seed("b2", "abrupt", "ap", n)),
    }
    for regime in ("gradual", "recurring"):
        secondary[f"{regime}_soft_mcc"] = local_vs_cumulative(df, regime, "soft_mcc", LOCAL_SOFT, lambda n, r=regime: stable_seed("b2", r, "soft_mcc", n))
        secondary[f"{regime}_hard_mcc"] = local_vs_cumulative(df, regime, "hard_mcc", LOCAL_SOFT, lambda n, r=regime: stable_seed("b2", r, "hard_mcc", n))
        secondary[f"{regime}_ap"] = local_vs_cumulative(df, regime, "ap", LOCAL_AP, lambda n, r=regime: stable_seed("b2", r, "ap", n))
    shape = {"abrupt_soft_mcc": kernel_shape(df, "abrupt", "soft_mcc"), "abrupt_hard_mcc": kernel_shape(df, "abrupt", "hard_mcc")}
    for regime in ("gradual", "recurring"):
        shape[f"{regime}_soft_mcc"] = kernel_shape(df, regime, "soft_mcc")
    stationary = stationary_deviation(df)
    joint = joint_probe(df)
    desc = descriptive(df)

    pd.DataFrame(primary["contrasts"]).to_csv(results / "primary_local_vs_cumulative.csv", index=False, lineterminator="\n")
    pd.DataFrame([c for fam in secondary.values() for c in fam["contrasts"]]).to_csv(results / "secondary_local_vs_cumulative.csv", index=False, lineterminator="\n")
    pd.DataFrame([c for fam in shape.values() for c in fam["contrasts"]]).to_csv(results / "kernel_shape_tost.csv", index=False, lineterminator="\n")
    pd.DataFrame(stationary).to_csv(results / "stationary_deviation.csv", index=False, lineterminator="\n")
    pd.DataFrame(joint).to_csv(results / "joint_probe.csv", index=False, lineterminator="\n")
    pd.DataFrame(desc).to_csv(results / "descriptive_summary.csv", index=False, lineterminator="\n")

    analysis = {
        "operation_id": "B1B2-PROTOCOL-20261010", "run_id": run.name,
        "settings": {"bootstrap_b": BOOT_B, "margin": MARGIN, "base_seed": BASE_SEED, "memory_index": MEMORY_INDEX,
                     "superiority_rule": "bca95_low > 0 and holm_p < 0.05 (directional; opposite significance = reverse)",
                     "tost_rule": "90% BCa interval of the seed-paired median inside (-margin, +margin)"},
        "n_units": int(df[["arm", "seed"]].drop_duplicates().shape[0]),
        "units_per_arm": {k: int(v) for k, v in df.groupby("arm").seed.nunique().items()},
        "primary": primary, "secondary": secondary, "kernel_shape": shape,
        "stationary_deviation": stationary, "joint_probe": joint, "descriptive": desc,
        "primary_label": primary["family_label"],
    }
    analysis = sanitize(analysis)
    (results / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"primary_label": primary["family_label"], "n_units": analysis["n_units"], "units_per_arm": analysis["units_per_arm"],
                      "secondary_labels": {k: v["family_label"] for k, v in secondary.items()},
                      "kernel_shape_all_five_equivalent": {k: v["all_five_equivalent"] for k, v in shape.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
