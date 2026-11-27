"""B4 analysis (FINAL protocol B4 section 3). Reads raw/units/*.npz of a completed run and
applies the pre-declared decisions. Frozen before results. Operation OPTION-B-FINISH-20261010."""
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
from b4_unit import FAMILIES  # noqa: E402

PREVALENCES = [0.5, 0.2, 0.05]
RHOS = [0.0, 0.3, 0.6, 0.9]
METHODS = ("iid", "hac_l1", "hac_andrews") + FAMILIES
PRIMARY = {"prevalence": 0.5, "rho": 0.6, "w": 100, "kernel": "fading"}
STRESS = {"prevalence": 0.5, "rho": 0.9, "w": 20, "kernel": "fading"}


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (center - half, center + half)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cells = {}
    for job in config["jobs"]:
        path = run / "raw" / "units" / f"{job['di']:02d}_{job['ri']:02d}_{job['block']:03d}.npz"
        with np.load(path, allow_pickle=False) as d:
            key = (job["di"], job["ri"])
            cells.setdefault(key, []).append({k: d[k].copy() for k in d.files})
    coverage_rows, rmse_rows = [], []
    for (di, ri), units in sorted(cells.items()):
        names = list(units[0]["setting_names"].astype(str))
        target = float(units[0]["target"])
        valid = np.concatenate([u["valid"] for u in units])
        support = np.concatenate([u["support"] for u in units])
        raw = np.concatenate([u["raw"] for u in units])
        for j, name in enumerate(names):
            kernel, w = ("window", int(name[6:])) if name.startswith("window") else ("fading", int(name[6:]))
            vj = valid[:, j]
            n = len(vj)
            common = {"prevalence": PREVALENCES[di], "rho": RHOS[ri], "w": w, "kernel": kernel, "target": target, "n_total": n,
                      "n_defined": int(vj.sum()), "undefined_fraction": float(1 - vj.mean()), "support_fraction": float(support[:, j].mean())}
            for method in METHODS:
                low = np.concatenate([u[f"{method}_low"][:, j] for u in units])
                high = np.concatenate([u[f"{method}_high"][:, j] for u in units])
                covered = np.isfinite(low) & np.isfinite(high) & (low <= target) & (high >= target)
                k = int(covered.sum())
                lo, hi = wilson(k, n)
                row = {**common, "method": method, "coverage_joint": k / n, "wilson_low": lo, "wilson_high": hi,
                       "coverage_conditional": float(covered[vj].mean()) if vj.any() else None,
                       "mean_length_defined": float(np.nanmean((high - low)[vj])) if vj.any() else None,
                       "out_of_range_fraction": float(np.nanmean(((low < -1) | (high > 1))[vj])) if vj.any() else None}
                if method in FAMILIES:
                    row["mean_block"] = float(np.nanmean(np.concatenate([u[f"{method}_block"][:, j] for u in units])))
                    row["mean_undefined_resample_fraction"] = float(np.nanmean(np.concatenate([u[f"{method}_undefined_fraction"][:, j] for u in units])))
                if method == "hac_andrews":
                    row["mean_bandwidth"] = float(np.nanmean(np.concatenate([u["bandwidth_andrews"][:, j] for u in units])))
                    row["mean_ar1_rho"] = float(np.nanmean(np.concatenate([u["ar1_rho"][:, j] for u in units])))
                coverage_rows.append(row)
            # RMSE of corrections over defined outputs
            r = raw[:, j][vj]
            err_raw = r - target
            rmse = {"raw": float(np.sqrt(np.mean(err_raw**2))) if len(r) else None}
            corr_iid = np.concatenate([u["iid_second_order_correction"][:, j] for u in units])[vj]
            est = r - corr_iid
            rmse["iid_second_order_unguarded"] = float(np.sqrt(np.mean((est - target) ** 2))) if len(r) else None
            sup = support[:, j][vj]
            est_g = np.where(sup, est, r)
            rmse["iid_second_order_guarded"] = float(np.sqrt(np.mean((est_g - target) ** 2))) if len(r) else None
            for fam in FAMILIES:
                bias = np.concatenate([u[f"{fam}_bias"][:, j] for u in units])[vj]
                ok = np.isfinite(bias)
                est = np.where(ok, r - bias, r)
                rmse[f"{fam}_bootstrap_unguarded"] = float(np.sqrt(np.mean((est - target) ** 2))) if len(r) else None
                est_g = np.where(ok & sup, r - bias, r)
                rmse[f"{fam}_bootstrap_guarded"] = float(np.sqrt(np.mean((est_g - target) ** 2))) if len(r) else None
            rmse_rows.append({**common, **rmse})
    cov = pd.DataFrame(coverage_rows)
    rm = pd.DataFrame(rmse_rows)
    results = run / "results"
    results.mkdir(exist_ok=True)
    cov.to_csv(results / "coverage.csv", index=False, lineterminator="\n")
    rm.to_csv(results / "rmse.csv", index=False, lineterminator="\n")

    def select(df, spec):
        return df[(df.prevalence == spec["prevalence"]) & (df.rho == spec["rho"]) & (df.w == spec["w"]) & (df.kernel == spec["kernel"])]

    prim = select(cov, PRIMARY)
    prim_mbb = prim[prim.method == "mbb_andrews"].iloc[0]
    in_band = 0.90 <= prim_mbb.coverage_joint <= 0.97
    if in_band and prim_mbb.wilson_low > 0.85:
        primary_label = "supported"
    elif in_band:
        primary_label = "partially_supported"
    else:
        primary_label = "negative"
    mid = cov[(cov.w.isin([100, 200])) & (cov.method == "mbb_andrews")]
    mid_median = float(mid.coverage_joint.median())
    admissible = rm[rm.undefined_fraction <= 0.01]
    improving = int((admissible["mbb_andrews_bootstrap_guarded"] < admissible["raw"]).sum())
    stress = select(rm, STRESS).iloc[0]
    stress_ratio = float(stress["mbb_andrews_bootstrap_guarded"] / stress["raw"]) if stress["raw"] else None
    rmse_label = "rmse_improving" if (len(admissible) and improving >= math.ceil(2 * len(admissible) / 3) and stress_ratio is not None and stress_ratio <= 1.05) else "negative"
    primary_methods = {m: {"coverage_joint": float(select(cov, PRIMARY)[select(cov, PRIMARY).method == m].iloc[0].coverage_joint),
                           "wilson": [float(select(cov, PRIMARY)[select(cov, PRIMARY).method == m].iloc[0].wilson_low), float(select(cov, PRIMARY)[select(cov, PRIMARY).method == m].iloc[0].wilson_high)],
                           "mean_length_defined": float(select(cov, PRIMARY)[select(cov, PRIMARY).method == m].iloc[0].mean_length_defined)} for m in METHODS}
    analysis = {
        "operation_id": "OPTION-B-FINISH-20261010", "run_id": run.name,
        "primary_cell": PRIMARY, "primary_method": "mbb_andrews", "primary_label": primary_label,
        "primary_cell_methods": primary_methods,
        "mid_memory_median_coverage_mbb_andrews": mid_median, "mid_memory_cells": int(len(mid)),
        "mid_memory_in_band_count": int(((mid.coverage_joint >= 0.90) & (mid.coverage_joint <= 0.97)).sum()),
        "bias_correction": {"admissible_cells": int(len(admissible)), "mbb_andrews_guarded_rmse_improving_cells": improving,
                            "stress_cell_ratio_guarded_over_raw": stress_ratio, "label": rmse_label,
                            "iid_second_order_guarded_improving_cells": int((admissible["iid_second_order_guarded"] < admissible["raw"]).sum())},
        "coverage_by_method_median_all_cells": {m: float(cov[cov.method == m].coverage_joint.median()) for m in METHODS},
        "n_trajectories_per_cell": int(cov.n_total.iloc[0]), "cells": int(len(rm)),
    }
    (results / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(analysis, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
