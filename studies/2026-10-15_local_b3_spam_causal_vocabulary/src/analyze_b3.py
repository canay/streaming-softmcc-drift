"""B3 analysis (FINAL protocol B3 section 5). Reads units/*.json of the completed run and
applies the pre-declared eligibility, support and heterogeneity rules. Frozen before results.
Operation OPTION-B-FINISH-20261010."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
WINDOWS = (20, 40, 100, 200, 500)
LOCAL = [f"win{w}" for w in WINDOWS] + [f"fad{w}" for w in WINDOWS]
NEW = ["adwin0.002", "adwin0.02", "adwin0.2", "ddm_reset", "ph_reset"]


def finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    anchors, strata, units = [], [], []
    for path in sorted((run / "units").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        anchors.extend(d["anchor_rows"])
        strata.extend(d["summary_rows"])
        units.append({k: v for k, v in d.items() if k not in ("anchor_rows", "summary_rows")})
    an = pd.DataFrame(anchors)
    st = pd.DataFrame(strata)
    results = run / "results"
    results.mkdir(exist_ok=True)
    an.to_csv(results / "anchors.csv", index=False, lineterminator="\n")
    st.to_csv(results / "strata.csv", index=False, lineterminator="\n")
    paired = []
    for (dataset, learner), g in an.groupby(["dataset", "learner"]):
        pivot = g.pivot(index="anchor", columns="estimator", values="future_gap")
        n_anchors = int(len(pivot))
        need = max(2, math.ceil(0.5 * n_anchors))
        for a_name in NEW + LOCAL:
            for b_name in ["cum"] + LOCAL:
                if a_name == b_name or a_name not in pivot or b_name not in pivot:
                    continue
                pair = pivot[[b_name, a_name]].dropna()
                diff = (pair[b_name] - pair[a_name]).to_numpy()
                paired.append({"dataset": dataset, "learner": learner, "reference": b_name, "candidate": a_name, "n_anchors": n_anchors,
                               "n_common_valid": int(len(pair)), "eligible_pair": bool(len(pair) >= need), "support_adequate": bool(len(pair) >= 10),
                               "mean_gap_reference": finite(pair[b_name].mean()) if len(pair) else None, "mean_gap_candidate": finite(pair[a_name].mean()) if len(pair) else None,
                               "mean_difference": finite(np.mean(diff)) if len(diff) else None,
                               "direction": ("candidate_better" if np.mean(diff) > 0 else "reference_better" if np.mean(diff) < 0 else "tie") if len(diff) else "no_common_valid_anchor"})
    pr = pd.DataFrame(paired)
    pr.to_csv(results / "paired_common_valid.csv", index=False, lineterminator="\n")
    eligible = pr[pr.eligible_pair]

    def question(reference, candidate):
        sub = eligible[(eligible.reference == reference) & (eligible.candidate == candidate)]
        better = int((sub.direction == "candidate_better").sum())
        worse = int((sub.direction == "reference_better").sum())
        n = int(len(sub))
        agree = max(better, worse) / n if n else 0.0
        return {"reference": reference, "candidate": candidate, "eligible_strata": n, "candidate_better": better, "reference_better": worse,
                "agreement_fraction": agree, "label": ("consistent_" + ("candidate" if better >= worse else "reference")) if n and agree >= 0.75 else "heterogeneous",
                "by_learner": {l: {"candidate_better": int((sub[sub.learner == l].direction == "candidate_better").sum()), "n": int((sub.learner == l).sum())} for l in sorted(sub.learner.unique())},
                "by_dataset": {ds: {"candidate_better": int((sub[sub.dataset == ds].direction == "candidate_better").sum()), "n": int((sub.dataset == ds).sum())} for ds in sorted(sub.dataset.unique())}}

    kernel_q = question("win100", "fad100")
    adaptive_q = question("adwin0.002", "fad100")
    local_vs_cum = {name: question("cum", name) for name in LOCAL}
    new_vs_fixed = {new: {fixed: question(fixed, new)["label"] for fixed in LOCAL + ["cum"]} for new in NEW}
    counts_new_vs_fixed = {new: {fixed: (lambda q: {"candidate_better": q["candidate_better"], "reference_better": q["reference_better"], "n": q["eligible_strata"]})(question(fixed, new)) for fixed in LOCAL + ["cum"]} for new in NEW}
    identity = {u["unit"]: u.get("identity_check") for u in units if u.get("identity_check")}
    analysis = {
        "operation_id": "OPTION-B-FINISH-20261010", "run_id": run.name,
        "n_strata": int(len(st[["dataset", "learner"]].drop_duplicates())), "n_datasets": int(st.dataset.nunique()), "n_learners": int(st.learner.nunique()),
        "strata_eligible_fad100": int(st[(st.estimator == "fad100") & st.eligible_half_rule].shape[0]),
        "strata_support_adequate_fad100": int(st[(st.estimator == "fad100") & (st.support_label == "adequate")].shape[0]),
        "primary_kernel_question": kernel_q, "primary_adaptive_question": adaptive_q,
        "kernel_label": kernel_q["label"], "adaptive_label": adaptive_q["label"],
        "local_vs_cumulative": {k: {"candidate_better": v["candidate_better"], "reference_better": v["reference_better"], "n": v["eligible_strata"], "label": v["label"]} for k, v in local_vs_cum.items()},
        "new_vs_fixed_labels": new_vs_fixed, "new_vs_fixed_counts": counts_new_vs_fixed,
        "historical_learner_identity": identity,
        "positive_rates": {u["unit"]: u["positive_rate"] for u in units}, "n_observations": {u["unit"]: u["n_observations"] for u in units},
        "ineligible_strata_fad100": st[(st.estimator == "fad100") & (~st.eligible_half_rule)][["dataset", "learner", "n_valid_anchors", "n_anchors"]].to_dict("records"),
    }
    (results / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False, default=lambda o: None if (isinstance(o, float) and not math.isfinite(o)) else (o.item() if hasattr(o, "item") else str(o))) + "\n", encoding="utf-8")
    print(json.dumps({k: analysis[k] for k in ("n_strata", "n_datasets", "n_learners", "kernel_label", "adaptive_label", "strata_eligible_fad100")}, indent=2))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("by_learner", "by_dataset")} for k, v in (("kernel", kernel_q), ("adaptive", adaptive_q))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
