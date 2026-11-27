"""Combined 36-stratum analysis for MCC-DRIFT-20261015-B3-SPAM-CAUSAL-VOCABULARY (protocol section 5).

Operation SOFTMCC-ROUND-B-APPLY-A-20261015. Run with the dedicated Python 3.12.7 interpreter.

Steps, each asserted:
  0. positive control: the run's analyze_b3.py (byte-identical to the frozen one) applied to a
     temporary copy of the 36 FROZEN unit records reproduces the frozen strata.csv,
     paired_common_valid.csv and every count of the frozen analysis.json;
  1. the 32 frozen non-Spam unit records match the frozen SHA256SUMS.txt and are copied unchanged
     into <run>/combined/units, together with the four repaired Spam unit records;
  2. analyze_b3.py runs on <run>/combined; the frozen amendment A1 orientation rule is applied to its
     output exactly as tools/optionb_b3_amendment.py applied it to the frozen output;
  3. invariant: every non-Spam row of the combined strata and paired tables equals the frozen row;
  4. <run>/results/analysis.json records frozen-versus-repaired counts and labels and the
     tab:ordered rows built with the same rules as tools/optionb_tables.py table_b3.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FROZEN = PROJECT / "experiments" / "2026-10-10_local_option_b3_ordered_expansion"
RUN = PROJECT / "experiments" / "2026-10-15_local_b3_spam_causal_vocabulary"
SPAM_UNITS = ["spam_gaussian_nb", "spam_sgd_logistic", "spam_sgd_modified_huber", "spam_mlp_online"]
NAMES = {"electricity": "Electricity", "ozone_level": "Ozone", "insects_abrupt_balanced": "INSECTS abrupt",
         "insects_gradual_balanced": "INSECTS gradual", "weather": "NOAA weather", "covertype": "Covertype",
         "airlines": "Airlines", "poker": "Poker hand", "spam": "Spam"}
ORDER = list(NAMES)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_sums() -> dict[str, str]:
    sums = {}
    for line in (FROZEN / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.partition("  ")
        sums[rel.strip()] = digest.strip().lower()
    return sums


def run_analysis(run_dir: Path) -> None:
    result = subprocess.run([sys.executable, "-B", str(RUN / "src" / "analyze_b3.py"), "--run", str(run_dir)],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr


def amendment_a1(results: Path) -> dict:
    a = json.loads((results / "analysis.json").read_text(encoding="utf-8"))
    pr = pd.read_csv(results / "paired_common_valid.csv")
    sub = pr[(pr.reference == "fad100") & (pr.candidate == "adwin0.002") & pr.eligible_pair]
    fad_better = int((sub.direction == "reference_better").sum())
    adwin_better = int((sub.direction == "candidate_better").sum())
    n = int(len(sub))
    frozen_style = a["new_vs_fixed_counts"]["adwin0.002"]["fad100"]
    assert (frozen_style["n"], frozen_style["reference_better"], frozen_style["candidate_better"]) == (n, fad_better, adwin_better)
    agree = max(fad_better, adwin_better) / n if n else 0.0
    label = ("consistent_" + ("candidate" if fad_better >= adwin_better else "reference")) if n and agree >= 0.75 else "heterogeneous"
    return {"candidate": "fad100", "reference": "adwin0.002", "eligible_strata": n, "fading_better": fad_better, "adwin_better": adwin_better,
            "agreement_fraction": agree, "label": label,
            "by_learner": {l: {"fading_better": int((sub[sub.learner == l].direction == "reference_better").sum()), "n": int((sub.learner == l).sum())} for l in sorted(sub.learner.unique())},
            "by_dataset": {d: {"fading_better": int((sub[sub.dataset == d].direction == "reference_better").sum()), "n": int((sub.dataset == d).sum())} for d in sorted(sub.dataset.unique())}}


def table_rows(results: Path) -> dict:
    a = json.loads((results / "analysis.json").read_text(encoding="utf-8"))
    pr = pd.read_csv(results / "paired_common_valid.csv")
    st = pd.read_csv(results / "strata.csv")
    rows = {}
    for ds in ORDER:
        s = st[(st.dataset == ds) & (st.estimator == "fad100")]
        kq = pr[(pr.dataset == ds) & (pr.reference == "win100") & (pr.candidate == "fad100") & pr.eligible_pair]
        aq = pr[(pr.dataset == ds) & (pr.reference == "fad100") & (pr.candidate == "adwin0.002") & pr.eligible_pair]
        cq = pr[(pr.dataset == ds) & (pr.reference == "cum") & (pr.candidate == "fad100") & pr.eligible_pair]
        rows[ds] = {"name": NAMES[ds], "n": int(s.n_observations.iloc[0]), "pos_rate": round(float(a["positive_rates"][f"{ds}_gaussian_nb"]), 2),
                    "anchors": int(s.n_anchors.iloc[0]), "eligible": f"{int(s.eligible_half_rule.sum())}/4",
                    "vs_cumulative": f"{int((cq.direction == 'candidate_better').sum())}/{len(cq)}",
                    "vs_window": f"{int((kq.direction == 'candidate_better').sum())}/{len(kq)}",
                    "vs_adwin": f"{int((aq.direction == 'reference_better').sum())}/{len(aq)}"}
    k = a["primary_kernel_question"]
    c = a["local_vs_cumulative"]["fad100"]
    adw = amendment_a1(results)
    rows["all_strata"] = {"eligible": f"{a['strata_eligible_fad100']}/{a['n_strata']}",
                          "vs_cumulative": f"{c['candidate_better']}/{c['n']}",
                          "vs_window": f"{k['candidate_better']}/{k['eligible_strata']}",
                          "vs_adwin": f"{adw['fading_better']}/{adw['eligible_strata']}",
                          "labels": {"vs_cumulative": c["label"], "vs_window": k["label"], "vs_adwin": adw["label"]}}
    return rows


def counts(results: Path) -> dict:
    a = json.loads((results / "analysis.json").read_text(encoding="utf-8"))
    adw = amendment_a1(results)
    k = a["primary_kernel_question"]
    return {"n_strata": a["n_strata"], "strata_eligible_fad100": a["strata_eligible_fad100"],
            "strata_support_adequate_fad100": a["strata_support_adequate_fad100"],
            "kernel": {"fading_better": k["candidate_better"], "window_better": k["reference_better"], "eligible": k["eligible_strata"],
                       "agreement": k["agreement_fraction"], "label": k["label"], "by_learner": k["by_learner"], "by_dataset": k["by_dataset"]},
            "adaptive_A1": adw,
            "local_vs_cumulative": a["local_vs_cumulative"],
            "new_vs_fixed_counts": a["new_vs_fixed_counts"], "new_vs_fixed_labels": a["new_vs_fixed_labels"],
            "ineligible_strata_fad100": a["ineligible_strata_fad100"]}


def spam_strata(results: Path) -> list[dict]:
    st = pd.read_csv(results / "strata.csv")
    keep = ["dataset", "learner", "estimator", "n_valid_anchors", "n_anchors", "mean_future_gap", "median_future_gap", "eligible_half_rule", "support_label"]
    sub = st[(st.dataset == "spam") & (st.estimator.isin(["cum", "win100", "fad100", "win500", "fad500", "adwin0.002"]))][keep]
    return json.loads(sub.to_json(orient="records"))


def diff_counts(old: dict, new: dict, prefix: str = "") -> list[dict]:
    out = []
    keys = sorted(set(old) | set(new))
    for key in keys:
        o, n = old.get(key), new.get(key)
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(o, dict) and isinstance(n, dict):
            out += diff_counts(o, n, path)
        elif o != n:
            out.append({"field": path, "frozen": o, "repaired": n})
    return out


def main() -> int:
    sums = frozen_sums()
    frozen_units = sorted((FROZEN / "units").glob("*.json"))
    assert len(frozen_units) == 36
    for path in frozen_units:
        assert sha(path) == sums[f"units/{path.name}"], path

    # 0. positive control on the frozen 36 records
    with tempfile.TemporaryDirectory(prefix="b3_frozen_rebuild_") as tmp:
        rebuild = Path(tmp)
        (rebuild / "units").mkdir()
        for path in frozen_units:
            shutil.copy2(path, rebuild / "units" / path.name)
        run_analysis(rebuild)
        control = {}
        for name in ("strata.csv", "paired_common_valid.csv", "anchors.csv"):
            control[name] = sha(rebuild / "results" / name) == sha(FROZEN / "results" / name)
        frozen_counts = counts(FROZEN / "results")
        rebuilt_counts = counts(rebuild / "results")
        control["analysis_counts_equal"] = frozen_counts == rebuilt_counts
        frozen_a1 = json.loads((FROZEN / "results" / "analysis_amendment_a1.json").read_text(encoding="utf-8"))["primary_adaptive_question"]
        control["amendment_a1_equal"] = {k: frozen_a1[k] for k in ("eligible_strata", "fading_better", "adwin_better", "label")} == {k: rebuilt_counts["adaptive_A1"][k] for k in ("eligible_strata", "fading_better", "adwin_better", "label")}
        frozen_table = table_rows(rebuild / "results")
    control["pass"] = all(control.values())
    assert control["pass"], control

    # 1. combined units
    combined = RUN / "combined"
    assert not combined.exists(), combined
    (combined / "units").mkdir(parents=True)
    copied = []
    for path in frozen_units:
        if path.stem in SPAM_UNITS:
            continue
        shutil.copy2(path, combined / "units" / path.name)
        assert sha(combined / "units" / path.name) == sums[f"units/{path.name}"]
        copied.append({"unit": path.stem, "sha256": sums[f"units/{path.name}"], "source": "frozen"})
    for unit in SPAM_UNITS:
        src = RUN / "units" / f"{unit}.json"
        shutil.copy2(src, combined / "units" / src.name)
        copied.append({"unit": unit, "sha256": sha(src), "source": "repaired"})
    assert len(copied) == 36 and sum(1 for c in copied if c["source"] == "repaired") == 4

    # 2. combined analysis + amendment A1
    run_analysis(combined)
    a1 = amendment_a1(combined / "results")
    a1_record = {"amendment": "A1", "operation_id": "SOFTMCC-ROUND-B-APPLY-A-20261015",
                 "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "rule": "frozen amendment A1 of the 2026-10-10 run applied unchanged: stored pair (fad100, adwin0.002), reference_better = fading better, 75 percent rule",
                 "source_sha256": {"analysis.json": sha(combined / "results" / "analysis.json"), "paired_common_valid.csv": sha(combined / "results" / "paired_common_valid.csv")},
                 "primary_adaptive_question": a1, "adaptive_label": a1["label"]}
    (combined / "results" / "analysis_amendment_a1.json").write_text(json.dumps(a1_record, indent=2) + "\n", encoding="utf-8")

    # 3. invariant: non-Spam rows unchanged
    for name in ("strata.csv", "paired_common_valid.csv"):
        old = pd.read_csv(FROZEN / "results" / name)
        new = pd.read_csv(combined / "results" / name)
        old_ns = old[old.dataset != "spam"].reset_index(drop=True)
        new_ns = new[new.dataset != "spam"].reset_index(drop=True)
        pd.testing.assert_frame_equal(old_ns, new_ns, check_exact=True)
        assert len(new[new.dataset == "spam"]) == len(old[old.dataset == "spam"]), name

    # 4. decision artefact
    repaired_counts = counts(combined / "results")
    repaired_table = table_rows(combined / "results")
    differences = diff_counts({k: v for k, v in frozen_counts.items() if k != "adaptive_A1"} | {"adaptive_A1": {k: frozen_counts["adaptive_A1"][k] for k in ("eligible_strata", "fading_better", "adwin_better", "agreement_fraction", "label", "by_learner", "by_dataset")}},
                              {k: v for k, v in repaired_counts.items() if k != "adaptive_A1"} | {"adaptive_A1": {k: repaired_counts["adaptive_A1"][k] for k in ("eligible_strata", "fading_better", "adwin_better", "agreement_fraction", "label", "by_learner", "by_dataset")}})
    analysis = {
        "operation_id": "SOFTMCC-ROUND-B-APPLY-A-20261015", "change_id": "MCC-DRIFT-20261015-B3-SPAM-CAUSAL-VOCABULARY",
        "run_id": RUN.name, "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "repair_status": "completed",
        "repaired_labels": {"kernel": repaired_counts["kernel"]["label"], "adaptive": repaired_counts["adaptive_A1"]["label"],
                            "local_vs_cumulative": {k: v["label"] for k, v in repaired_counts["local_vs_cumulative"].items()}},
        "frozen_labels": {"kernel": frozen_counts["kernel"]["label"], "adaptive": frozen_counts["adaptive_A1"]["label"],
                          "local_vs_cumulative": {k: v["label"] for k, v in frozen_counts["local_vs_cumulative"].items()}},
        "positive_control_frozen_reproduction": control,
        "combined_inputs": copied,
        "non_spam_rows_unchanged": True,
        "frozen": frozen_counts, "repaired": repaired_counts,
        "differences": differences,
        "tab_ordered_rows": {"frozen": frozen_table, "repaired": repaired_table},
        "spam_strata": {"frozen": spam_strata(FROZEN / "results"), "repaired": spam_strata(combined / "results")},
        "combined_outputs_sha256": {name: sha(combined / "results" / name) for name in ("analysis.json", "analysis_amendment_a1.json", "strata.csv", "paired_common_valid.csv", "anchors.csv")},
    }
    (RUN / "results").mkdir(exist_ok=True)
    out = RUN / "results" / "analysis.json"
    out.write_text(json.dumps(analysis, indent=2, default=lambda o: None if (isinstance(o, float) and not math.isfinite(o)) else str(o)) + "\n", encoding="utf-8")
    print(json.dumps({"control": control["pass"], "repaired_labels": analysis["repaired_labels"], "frozen_labels": analysis["frozen_labels"],
                      "n_differences": len(differences), "all_strata_row": {"frozen": frozen_table["all_strata"], "repaired": repaired_table["all_strata"]},
                      "spam_row": {"frozen": frozen_table["spam"], "repaired": repaired_table["spam"]}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
