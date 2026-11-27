"""B3 analysis amendment A1 (orientation of the pre-declared adaptive question).

The frozen analyze_b3.py evaluated the adaptive endpoint as question(reference="adwin0.002",
candidate="fad100"), but its pairing loop stores the contrast only as (reference="fad100",
candidate="adwin0.002"), so the primary_adaptive_question block in results/analysis.json reports
zero eligible strata. This is a code defect in the frozen analysis, not a result. The pre-declared
quantity (count of eligible strata in which fading w=100 has the lower mean future gap than ADWIN
delta 0.002) is already present in the same frozen output under new_vs_fixed_counts, where
'reference_better' means fading better. This script recomputes it from paired_common_valid.csv,
cross-checks it against the frozen counts, applies the frozen 75 percent rule, and writes
results/analysis_amendment_a1.json beside the original (which is left untouched).
Operation OPTION-B-FINISH-20261010."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RUN = PROJECT / "studies/2026-10-10_local_option_b3_ordered_expansion"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    a = json.loads((RUN / "results/analysis.json").read_text(encoding="utf-8"))
    pr = pd.read_csv(RUN / "results/paired_common_valid.csv")
    sub = pr[(pr.reference == "fad100") & (pr.candidate == "adwin0.002") & pr.eligible_pair]
    fad_better = int((sub.direction == "reference_better").sum())
    adwin_better = int((sub.direction == "candidate_better").sum())
    n = int(len(sub))
    frozen = a["new_vs_fixed_counts"]["adwin0.002"]["fad100"]
    assert (frozen["n"], frozen["reference_better"], frozen["candidate_better"]) == (n, fad_better, adwin_better), (frozen, n, fad_better, adwin_better)
    agree = max(fad_better, adwin_better) / n if n else 0.0
    label = ("consistent_" + ("candidate" if fad_better >= adwin_better else "reference")) if n and agree >= 0.75 else "heterogeneous"
    by_learner = {l: {"fading_better": int((sub[sub.learner == l].direction == "reference_better").sum()), "n": int((sub.learner == l).sum())} for l in sorted(sub.learner.unique())}
    by_dataset = {d: {"fading_better": int((sub[sub.dataset == d].direction == "reference_better").sum()), "n": int((sub.dataset == d).sum())} for d in sorted(sub.dataset.unique())}
    out = {
        "amendment": "A1",
        "operation_id": "OPTION-B-FINISH-20261010",
        "written_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "defect": "primary_adaptive_question in analysis.json queried the pair orientation (adwin0.002, fad100), which the pairing loop never stores; it reported 0 eligible strata.",
        "resolution": "the pre-declared quantity is the stored (fad100, adwin0.002) pair; reference_better = fading better; recomputed from paired_common_valid.csv and cross-checked against new_vs_fixed_counts of the frozen analysis; the 75 percent rule is unchanged.",
        "source_sha256": {"analysis.json": sha(RUN / "results/analysis.json"), "paired_common_valid.csv": sha(RUN / "results/paired_common_valid.csv")},
        "primary_adaptive_question": {"candidate": "fad100", "reference": "adwin0.002", "eligible_strata": n, "fading_better": fad_better, "adwin_better": adwin_better,
                                      "agreement_fraction": agree, "label": label, "by_learner": by_learner, "by_dataset": by_dataset},
        "adaptive_label": label,
    }
    (RUN / "results/analysis_amendment_a1.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("adaptive_label",)} | {"eligible": n, "fading_better": fad_better, "adwin_better": adwin_better, "agreement": round(agree, 4)}))


if __name__ == "__main__":
    main()
