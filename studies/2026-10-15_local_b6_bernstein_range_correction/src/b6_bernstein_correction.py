"""Post-result recomputation of the empirical Bernstein comparison of B6 (MCC-DRIFT-20261015-B6-BERNSTEIN-RANGE).

Operation SOFTMCC-ROUND-B-APPLY-A-20261015. Declared as a
retrospective recompute (experiments/EXPERIMENT_RETROSPECTIVE_RECOMPUTE.json, ADVISORY); it is not a
prospective test and changes no reported bound, coverage or placement decision.

The frozen B6 v3 simulation compared, for the window kernel, the Hoeffding linear term R_g * eps with
    eb_old = sqrt(2 V log(8/a) / w) + 7 log(8/a) / (3 (w - 1)),
the [0,1] form of the empirical Bernstein inequality of Maurer and Pontil (2009), maximised over 400
replicates. The scalars u_s = g^T z_s range over R_g, and the inequality is one-sided while the linear
term needs both tails at total probability a/4 (the Hoeffding event it replaces). The corrected form,
both tails of (u_s - min S)/R_g at a/8 each, is
    eb_corr = sqrt(2 V log(16/a) / w) + 7 R_g log(16/a) / (3 (w - 1)).

In this design every old-regime pair gives u = g . (h, y, h y) with p = h for y = 1 and p = low for
y = 0, so u is one constant before the change and another after it; the window sample variance is then
the deterministic V = (u_pre - u_post)^2 m (w - m) / (w (w - 1)) for m post-change pairs in the window.
Two independent sources are required to agree before anything is reported:
  (1) this closed form reproduces the stored simulated maximum eb_old of every window cell to 1e-12;
  (2) the closed form is evaluated from the design constants and the stored gradient, not from (1).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
PROJECT = RUN.parents[1]
B6 = PROJECT / "experiments" / "2026-10-10_local_option_b6_refined_bound_v3"
ALPHA = 0.05
TOL = 1e-12


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_sums() -> dict[str, str]:
    out = {}
    for line in (B6 / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.partition("  ")
        out[rel.strip()] = digest.strip().lower()
    return out


def main() -> int:
    sums = frozen_sums()
    for rel in ("results/bound_table.csv", "results/hessian_bounds.json", "results/analysis.json", "PROTOCOL_FROZEN.md", "src/b6_simulate.py"):
        assert sha(B6 / rel) == sums[rel], rel
    hb = json.loads((B6 / "results" / "hessian_bounds.json").read_text(encoding="utf-8"))
    g = hb["gradient_at_theta1"]
    r_g = float(hb["R_g"])
    support = [0.0, g[0], g[1], g[0] + g[1] + g[2]]
    assert abs((max(support) - min(support)) - r_g) < 1e-12
    assert abs(hb["alpha"] - ALPHA) < 1e-15

    def u(p: float, y: int) -> float:
        return g[0] * p + g[1] * y + g[2] * p * y

    u_pre = {u(0.75, 1), u(0.25, 0)}
    u_post = {u(0.55, 1), u(0.45, 0)}
    assert max(u_pre) - min(u_pre) < 1e-12 and max(u_post) - min(u_post) < 1e-12, (u_pre, u_post)
    delta_u = abs(min(u_pre) - min(u_post))

    l8, l16 = math.log(8.0 / ALPHA), math.log(16.0 / ALPHA)
    rows = list(csv.DictReader((B6 / "results" / "bound_table.csv").open(encoding="utf-8")))
    window = [r for r in rows if r["kernel"] == "window"]
    assert len(window) == 15, len(window)
    out_rows = []
    for r in window:
        w, k = int(r["w"]), int(r["k"])
        m = min(k, w)
        var = delta_u ** 2 * m * (w - m) / (w * (w - 1))
        eb_old = math.sqrt(2.0 * var * l8 / w) + 7.0 * l8 / (3.0 * (w - 1))
        stored = float(r["eb_linear_term_window_max"])
        assert abs(eb_old - stored) <= TOL, (w, k, eb_old, stored)
        eb_corr = math.sqrt(2.0 * var * l16 / w) + 7.0 * r_g * l16 / (3.0 * (w - 1))
        eb_range_only = math.sqrt(2.0 * var * l8 / w) + 7.0 * r_g * l8 / (3.0 * (w - 1))
        hoeff = float(r["linear_term"])
        eps = float(r["eps"])
        assert abs(hoeff - r_g * eps) < 1e-12
        refined = float(r["bound_refined"])
        refined_min = refined - hoeff + min(hoeff, eb_corr)
        out_rows.append({"w": w, "k": k, "m_post_change_in_window": m, "window_sample_variance": var,
                         "hoeffding_linear_term": hoeff, "eb_old_printed_form": eb_old, "eb_old_stored_max": stored,
                         "eb_corrected": eb_corr, "eb_range_scaled_one_sided_log8": eb_range_only,
                         "eb_corrected_smaller": eb_corr < hoeff, "eb_old_smaller_stored": r["eb_beats_hoeffding"] == "True",
                         "bound_refined_reported": refined, "bound_refined_with_smaller_linear_term": refined_min,
                         "below_one_reported": refined < 1.0, "below_one_with_smaller_linear_term": refined_min < 1.0})
    smaller = [(r["w"], r["k"]) for r in out_rows if r["eb_corrected_smaller"]]
    larger = [(r["w"], r["k"]) for r in out_rows if not r["eb_corrected_smaller"]]
    old_smaller = [(r["w"], r["k"]) for r in out_rows if r["eb_old_smaller_stored"]]
    threshold_change = [(r["w"], r["k"]) for r in out_rows if r["below_one_reported"] != r["below_one_with_smaller_linear_term"]]
    example = next(r for r in out_rows if r["w"] == 500 and r["k"] == 500)
    results = RUN / "results"
    results.mkdir(exist_ok=True)
    fields = list(out_rows[0])
    with (results / "eb_correction.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
    analysis = {
        "operation_id": "SOFTMCC-ROUND-B-APPLY-A-20261015", "change_id": "MCC-DRIFT-20261015-B6-BERNSTEIN-RANGE",
        "evidence_kind": "retrospective-recompute", "written_at": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": {rel: sums[rel] for rel in ("results/bound_table.csv", "results/hessian_bounds.json", "results/analysis.json", "PROTOCOL_FROZEN.md", "src/b6_simulate.py")},
        "alpha": ALPHA, "R_g": r_g, "u_pre": min(u_pre), "u_post": min(u_post), "log_8_over_alpha": l8, "log_16_over_alpha": l16,
        "corrected_form": "sqrt(2 V log(16/alpha)/w) + 7 R_g log(16/alpha)/(3(w-1)), both tails of (u_s - min S)/R_g at alpha/8 each",
        "verification": {"closed_form_reproduces_stored_eb_max_all_15_cells": True, "tolerance": TOL},
        "window_cells": 15,
        "corrected_smaller_than_hoeffding": {"count": len(smaller), "cells": smaller},
        "corrected_not_smaller": {"count": len(larger), "cells": larger},
        "old_stored_smaller_than_hoeffding": {"count": len(old_smaller), "cells": old_smaller},
        "below_one_status_changed_by_substituting_smaller_linear_term": threshold_change,
        "example_w500_k500": {"eb_corrected": example["eb_corrected"], "hoeffding": example["hoeffding_linear_term"], "eb_old": example["eb_old_printed_form"]},
        "range_only_variant_smaller_count": sum(1 for r in out_rows if r["eb_range_scaled_one_sided_log8"] < r["hoeffding_linear_term"]),
        "unchanged": "Reported refined and original bounds, coverage, Hessian constants and the placement decision do not use the Bernstein form and are unchanged.",
        "pass": True,
    }
    (results / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: analysis[k] for k in ("corrected_smaller_than_hoeffding", "corrected_not_smaller", "old_stored_smaller_than_hoeffding",
                                                "below_one_status_changed_by_substituting_smaller_linear_term", "example_w500_k500", "range_only_variant_smaller_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
