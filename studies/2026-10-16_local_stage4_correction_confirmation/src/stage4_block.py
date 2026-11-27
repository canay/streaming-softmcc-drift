"""Block unit of the Stage 4 confirmation (change MCC-DRIFT-20261016-STAGE4-CONFIRMATION,
operation SOFTMCC-ROUND-B-STAGE4-CONFIRMATION-20261016).

One atomic work unit is a block of consecutive seeds. Each seed is computed by
`stage4_unit` of the byte-identical copy of the 2026-08-27 run_stages_45.py in this
folder; nothing in the unit computation is changed. The block rows are written
atomically to raw/blocks/<block>.json and returned with their SHA-256 so that the
checkpointed runner can bind them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

EXPECTED_WINDOWS = ["20", "40", "100", "200", "500"]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_unit_module(src_dir: Path):
    name = "run_stages_45"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, src_dir / "run_stages_45.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def compute_block(run, job):
    run = Path(run)
    src = run / "src"
    s45 = _load_unit_module(src)
    lo, hi = int(job["seed_lo"]), int(job["seed_hi"])
    seeds = list(range(lo, hi + 1))
    assert len(seeds) == int(job["n_seeds"]), "block size mismatch"
    t0 = time.perf_counter()
    rows = []
    for seed in seeds:
        row = s45.stage4_unit(seed)
        assert row["seed"] == seed, "seed mismatch"
        rows.append(row)
    elapsed = time.perf_counter() - t0
    window_counts = {w: sum(1 for r in rows if w in r["w"]) for w in EXPECTED_WINDOWS}
    payload = {
        "block": job["id"], "seeds": [lo, hi], "n_units": len(rows),
        "unit_code_sha256": _sha(src / "run_stages_45.py"),
        "generator_sha256": _sha(Path(s45.FROZEN) / "src" / "memsoftmcc_matched.py"),
        "windows": [int(w) for w in EXPECTED_WINDOWS], "eval_points": s45.N_EVAL_POINTS,
        "window_counts": window_counts, "elapsed_seconds": elapsed, "rows": rows,
    }
    rel = Path("raw") / "blocks" / f"{job['id']}.json"
    dest = run / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, dest)
    digest = _sha(dest)
    check = json.loads(dest.read_text(encoding="utf-8"))
    assert check["n_units"] == len(seeds) and [r["seed"] for r in check["rows"]] == seeds, "readback mismatch"
    return {"block": job["id"], "seeds": [lo, hi], "n_units": len(rows), "window_counts": window_counts,
            "elapsed_seconds": elapsed, "output": rel.as_posix(), "sha256": digest}
