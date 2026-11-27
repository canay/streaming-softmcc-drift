"""Checkpointed unit runner for the B2/B1 runs (operation B1B2-PROTOCOL-20261010).

Jobs come from <run>/config.json; each job names a stage (b2, b1_synthetic, b1_ordered).
Every unit writes units/<id>.json and an atomic checkpoints/<id>.json bound to the config
hash and the output hashes; resume skips only hash-verified units. Heartbeats are written
by the worker every two seconds; the supervisor enforces the per-unit timeout.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import platform
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker(run_text, job, attempt):
    run = Path(run_text)
    key = job["id"]
    start = time.perf_counter()
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(run / "src"))
    heartbeat = run / "attempts" / attempt / "heartbeats" / f"{key}.jsonl"
    heartbeat.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def beat():
        while not stop.is_set():
            proc = psutil.Process()
            cpu = proc.cpu_times()
            row = {"timestamp": now(), "run_id": run.name, "unit_id": key, "pid": os.getpid(),
                   "cpu_seconds": cpu.user + cpu.system, "rss_bytes": proc.memory_info().rss,
                   "progress": cpu.user + cpu.system}
            with heartbeat.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            stop.wait(2)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    log = run / "attempts" / attempt / "units" / f"{key}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log.open("w", encoding="utf-8", buffering=1) as handle, contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            print(json.dumps({"started_at": now(), "job": job, "pid": os.getpid()}), flush=True)
            stage = job["stage"]
            if stage == "b2":
                module = load_module("b2_unit", run / "src" / "b2_unit.py")
                data = module.compute_unit(run, job)
            elif stage == "b1_synthetic":
                module = load_module("b1_unit", run / "src" / "b1_unit.py")
                data = module.compute_synthetic(run, job)
            elif stage == "b1_ordered":
                module = load_module("b1_unit", run / "src" / "b1_unit.py")
                data = module.compute_ordered(run, job)
            else:
                raise ValueError(stage)
            dest = run / "units" / f"{key}.json"
            atomic(dest, data)
            status = {"unit_id": key, "job": job, "status": "complete", "output": dest.relative_to(run).as_posix(),
                      "sha256": sha(dest), "npz": data["output"], "npz_sha256": data["sha256"],
                      "elapsed_seconds": time.perf_counter() - start, "completed_at": now(),
                      "attempt": attempt, "config_sha256": sha(run / "config.json")}
            atomic(run / "checkpoints" / f"{key}.json", status)
            print(json.dumps(status), flush=True)
            return status
    finally:
        stop.set()
        thread.join(timeout=3)


def valid(run, job):
    path = run / "checkpoints" / f"{job['id']}.json"
    if not path.exists():
        return False
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if status.get("status") != "complete" or status.get("job") != job:
        return False
    if status.get("config_sha256") != sha(run / "config.json"):
        return False
    output = run / status["output"]
    if not output.is_file() or sha(output) != status["sha256"]:
        return False
    npz = run / status["npz"]
    return npz.is_file() and sha(npz) == status["npz_sha256"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-units", type=int)
    parser.add_argument("--interrupt-after", type=int)
    parser.add_argument("--unit-timeout", type=int, default=900)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert 1 <= args.workers <= 4
    for rel, digest in config["immutable_inputs"].items():
        assert sha(run / rel) == digest, f"frozen input drift: {rel}"
    project = run.parents[1]
    for rel, digest in config.get("historical_inputs", {}).items():
        assert sha(project / rel) == digest, f"historical input drift: {rel}"
    jobs = config["jobs"]
    jobs = jobs[: args.max_units] if args.max_units else jobs
    pending = [job for job in jobs if not valid(run, job)]
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + str(os.getpid())
    attempt_dir = run / "attempts" / attempt
    attempt_dir.mkdir(parents=True)
    atomic(attempt_dir / "invocation.json", {
        "argv": sys.argv, "started_at": now(), "python": sys.version, "host": platform.node(),
        "environment": {k: os.environ.get(k) for k in ["PYTHONHASHSEED", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]},
        "workers": args.workers, "planned": len(jobs), "skipped": len(jobs) - len(pending), "unit_timeout": args.unit_timeout})
    os.environ["PYTHONHASHSEED"] = "0"
    for name in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[name] = "1"
    target = pending[: args.interrupt_after] if args.interrupt_after else pending
    transcript = run / "transcript.log"
    t0 = time.perf_counter()
    done = 0

    def event(obj):
        line = json.dumps({"timestamp": now(), "attempt": attempt, **obj})
        print(line, flush=True)
        with transcript.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    event({"status": "starting", "pending": len(pending), "will_execute": len(target), "total": len(jobs)})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        active = {}
        iterator = iter(target)
        for _ in range(args.workers):
            job = next(iterator, None)
            if job:
                active[pool.submit(worker, str(run), job, attempt)] = (job, time.monotonic())
        last = time.monotonic()
        while active:
            finished, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
            for future in finished:
                job, _started = active.pop(future)
                try:
                    result = future.result()
                except BaseException as exc:  # noqa: BLE001
                    event({"status": "failed", "unit": job["id"], "error": repr(exc)})
                    raise
                done += 1
                event({"status": "unit_complete", "unit": job["id"], "done_this_attempt": done,
                       "elapsed_seconds": result["elapsed_seconds"]})
                job = next(iterator, None)
                if job:
                    active[pool.submit(worker, str(run), job, attempt)] = (job, time.monotonic())
            if time.monotonic() - last >= 20:
                event({"status": "running", "active_units": [x[0]["id"] for x in active.values()],
                       "done_this_attempt": done, "elapsed_seconds": time.perf_counter() - t0})
                last = time.monotonic()
            for future, (job, started) in list(active.items()):
                if time.monotonic() - started > args.unit_timeout:
                    event({"status": "unit_timeout", "unit": job["id"]})
                    import psutil

                    for process in psutil.Process().children(recursive=True):
                        process.kill()
                    raise TimeoutError(job["id"])
    count = sum(valid(run, job) for job in config["jobs"])
    status = {"status": "completed" if count == len(config["jobs"]) else "checkpointed_partial",
              "completed_units": count, "expected_units": len(config["jobs"]), "attempt": attempt,
              "ended_at": now(), "elapsed_seconds_this_attempt": time.perf_counter() - t0}
    atomic(run / "execution_status.json", status)
    event(status)
    if args.interrupt_after and count < len(config["jobs"]):
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
