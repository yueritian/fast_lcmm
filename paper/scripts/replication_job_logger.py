"""Run one paper-validation task with durable logs and isolated state.

No R command is allowed unless --allow-r is explicitly supplied.
The child's exit code is separate from statistical convergence.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]

def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")

def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    # Windows readers/antivirus can briefly hold the destination open. Keep
    # the flushed temporary file and retry; never remove the prior status.
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(0.02 * 2**attempt, 0.2))

def stop_tree(child):
    import psutil
    processes = []
    try:
        parent = psutil.Process(child.pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        pass
    for process in reversed(processes):
        try:
            process.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    _, alive = psutil.wait_procs(processes, timeout=3)
    for process in alive:
        try:
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    try:
        child.wait(timeout=3)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=3)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--max-rss-gib", type=float, default=12)
    parser.add_argument("--sample-seconds", type=float, default=2)
    parser.add_argument("--allow-r", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.sample_seconds <= 0:
        raise ValueError("Resource sample interval must be positive")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("No child command")
    if not args.allow_r and any(Path(token).name.lower() in
            {"rscript", "rscript.exe", "r", "r.exe"} for token in command):
        raise ValueError("R is disabled for this validation task")
    if args.timeout <= 0 or args.max_rss_gib <= 0:
        raise ValueError("Resource/time limits must be positive")
    if Path(args.job).name != args.job or args.job in {".", ".."}:
        raise ValueError("Job must be a simple name")
    root = Path(args.out).resolve()
    case = root / "jobs" / args.job
    case.mkdir(parents=True, exist_ok=False)
    state = {"job": args.job, "command": command, "cwd": str(PROJECT),
             "started": now(), "state": "starting", "r_enabled": args.allow_r,
             "timeout_sec": args.timeout, "max_rss_gib": args.max_rss_gib,
             "resource_sample_seconds": args.sample_seconds,
             "stdout": str(case / "stdout.log"), "stderr": str(case / "stderr.log")}
    atomic_json(case / "status.json", state)
    try:
        import psutil  # Resource limits must never silently disappear.
    except ImportError:
        state.update(state="failed", stop_reason="missing_psutil", exit_code=-1, finished=now())
        atomic_json(case / "status.json", state)
        (case / "stderr.log").write_text("Install psutil before executing a bounded task. No child was launched.\n", encoding="utf-8")
        return 1
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(PROJECT / "src") + os.pathsep + str(PROJECT / "validation")
    started = time.perf_counter()
    peak_rss = 0
    samples = 0
    reason = None
    child = None
    with (case / "stdout.log").open("ab", buffering=0) as stdout, \
         (case / "stderr.log").open("ab", buffering=0) as stderr, \
         (case / "resources.jsonl").open("a", encoding="utf-8", buffering=1) as telemetry:
        try:
            child = subprocess.Popen(command, cwd=PROJECT, env=env,
                stdout=stdout, stderr=stderr,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            state.update(state="running", pid=child.pid, monitoring=psutil is not None)
            atomic_json(case / "status.json", state)
            print(json.dumps({"job": args.job, "pid": child.pid, "state": "running"}), flush=True)
            while child.poll() is None:
                elapsed = time.perf_counter() - started
                rss = None
                available = None
                if psutil:
                    try:
                        proc = psutil.Process(child.pid)
                        rss = proc.memory_info().rss
                        rss += sum(p.memory_info().rss for p in proc.children(recursive=True) if p.is_running())
                        available = psutil.virtual_memory().available
                        peak_rss = max(peak_rss, rss)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                row = {"timestamp": now(), "elapsed_sec": round(elapsed, 3),
                       "rss_bytes": rss, "available_ram_bytes": available}
                telemetry.write(json.dumps(row) + "\n")
                telemetry.flush()
                os.fsync(telemetry.fileno())
                samples += 1
                state.update(elapsed_sec=round(elapsed, 3), peak_rss_bytes=peak_rss)
                atomic_json(case / "status.json", state)
                if elapsed > args.timeout:
                    reason = "timeout"
                elif rss is not None and rss > args.max_rss_gib * 1024**3:
                    reason = "ram_budget"
                elif available is not None and available < 1 * 1024**3:
                    reason = "low_available_ram"
                if reason:
                    stop_tree(child)
                    break
                time.sleep(args.sample_seconds)
            return_code = child.wait()
            state.update(state="completed" if return_code == 0 and reason is None else "failed",
                         exit_code=return_code, stop_reason=reason)
        except BaseException:
            stderr.write(traceback.format_exc().encode("utf-8"))
            if child is not None and child.poll() is None:
                stop_tree(child)
            state.update(state="failed", exit_code=-1, stop_reason="supervisor_exception")
        finally:
            state.update(finished=now(), elapsed_sec=round(time.perf_counter()-started, 3),
                         peak_rss_bytes=peak_rss, resource_samples=samples)
            atomic_json(case / "status.json", state)
            os.fsync(stdout.fileno())
            os.fsync(stderr.fileno())
    print(json.dumps(state, ensure_ascii=False), flush=True)
    return 0 if state["state"] == "completed" else 1

if __name__ == "__main__":
    raise SystemExit(main())

