"""Score completed Gate A mission and qualification runs, with bounded, restartable parallelism."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import tempfile


def active_server(run, pid):
    """A reused PID belongs to the run only if its original environment names this CSV."""
    if not isinstance(pid, int) or pid <= 0:
        return True
    proc = Path("/proc") / str(pid)
    try:
        comm = (proc / "comm").read_text().strip()
        if comm != "gzserver":
            return False
        environ = (proc / "environ").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    paths = (run / "contacts.csv", run / "contact.csv")
    return any(b"GATE_CONTACTS_FILE=" + os.fsencode(p) in environ for p in paths)


def inputs(run):
    windows = run / "windows.json"
    runtime = run / "runtime.json"
    if not (runtime.is_file() and windows.is_file()):
        return None, "waiting for run metadata"
    meta = json.loads(runtime.read_text())
    if active_server(run, meta.get("server_pid")):
        return None, "running"
    if (run / "score" / "contact-windows.json").is_file():
        return None, "scored"
    if (run / "score").exists():
        raise RuntimeError(f"Incomplete previous output requires inspection: {run}/score")
    paths = [run / p for p in ("contacts.csv", "contacts.csv.gz", "contact.csv", "contact.csv.gz")]
    sources = [p for p in paths if p.is_file()]
    if not sources:
        return None, "missing raw contact evidence"
    windows_data = json.loads(windows.read_text())
    if not isinstance(windows_data, list) or not windows_data:
        return None, "no completed trial windows"
    return (sources[0], windows_data), "ready"


def score_run(run):
    from .score import summarize_windows

    fd = os.open(run, os.O_DIRECTORY | os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return str(run), "another scorer is running"
        source, status = inputs(run)
        if source is None:
            return str(run), status
        csv_path, windows = source
        # Leave no partially published score folder after a failure or interruption.
        with tempfile.TemporaryDirectory(dir=run, prefix=".score-tmp-") as temp:
            stage = Path(temp) / "score"
            stats = summarize_windows(csv_path, windows, stage)
            os.rename(stage, run / "score")
        passed = sum(row["coverage_valid"] for row in stats)
        return str(run), f"scored {len(stats)} windows, {passed} with full step coverage"
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("evidence/gate-a"))
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--limit", type=int, help="maximum number of ready runs to score")
    parser.add_argument("--label", action="append", help="select one or more exact run directory names")
    parser.add_argument("--list", action="store_true", help="show per-run readiness only")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    root = args.root.resolve()
    ready = []
    for bucket in ("mission", "qualification"):
        runs = root / bucket / "runs"
        if not runs.is_dir():
            continue
        for run in sorted(runs.iterdir()):
            if not run.is_dir() or (args.label and run.name not in args.label):
                continue
            _, status = inputs(run)
            if args.list:
                print(f"{bucket}/{run.name}: {status}")
            elif status == "ready":
                ready.append(run)
    if args.list:
        return
    ready = ready[:args.limit]
    if args.jobs == 1:
        results = map(score_run, ready)
        for run, state in results:
            print(f"{run}: {state}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for run, state in pool.map(score_run, ready):
                print(f"{run}: {state}", flush=True)


if __name__ == "__main__":
    main()
