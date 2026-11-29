"""Schedule the frozen, resumable target experiment in at most three isolated Gazebo slots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
from pathlib import Path
import shutil
import time

from .gazebo_eval import registered_case, PROTOCOL, STATIC
from .gazebo_release import BUNDLES, RELEASE
from .protocol import RUN, memory_kib
from gate_b.tournament_eval.bundle import sha


def cases(protocol):
    for scene in protocol["scenarios"]:
        for condition in scene["fields"]:
            for method in protocol["methods"]:
                fits = [None] if method in STATIC or method == "B5-archived" else protocol["fits"]
                for fit in fits:
                    yield (method, fit, scene["seed"], condition)


def slot_batch(args):
    slot, assigned, root, bundles = args
    for method, fit, seed, field in assigned:
        # Concurrent scorers can temporarily allocate memory to compress native traces.
        while memory_kib() < 2.5 * 1024**2:
            time.sleep(5.)
        if shutil.disk_usage(root).free < 3 * 1024**3:
            raise OSError("less than 3 GiB left for native traces")
        for attempt in range(3):
            try:
                row = registered_case(root, bundles, method, fit, seed, field, slot)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(3.)
        print(f"slot {slot} {field} {seed} {method}/{fit} {row['reason']} {row['elapsed_s']:.2f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", default=RUN/"gazebo-target", type=Path)
    p.add_argument("--workers", default=3, type=int, choices=(1,2,3))
    args = p.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)
    with (args.run_root/"scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        release = json.loads(RELEASE.read_bytes())
        if release["target_protocol_sha256"] != sha(PROTOCOL):
            raise ValueError("sealed and current target registrations differ")
        assignments = list(cases(json.loads(PROTOCOL.read_bytes())))
        jobs = [(s, assignments[s::args.workers], args.run_root, BUNDLES) for s in range(args.workers)]
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(slot_batch, jobs))


if __name__ == "__main__":
    main()
