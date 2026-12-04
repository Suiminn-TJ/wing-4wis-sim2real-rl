"""Measure complete archived MuJoCo PPO waves without touching archived results."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"


def benchmark(out, source, workers):
    from wing_mj.protocol import ROOT, OUT, seed_for
    from wing_mj.collect import write_json
    from wing_mj.fast_train import physical_rows
    from wing_mj.train import held_gate, load_checkpoint, tasks
    from gate_b.learning.training_job import ppo_fit, publish
    import torch

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if revision != "2909484220a583eaacd1f59dcf8429ec097eaf23":
        raise ValueError("run this measurement from a detached 2909484 worktree")
    held_gate()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    full = json.loads((OUT/"fast-protocol.json").read_bytes())
    fit = full["fits"][0]
    wave = full["ppo_wave_episodes"]
    budget = full["training"][str(fit)]["M2"]
    begin = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for first in (0, 40, 100, 160, 220, 280):
            start = time.perf_counter()
            dest = out/f"wave-{first+wave:03d}"
            name = f"fast-fit-{first}.json" if first else "fast-start.json"
            artifact = json.loads((source/name).read_bytes())["artifacts"]
            progress = 1. - first/(budget-wave)
            specs = tasks(dest,fit,"M2","ppo",range(first,first+wave),source/artifact["onnx"],
                          prefix=round(6*progress))
            rollouts = time.perf_counter()
            rows = physical_rows(pool, specs)
            collecting_s = time.perf_counter()-rollouts
            model = load_checkpoint(source/artifact["zip"], artifact)
            training = time.perf_counter()
            stats = ppo_fit(model,dest,rows,first+wave,budget,seed_for("ppo",fit,first+wave),progress=progress)
            publish(model,dest,"measured",fit+first+wave)
            result = dict(start_index=first, episodes=len(rows), macro_steps=sum(r["steps"] for r in rows),
                          simulated_s=sum(r["elapsed_s"] for r in rows),
                          worker_s=sum(r["wall_s"] for r in rows), collection_s=collecting_s,
                          optimize_publish_s=time.perf_counter()-training, wall_s=time.perf_counter()-start,
                          successes=sum(r["success"] for r in rows), optimizer=stats)
            if stats["terminal_zero_bootstraps"] != wave or stats["decisions"] != result["macro_steps"]:
                raise RuntimeError("incomplete archived PPO wave")
            write_json(dest/"benchmark.json",result)
            print(json.dumps(result),flush=True)
            results.append(result)
    wall = time.perf_counter()-begin
    count = sum(row["episodes"] for row in results)
    steps = sum(row["macro_steps"] for row in results)
    write_json(out/"baseline.json",dict(commit=revision, workers=workers, affinity=sorted(os.sched_getaffinity(0)),
               episodes=count, macro_steps=steps, wall_s=wall, macro_steps_per_s=steps/wall,
               extrapolated_2850_wall_s=2850*wall/count, waves=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--checkpoint-source", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=10, choices=(8, 10, 12))
    args = cli.parse_args()
    benchmark(args.output.resolve(), args.checkpoint_source.resolve(), args.workers)
