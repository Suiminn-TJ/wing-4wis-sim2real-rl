"""Run fixed-seed wing rollouts at one concurrency level and measure wall-clock makespan."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from cohort_sync import publish
from cohort_resources import ProcessSampler, summarize as summarize_processes
from summarize_benchmark import quantile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "evidence/gate-a/throughput"


def host_state():
    mem = {line.split()[0].rstrip(":"): int(line.split()[1])
           for line in Path("/proc/meminfo").read_text().splitlines()}
    vm = dict(line.split() for line in Path("/proc/vmstat").read_text().splitlines())
    cpu = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    return {"t": time.monotonic(), "available_kib": mem["MemAvailable"],
            "swap_kib": mem["SwapTotal"] - mem["SwapFree"], "swapout_pages": int(vm["pswpout"]),
            "oom_kills": int(vm["oom_kill"]), "cpu_total": sum(cpu), "cpu_idle": cpu[3] + cpu[4]}


def halt_worker(proc, directory):
    # The ROS launcher has its own process group. Only signal groups belonging to this worker.
    server_file = directory / "server.json"
    groups = [proc.pid]
    if server_file.is_file():
        pid = json.loads(server_file.read_text())["launch_pid"]
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes()
            if b"ROS_LOG_DIR=" + os.fsencode(directory / "roslog") + b"\0" in env and os.getpgid(pid) == pid:
                groups.insert(0, pid)
        except (FileNotFoundError, ProcessLookupError):
            pass
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        for pgid in groups:
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                pass
        try:
            proc.wait(timeout=8 if sig == signal.SIGINT else 2)
            return
        except subprocess.TimeoutExpired:
            continue


def run(instances, stage, label):
    group = DEST / label
    group.mkdir(parents=True, exist_ok=False)
    episodes = 6 if stage == "quick" else 50
    warmup = 1 if stage == "quick" else 3
    base = 20261127
    sizes = [episodes // instances + int(i < episodes % instances) for i in range(instances)]
    params = dict(instances=instances, stage=stage, episodes=episodes, warmup_per_worker=warmup,
                  seed=base, sizes=sizes, duration=30., min_available_kib=2*1024*1024)
    publish(group / "settings.json", params)
    procs, logs, samples = [], [], []
    released = None
    reason = ""
    try:
        for i, count in enumerate(sizes):
            fp = (group / f"worker-{i}.log").open("w")
            logs.append(fp)
            env = dict(os.environ, WING_X_DISPLAY=str(160+i))
            cmd = ["bash", "bench/headless.sh", "wing-original", label, "--cohort", str(group),
                   "--worker", str(i), "--episodes", str(count), "--warmup", str(warmup),
                   "--duration", "30", "--seed", str(base+sum(sizes[:i])),
                   "--pose", "-42.49", "-94.54", "4.255", "0.4"]
            procs.append(subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=fp, stderr=subprocess.STDOUT,
                                          start_new_session=True))
        start = time.monotonic()
        baseline = host_state()
        process_sampler = ProcessSampler([p.pid for p in procs])
        while any(proc.poll() is None for proc in procs):
            stat = host_state()
            stat["processes"] = process_sampler.sample()
            samples.append(stat)
            if stat["available_kib"] < params["min_available_kib"] or stat["oom_kills"] > baseline["oom_kills"]:
                raise RuntimeError("memory headroom below 2 GiB or a new OOM kill")
            if stat["swapout_pages"] > baseline["swapout_pages"]:
                raise RuntimeError("new swap-out during benchmark")
            if any(p.poll() not in (None, 0) for p in procs):
                raise RuntimeError("one or more worker processes failed")
            if released is None:
                if all((group / f"ready-{i}.json").exists() for i in range(instances)):
                    released = time.monotonic() + .3
                    publish(group / "release.json", {"monotonic": released})
                elif stat["t"] - start > 420:
                    raise RuntimeError("timed out during launch/probes/warmup")
            time.sleep(.25)
        if any(p.returncode != 0 for p in procs):
            raise RuntimeError("one or more worker processes failed")
    except (RuntimeError, KeyboardInterrupt) as exc:
        reason = str(exc) or "interrupted"
    finally:
        for i, proc in enumerate(procs):
            if proc.poll() is None: halt_worker(proc, group / f"worker-{i}")
        for fp in logs: fp.close()
        with (group / "host.jsonl").open("w") as fp:
            for sample in samples: fp.write(json.dumps(sample) + "\n")
    rows, per_worker = [], []
    for i in range(instances):
        file = group / f"worker-{i}" / "episodes.jsonl"
        if not file.exists(): continue
        records = [json.loads(line) for line in file.read_text().splitlines() if line.endswith("}")]
        formal = [r for r in records if r["kind"] == "episode" and not r["warmup"]]
        warm = [r for r in records if r["kind"] == "episode" and r["warmup"]]
        good = [r for r in formal if r["ok"]]
        sim = sum(r["sim_s"] for r in good)
        total = sum(r["total_wall_s"] for r in formal)
        rates = [r["sim_s"] / r["total_wall_s"] for r in good]
        per_worker.append({"worker": i, "episodes": len(formal), "passed": len(good),
                           "warmup_passed": sum(r["ok"] for r in warm),
                           "end_to_end_rtf": sim/total if total else None, "episode_p10": quantile(rates, .1),
                           "peak_gzserver_rss_kib": max((r["gzserver_rss_kib"] for r in formal), default=0),
                           "cpu_s": sum(r.get("gzserver_active_cpu_s", 0) for r in formal),
                           "errors": [r.get("error") for r in records if r.get("ok") is False]})
        rows.extend(formal)
    valid = [r for r in rows if r["ok"]]
    sim = sum(r["sim_s"] for r in valid)
    last = max((r["wall_end_monotonic"] for r in rows), default=None)
    makespan = last-released if last and released else None
    timed = [s for s in samples if released and last and released <= s["t"] <= last]
    cpu = None
    if len(timed) > 1:
        delta = timed[-1]["cpu_total"]-timed[0]["cpu_total"]
        cpu = 1-(timed[-1]["cpu_idle"]-timed[0]["cpu_idle"])/delta if delta else None
    seeded = sorted(r["seed"] for r in rows) == list(range(base, base + episodes))
    healthy = (not reason and seeded and len(valid)==episodes and all(w["warmup_passed"]==warmup for w in per_worker))
    result = {**params, "healthy":healthy, "stop_reason":reason, "passed":len(valid), "attempted":len(rows),
              "seed_set_complete":seeded, "valid_sim_s":sim, "formal_makespan_s":makespan,
              "aggregate_rtf":sim/makespan if makespan else None, "workers":per_worker,
              "min_available_kib":min((r["available_kib"] for r in samples),default=None),
              "peak_swap_used_kib":max((r["swap_kib"] for r in samples),default=None),
              "swapout_page_delta":samples[-1]["swapout_pages"]-samples[0]["swapout_pages"] if samples else None,
              "mean_cpu_busy_fraction":cpu, "required_available_kib":params["min_available_kib"],
              "process_resources":summarize_processes(samples,released,last)}
    publish(group / "summary.json", result)
    print(json.dumps(result),flush=True)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("quick","formal"))
    p.add_argument("instances",type=int,choices=(1,2,3))
    p.add_argument("label")
    a=p.parse_args()
    if Path(a.label).name!=a.label or a.label in (".",".."): p.error("label must be a directory name")
    raise SystemExit(0 if run(a.instances,a.stage,a.label)["healthy"] else 2)
