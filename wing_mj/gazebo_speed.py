"""Identical six 12 s public Mode 5 source-development cases at one or three workers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import threading
import time

from .protocol import OUT

SCENARIOS = tuple((4833110+i,"diagonal" if i % 2 else "parallel") for i in range(6))


def resource_sample(parent):
    tree = {}
    for f in Path("/proc").glob("[0-9]*/stat"):
        try:
            before, tail = f.read_text().rsplit(")",1)
            bits = tail.split()
            tree[int(f.parent.name)] = (int(bits[1]), int(bits[21])*os.sysconf("SC_PAGE_SIZE")//1024,
                                         (int(bits[11])+int(bits[12]))/os.sysconf("SC_CLK_TCK"))
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
    members = {parent}
    while True:
        new = {p for p,(pp,_,_) in tree.items() if pp in members} - members
        if not new:
            break
        members.update(new)
    available = next(int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))
    return available, sum(tree[p][1] for p in members if p in tree),{p:tree[p][2] for p in members if p in tree}


def run_slot(args):
    slot, subset, area = args
    from gate_b.worker import make_env
    rows = []
    started = time.monotonic()
    with make_env(slot,-30,training=False,run_root=area/str(slot),fixed_action=5,limit_s=12.) as env:
        for seed, layout in subset:
            begin = time.monotonic()
            obs,_ = env.reset(seed=seed,options={"layout":layout})
            actions, elapsed = [], []
            while True:
                obs,_,done,trunc,info = env.step(5)
                actions.append(5)
                elapsed.append(round(info["elapsed_s"],8))
                if done or trunc:
                    if info["reason"] != "timeout" or trunc or abs(info["elapsed_s"]-12)>1e-7:
                        raise RuntimeError(f"unexpected benchmark terminal {info}")
                    break
            rows.append(dict(slot=slot,seed=seed,layout=layout,actions=actions,action_end_s=elapsed,
                             simulated_s=info["elapsed_s"], reset_through_step_wall_s=time.monotonic()-begin,
                             physics_steps=info["physics"]["physics_steps"],finite_xyz=info["physics"]["finite_xyz"]))
    return dict(slot=slot,wall_s=time.monotonic()-started,episodes=rows)


def measure(slots, area):
    area.mkdir(parents=True,exist_ok=False)
    jobs = [(s,SCENARIOS[s::slots],area) for s in range(slots)]
    samples = []
    stopped = threading.Event()
    def monitor():
        while not stopped.is_set():
            samples.append(resource_sample(os.getpid()))
            stopped.wait(.25)
    meter = threading.Thread(target=monitor)
    wall = time.monotonic()
    meter.start()
    try:
        with ProcessPoolExecutor(slots,mp_context=multiprocessing.get_context("spawn")) as pool:
            data = list(pool.map(run_slot,jobs))
        duration = time.monotonic()-wall
    finally:
        stopped.set()
        meter.join()
    cpu = {}
    for _,_,reading in samples:
        for pid,value in reading.items():
            cpu[pid] = max(value,cpu.get(pid,0.))
    sim = sum(e["simulated_s"] for d in data for e in d["episodes"])
    result = dict(workers=slots,wall_s=duration,simulated_s=sim,total_rtf=sim/duration,
                  min_available_kib=min(s[0] for s in samples),peak_tree_rss_kib=max(s[1] for s in samples),
                  monitored_cpu_core_equiv=sum(max(0.,v-samples[0][2].get(p,0.)) for p,v in cpu.items())/duration,
                  data=data)
    (area/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    if result["min_available_kib"] < 2*1024**2:
        raise RuntimeError("available physical memory fell below reserve")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("workers",type=int,choices=(1,3))
    a = p.parse_args()
    os.environ.update(WING_M3_MU="1",WING_M3_STEER_RPM="50",WING_GATE_DELAY_MS="0",WING_SIM2SIM_TRACE="0",
                      OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    data = measure(a.workers,a.base/str(a.workers))
    print(json.dumps({k:v for k,v in data.items() if k!="data"}))
