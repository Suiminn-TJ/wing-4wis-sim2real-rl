"""Schedule formal mission loads only on an accepted WSL concurrency setting."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/"evidence/gate-a"
MAMBA=Path.home()/".local/bin/micromamba"
PREFIX=Path.home()/".local/wing-sim"


def available():
    row=next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
    return int(row.split()[1])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--label",default="formal")
    parser.add_argument("--workers",type=int,choices=(1,2,3))
    parser.add_argument("--decision",type=Path,default=EVIDENCE/"throughput/decision.json",
                        help="measured throughput decision that sets the maximum Gazebo concurrency")
    args=parser.parse_args()
    decision=json.loads(args.decision.read_text())
    if not decision["outcome"].startswith("continue"):
        raise RuntimeError("Throughput has not passed its continuation condition")
    workers=decision["selected"]
    if args.workers: workers=min(workers,args.workers)
    jobs=deque([("boundary",["boundary"]),("route30",["route","--angle","-30"]),("route40",["route","--angle","-40"]),
                ("pairs0",["pairs","--start","0","--count","24"]),("pairs1",["pairs","--start","24","--count","24"]),
                ("pairs2",["pairs","--start","48","--count","32"]),("rolling",["rolling"])])
    dest=EVIDENCE/"mission"/"batches"/args.label
    dest.mkdir(parents=True,exist_ok=False)
    active={}
    completed=[]
    try:
        while jobs or active:
            for slot in list(active):
                proc,label,stream=active[slot]
                if proc.poll() is None: continue
                stream.close()
                completed.append(dict(label=label,exit=proc.returncode))
                del active[slot]
                print(label,proc.returncode,flush=True)
            if active and available()<2*1024**2:
                raise RuntimeError("mission instances consumed memory headroom; retry at a lower concurrency")
            for slot in range(workers):
                if slot in active or not jobs: continue
                short,options=jobs.popleft()
                label=f"{args.label}-{short}"
                log=(dest/f"{short}.log").open("x")
                cmd=[str(MAMBA),"run","-p",str(PREFIX),"bash","gate_a/run.sh",*options,
                     "--label",label,"--domain",str(91+slot)]
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
                active[slot]=(proc,label,log)
                print("start",label,"domain",91+slot,flush=True)
                time.sleep(1)
            time.sleep(1)
    finally:
        for proc,label,stream in active.values():
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
            stream.close()
        (dest/"runs.json").write_text(json.dumps(completed,indent=2)+"\n")
    return int(any(c["exit"] for c in completed))


if __name__=="__main__":
    raise SystemExit(main())
