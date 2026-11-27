"""Run the six preregistered Gate A patch tracks on an independently frozen physics profile."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/"evidence/gate-b/patch"
MAMBA=Path.home()/".local/bin/micromamba"
PREFIX=Path.home()/".local/wing-sim"
CASES=[("route101","route",0,1),("route102","route",1,1),("p4_202","pairs",12,4)]


def run(out,item,slot):
    name,task,start,count=item
    for attempt in (1,2):
        label=f"{name}-{attempt}"
        cmd=[str(MAMBA),"run","-p",str(PREFIX),"bash","gate_a/run.sh",task,"--label",label,
             "--start",str(start),"--count",str(count),"--domain",str(91+slot),"--angle","-30",
             "--evidence-root",str(out)]
        start_at=time.monotonic()
        log=out/(label+".log")
        with log.open("x") as stream:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while proc.poll() is None:
                    mem=next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:"))
                    if int(mem.split()[1])<2*1024**2:
                        raise RuntimeError("MemAvailable below 2 GiB")
                    time.sleep(.5)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGINT)
                    proc.wait(timeout=20)
        if proc.returncode==0:
            return dict(label=label,exit=0,wall_s=time.monotonic()-start_at)
        if attempt==2 or "TimeoutError" not in log.read_text():break
    return dict(label=label,exit=proc.returncode,wall_s=time.monotonic()-start_at)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=("tire","suspension"))
    parser.add_argument("--label",required=True)
    args=parser.parse_args()
    if Path(args.label).name!=args.label:parser.error("invalid run label")
    out=DEST/args.label
    out.mkdir(parents=True,exist_ok=False)
    params={k:v for k,v in os.environ.items() if k.startswith("WING_TIRE") or k.startswith("WING_SUSP")}
    (out/"frozen.json").write_text(json.dumps(dict(model=args.model,parameters=params,cases=CASES),indent=2)+"\n")
    begin=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        jobs=[pool.submit(run,out,item,i) for i,item in enumerate(CASES)]
        done=[job.result() for job in jobs]
    (out/"jobs.json").write_text(json.dumps(dict(wall_s=time.monotonic()-begin,runs=done),indent=2)+"\n")
    print(done)
    raise SystemExit(int(any(row["exit"] for row in done)))
