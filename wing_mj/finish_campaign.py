"""Follow a live source run through sealed zero-shot evaluation and report generation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .collect import write_json
from .protocol import FIT_SEEDS,OUT,ROOT,RUN

def process_start(pid):
    path=Path(f"/proc/{pid}/stat")
    try:
        state=path.read_text().rsplit(")",1)[1].split()
        return None if state[0]=="Z" else int(state[19])
    except FileNotFoundError:
        return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--source-pid",type=int)
    a=ap.parse_args()
    with (RUN/"completion.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.source_pid:
            ident=process_start(a.source_pid)
            while ident is not None and process_start(a.source_pid)==ident:
                time.sleep(30.)
        # If the previous process failed, let the source entry point resume only
        # after the fault is diagnosed. A missing receipt never opens target cases.
        for fit in FIT_SEEDS:
            for method in ("b5","b5-no-steer","m1","m2","m2-no-steer"):
                p=RUN/str(fit)/method/"selected.json"
                if not p.is_file() or json.loads(p.read_bytes())["episodes"]<500:
                    raise RuntimeError(f"source campaign incomplete: {fit}/{method}")
        for stage in ("refine","gazebo_release","gazebo_campaign","gazebo_report","calibration_figure","final_report"):
            write_json(RUN/"pipeline-status.json",dict(stage=stage,started_ns=time.time_ns()))
            with (RUN/(stage+".log")).open("a") as output:
                subprocess.run([sys.executable,"-u","-B","-m","wing_mj."+stage],check=True,
                    cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
        write_json(RUN/"pipeline-status.json",dict(stage="complete",finished_ns=time.time_ns(),
            report=str(OUT/"target"/"MuJoCo→Gazebo Sim2Sim终审验收报告.md")))

if __name__=="__main__":main()
