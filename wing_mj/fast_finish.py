"""Run the compressed Gazebo exam as soon as all source checkpoints are sealed."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .collect import write_json
from .finish_campaign import process_start
from .protocol import OUT,RUN,ROOT

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-pid",required=True,type=int)
    a=ap.parse_args()
    with (RUN/"fast-completion.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=process_start(a.source_pid)
        while start is not None and process_start(a.source_pid)==start:
            time.sleep(5.)
        q=json.loads((OUT/"fast/gazebo-resource-qualification.json").read_bytes())
        if not q["passed"] or q["slots"] not in (4,5) or q["min_available_kib"]<2*1024**2 or any(
                q[k]!=0 for k in ("peak_swap_used_kib","swap_in_delta","swap_out_delta")):
            raise ValueError("no qualified zero-swap Gazebo concurrency measurement")
        for stage,args in (("fast_release",[]),("fast_campaign",["--workers",str(q["slots"])]),("fast_report",[])):
            write_json(RUN/"fast-status.json",dict(stage=stage,utc_ns=time.time_ns()))
            with (RUN/(stage+".log")).open("a") as f:
                subprocess.run([sys.executable,"-u","-B","-m","wing_mj."+stage,*args],
                    cwd=ROOT,env={**os.environ,"PYTHONUNBUFFERED":"1"},stdout=f,stderr=subprocess.STDOUT,check=True)
        write_json(RUN/"fast-status.json",dict(stage="complete",utc_ns=time.time_ns()))
if __name__=="__main__":main()
