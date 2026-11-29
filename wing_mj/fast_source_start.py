"""Finish the current five-world resource measurement before allocating CPUs to source training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .collect import write_json
from .finish_campaign import process_start
from .protocol import RUN,ROOT

def main():
    path=RUN/"fast-source-launch.json"
    watched={}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            env=(p/"environ").read_bytes().split(b"\0")
            if (p/"comm").read_text().strip()=="gzserver" and any(
                    key.startswith(b"ROS_DOMAIN_ID=") and key.split(b"=",1)[1] in
                    [str(i).encode() for i in range(108,113)] for key in env):
                pid=int(p.name)
                watched[pid]=process_start(pid)
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
    start=time.time_ns()
    while any(t is not None and process_start(i)==t for i,t in watched.items()):
        time.sleep(1.)
    args=[sys.executable,"-u","-B","-m","wing_mj.fast_train","--workers","10"]
    write_json(path,dict(utc_ns=time.time_ns(),queued_utc_ns=start,pid=os.getpid(),workers=10,
        command=args,prior_gazebo_servers=list(watched)))
    os.execv(sys.executable,args)
if __name__=="__main__": main()
