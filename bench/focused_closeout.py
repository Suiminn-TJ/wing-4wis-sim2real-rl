"""Collect one registered campaign's final report when its coordinator closes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from bench.focused_report import build


def closeout(root, destination):
    clock=json.loads((root/"clock.json").read_bytes())
    deadline=clock["started_utc_ns"]/1e9+8*3600
    while True:
        state=json.loads((root/"status.json").read_bytes()).get("phase")
        if state in ("completed","partial-at-limit","eight-hour-limit"):
            break
        if time.time()>=deadline:
            # The launcher's deadline terminates calculation. Allow its private
            # supervisor to close the current receipts before reading them.
            time.sleep(4)
            break
        time.sleep(min(30,max(.05,deadline-time.time())))
    if not (root/"evaluation-coverage.json").exists() and (root/"evaluation-freeze.json").exists():
        from gate_b.learning.focus_eval import report
        report(root,json.loads((root/"evaluation-freeze.json").read_bytes()))
    csvfile=root/"training-episodes.csv"
    if any(root.glob("learning/*/*/*/episodes/*/episode.json")) or any(root.glob("m1-data/*/episodes/*.npz")):
        subprocess.run([sys.executable,"-B","-m","bench.focused_training_evidence",str(root),str(csvfile)],check=True)
    return build(root,destination,csvfile if csvfile.exists() else None)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    print(closeout(args.run.resolve(strict=True),args.output.resolve()),flush=True)
