"""Privileged scoring of the archived 1 ms window; this module is excluded from every deployment mount."""
import csv
from functools import lru_cache
import gzip

from gate_scene.geometry import WingSurface
from gate_scene.score import ClearanceTrace


@lru_cache(maxsize=1)
def surface():
    return WingSurface()


def clearance(root,proof,angle):
    trace=ClearanceTrace(surface(),angle)
    count=0
    with gzip.open(root/proof["source"],"rt") as f:
        for r in csv.DictReader(f):
            stamp=int(r["sim_ns"])
            if stamp<=proof["start_exclusive_ns"]:continue
            if stamp>proof["end_inclusive_ns"]:break
            trace.sample(r,int(r["step"]),stamp,count>0)
            count+=1
    if count!=proof["counted_steps"]:raise ValueError("private clearance scored the wrong native window")
    return trace.result()
