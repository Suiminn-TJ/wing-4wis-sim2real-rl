"""Privileged scoring of the archived 1 ms window; this module is excluded from every deployment mount."""
import csv
from functools import lru_cache
import gzip
import math

from gate_scene.geometry import WingSurface, route
from gate_scene.score import ClearanceTrace


@lru_cache(maxsize=1)
def surface():
    return WingSurface()


def clearance(root,proof,angle):
    trace=ClearanceTrace(surface(),angle)
    count=0
    endpoint=None
    with gzip.open(root/proof["source"],"rt") as f:
        for r in csv.DictReader(f):
            stamp=int(r["sim_ns"])
            if stamp<=proof["start_exclusive_ns"]:continue
            if stamp>proof["end_inclusive_ns"]:break
            trace.sample(r,int(r["step"]),stamp,count>0)
            count+=1
            if stamp == proof["end_inclusive_ns"]:
                if endpoint is not None or int(r["step"]) != proof["last_physical_step"]["step"]:
                    raise ValueError("ambiguous or wrong final physics step")
                xy = [float(r["x"]), float(r["y"])]
                p5 = list(route(angle)[-1])
                distance = 1000. * math.dist(xy, p5)
                if not math.isfinite(distance):
                    raise ValueError("nonfinite terminal native XY")
                endpoint = dict(step=int(r["step"]), sim_ns=stamp, native_xy_m=xy, p5_xy_m=p5,
                                route_angle=angle, true_p5_mm=distance)
    if count!=proof["counted_steps"]:raise ValueError("private clearance scored the wrong native window")
    if endpoint is None:
        raise ValueError("terminal physics row is missing")
    return dict(**trace.result(), terminal_p5=endpoint)
