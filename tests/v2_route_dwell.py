"""Recompute the two qualification windows from timestamped native samples."""
import gzip
import json
import math

import numpy as np

from gate_scene.geometry import TAG_YAW, route
from wing_mj.fast_early import DWELL, TICK, gate_window, native_frames


def verify_dwells(area, engine, angle):
    transport, = area.rglob("dr-transport.jsonl")
    handoff = json.loads(transport.read_bytes())["delivered_commands"]["exit"]["source_ns"]
    if engine == "mujoco":
        with np.load(area/"native.npz", allow_pickle=False) as raw:
            last_ingress = int(raw["stamps"][np.nonzero(raw["leg"] == 0)[0][-1]])
            rpm = dict(zip(raw["stamps"], raw["rpm"], strict=True))
            poses = dict(zip(raw["stamps"], raw["poses"][:, -1, :][:, [0, 1, 5]], strict=True))
    else:
        controls, = area.rglob("controls.jsonl.gz")
        with gzip.open(controls, "rt") as stream:
            rpm, last_ingress = {}, None
            for row in map(json.loads, stream):
                stamp = round(row["end_s"] * 1e9)
                rpm[stamp] = row["measured_rpm"]
                if row["leg"] == 0:
                    last_ingress = stamp
        native, = area.rglob("contacts.csv.gz")
        poses = native_frames(native, [(t-DWELL, t) for t in (last_ingress, handoff)], handoff)

    report = {}
    for name, at, goal, yaw in [("P1", last_ingress, route(angle)[0], TAG_YAW),
                                ("P5", handoff, route(angle)[-1], math.radians(angle))]:
        geometry = gate_window(poses, at, goal, yaw, p1=name == "P1")
        peak = max(abs(v) for stamp in range(at-DWELL, at+TICK, TICK) for v in rpm[stamp])
        report[name] = dict(**geometry, start_ns=at-DWELL, end_ns=at, frames=DWELL//TICK+1,
                            max_rpm=float(peak), qualified=bool(geometry["ok"] and peak <= .5))
    return report
