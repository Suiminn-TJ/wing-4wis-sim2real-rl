"""Export private terminal measurements for completed focused training episodes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def terminal_row(root, path, digest, seed, layout, reason):
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"changed native receipt {path}")
    t = json.loads(raw)
    if (t["seed"], t["options"]["layout"], t["outcome"]) != (seed, layout, reason):
        raise ValueError(f"mismatched native episode {path}")
    distance = t["score"]["true_p5_mm"]
    if not math.isfinite(distance) or distance < 0:
        raise ValueError(f"invalid terminal P5 measurement {path}")
    p = t["metrics"]
    return dict(scene_seed=seed, layout=layout, reason=reason,
                elapsed_s=t["terminal_s"]-t["start_s"], true_p5_mm=distance,
                mode_changes=p["mode_switches"], extra_stops=p["extra_stops"],
                minimum_clearance_online_m=p["min_clearance_m"],
                tracking_excess_s=p["tracking_excess_s"],
                max_actual_jump_deg=p["max_actual_jump_deg"],
                max_reference_jump_deg=p["max_reference_jump_deg"],
                max_raw_request_jump_deg=p["max_raw_request_jump_deg"],
                native_receipt=str(path.relative_to(root)), native_sha256=digest)


def collect(root):
    rows = []
    for f in sorted(root.glob("learning/*/*/*/episodes/*/episode.json")):
        method, variant, init = f.relative_to(root).parts[1:4]
        record = json.loads(f.read_bytes())
        spec = record["assignment"]
        if spec["train_seed"] != int(init) or spec["angle"] != -30 or record["source"] != "gazebo":
            raise ValueError(f"wrong training assignment {f}")
        row = terminal_row(root, Path(record["native_terminal"]), record["native_sha256"],
                           spec["scene_seed"], spec["layout"], record["reason"])
        rows.append(dict(method=method, variant=variant, train_seed=int(init),
                         episode=spec["id"], stage=spec["stage"], decisions=record["steps"], **row))
    for f in sorted(root.glob("m1-data/*/episodes/*.npz")):
        with np.load(f,allow_pickle=False) as a:
            m = json.loads(str(a["meta"].item()))
            steps = len(a["action"])
        if m["angle"] != -30 or m["train_seed"] != int(f.parents[1].name) or m["kind"] != "m1":
            raise ValueError(f"wrong M1 training assignment {f}")
        row = terminal_row(root, f.parents[1]/m["native_trace"], m["native_sha256"],
                           m["seed"], m["layout"], m["reason"])
        rows.append(dict(method="m1", variant="shared", train_seed=m["train_seed"],
                         episode=m["episode"], stage="rollout", decisions=steps, **row))
    ids = {(r["method"], r["variant"], r["train_seed"], r["episode"]) for r in rows}
    if len(rows) != len(ids):
        raise ValueError("duplicate registered training episode")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    data = collect(args.run.resolve(strict=True))
    if not data:
        raise SystemExit("no sealed training episodes")
    with args.output.open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)
    print(f"{len(data)} training receipts verified")
