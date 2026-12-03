"""Search all registered M1 target requests for repeated action alternation near P5."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inspect():
    evidence = ROOT / "evidence/sim2sim/fast"
    runs = Path(os.environ.get("WING_ARCHIVED_GAZEBO", Path.home() / "wing_mujoco_runs/sim2sim-01/fast-target"))
    with (evidence / "per-scenario.csv").open() as f:
        trials = [r for r in csv.DictReader(f) if r["method"] == "M1"]
    with (evidence / "raw-evidence-index.csv").open() as f:
        idx = list(csv.DictReader(f))
    hashes = {r["relative_to_target_root"]: r["sha256"] for r in idx}
    best = None
    seen = total = 0
    for trial in trials:
        file = runs / trial["decisions_log"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == hashes[trial["decisions_log"]]
        window = []
        for row in map(json.loads, file.read_text().splitlines()):
            if row["op"] != "request":
                continue
            total += 1
            x, action = row["public"], row["executing"]
            assert row["masks"][action]
            # Registered P5 lookahead repeats the last waypoint in both slots.
            if x[27] < .5 or x[34:36] != x[36:38] or math.hypot(*x[34:36])*8 > .5:
                window.clear()
                continue
            seen += 1
            if window and action == window[-1][0]:
                window.clear()
            elif len(window) >= 2 and action != window[-2][0]:
                window = window[-1:]
            window.append((action, row["sim_t"], 8*math.hypot(*x[34:36])))
            if best is None or len(window) > best["length"]:
                best = dict(length=len(window), span=window.copy(), fit=trial["train_seed"],
                            case=trial["seed"], condition=trial["condition"], record=trial["decisions_log"])
    return dict(trials=len(trials), requests=total, within_half_metre=seen,
                longest_alternation=best)


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
