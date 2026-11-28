"""Post-run physical travel in the same native scoring windows as business RTF."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from .verify_native import engine_for


def measure(directory, slot, initial, terminal):
    t0 = round(initial["time"] * 1e9)
    past = terminal["physics"]
    end = t0 + round(terminal["elapsed_s"] * 1e9)
    source = engine_for(directory, slot, initial) / "contacts.csv.gz"
    origin = previous = first_motion = None
    peak_xy = peak_yaw = length_xy = 0.
    sample_count = 0
    with gzip.open(source, "rt") as stream:
        for row in csv.DictReader(stream):
            t = int(row["sim_ns"])
            if not t0 <= t <= end:
                continue
            if t != t0 + sample_count * 1_000_000:
                raise ValueError("noncontiguous 1 ms native displacement window")
            sample_count += 1
            current = (float(row["x"]), float(row["y"]), float(row["yaw"]))
            if origin is None:
                origin = current
            if previous is not None:
                length_xy += math.dist(previous[:2], current[:2])
            separation = math.dist(origin[:2], current[:2])
            peak_xy = max(peak_xy, separation)
            peak_yaw = max(peak_yaw, abs(math.remainder(current[2] - origin[2], 2*math.pi)))
            if first_motion is None and separation >= .030:
                first_motion = (t-t0) / 1e9
            previous = current
    if origin is None or sample_count != (end-t0)//1_000_000+1:
        raise ValueError("incomplete native displacement trace")
    return dict(slot=slot, points_including_initial=sample_count, max_excursion_m=peak_xy,
                end_displacement_m=math.dist(origin[:2], previous[:2]), first_30mm_s=first_motion,
                body_xy_path_m=length_xy, max_yaw_excursion_deg=math.degrees(peak_yaw),
                public_guard_hold_ticks=past["public_guard_holds"], control_intervals=past["control_intervals"],
                public_guard_hold_fraction=past["public_guard_holds"] / past["control_intervals"],
                received_cloud_frames=past["cloud_frames"], fresh_imu_samples=past["fresh_imu_ticks"])


def measure_run(directory):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    data = {"source":"post-run private native CSV, never sent to control; 30 mm denotes displacement from episode origin"}
    for phase, starts in (("warmup_hard_limit","initial_resets"), ("throughput","throughput_resets")):
        finals = summary[phase]["finals"]
        if any(len(terminals) != 1 for terminals in finals):
            raise ValueError("one terminal per scored physical world is required")
        data[phase] = [measure(directory, i, state, finals[i][0]) for i, state in enumerate(summary[starts])]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = measure_run(args.run)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(result["throughput"]))
