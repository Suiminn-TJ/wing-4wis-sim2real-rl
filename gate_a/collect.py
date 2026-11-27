"""Combine complete scored attempts and preserve departures from the physical endpoint."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"evidence/gate-a/mission"


def read_run(name):
    run=ROOT/"runs"/name
    scored={r["window"]["id"]:r for r in json.loads((run/"score/contact-windows.json").read_text())}
    for line in (run/"episodes.jsonl").read_text().splitlines():
        r=json.loads(line)
        win=scored[r["id"]]
        r["online_success"]=r["success"]
        r["online_reason"]=r["reason"]
        r["physical_obstacle_contact"]=win["any_chassis_post_contact_s"]>0
        r["four_wheel_fraction"]=win["four_wheel_fraction"]
        r["coverage_valid"]=win["coverage_valid"]
        r["longest_gap_s"]={k:v["longest_no_contact_s"] for k,v in win["wheels"].items()}
        clr=win.get("clearance",{})
        r["online_min_edge_m"],r["online_min_obstacle_m"]=r["min_edge_m"],r["min_obstacle_m"]
        if clr:
            r["min_obstacle_m"]=clr["post_min_m"]
            r["min_edge_m"]=clr["edge_min_bracket_m"][0]
            r["min_clearance_m"]=min(r["min_edge_m"],r["min_obstacle_m"])
        if not win["coverage_valid"] or r["physical_obstacle_contact"] or r["min_clearance_m"]<=0:
            r["success"]=False
            r["reason"]=("incomplete_physics_evidence" if not win["coverage_valid"] else
                         "observed_obstacle_contact" if r["physical_obstacle_contact"] else "nonpositive_swept_clearance")
        yield r


def sensor_ready(row):
    return (row["clouds"]>0 and row["last_cloud_xyz"]>0 and row["samples"]>0
            and row["gyro_samples"]/row["samples"]>=.95)


def collect(names,sensor_replay=None):
    rows={}
    for name in names:
        for row in read_run(name):
            if row["id"] in rows:
                raise ValueError("duplicate episode "+row["id"])
            rows[row["id"]]=row
    if sensor_replay:
        def cell(row):
            return row["kind"],row["route_angle"],row["condition"],row["seed"]
        affected={cell(r) for r in rows.values() if not sensor_ready(r)}
        expected_replays={k for k,r in rows.items() if cell(r) in affected}
        replay=list(read_run(sensor_replay))
        if {r["id"] for r in replay}!=expected_replays or len(replay)!=len(expected_replays):
            raise ValueError("Rerun both candidate methods for precisely the cells with a sensor gap")
        if not all(sensor_ready(r) for r in replay):
            raise ValueError("A repeated trial still lacks sensor coverage")
        fields=("run","elapsed_s","samples","gyro_samples","clouds","last_cloud_xyz","success","reason","trace")
        audit=[]
        for r in replay:
            original=rows[r["id"]]
            audit.append({"id":r["id"],"original":{k:original[k] for k in fields},
                          "retest":{k:r[k] for k in fields}})
            rows[r["id"]]=r
        (ROOT/"sensor-replay.json").write_text(json.dumps({"rule":"repeat every method in a cell if any has no cloud, no finite XYZ on its last cloud, or <95% recent gyroscope samples; independent of time and success","comparisons":audit},indent=2)+"\n")
    seen=set(rows)
    rows=list(rows.values())
    design=json.loads((ROOT/"design.json").read_text())
    expected=set()
    for kind,case in design["cases"].items():
        for method in case["methods"]:
            for state in ("parallel","diagonal"):
                for seed in design["seeds"]:
                    expected.add(f"{kind}-30-{method['method']}-{state}-{seed}")
    for angle in (30,40):
        for seed in design["route_seeds"]:
            expected.add(f"route-{angle}-route-stopped-{seed}")
    for seed in design["rolling_seeds"]:
        for state in ("stopped","rolling"):
            for method in ("omni","turn_drive"):
                expected.add(f"dock-30-{method}-{state}-{seed}")
    if seen!=expected:
        raise ValueError(f"formal matrix incomplete; missing {sorted(expected-seen)}, extra {sorted(seen-expected)}")
    with (ROOT/"episodes.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row,allow_nan=False,ensure_ascii=False)+"\n")
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",help="explicit qualified run labels; duplicate episode IDs are an error")
    parser.add_argument("--sensor-replay",help="scored repeat of all methods in every sensor-deficient cell")
    args=parser.parse_args()
    rows=collect(args.runs,args.sensor_replay)
    print(f"{sum(r['success'] for r in rows)}/{len(rows)} scored task endpoints")
