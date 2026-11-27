"""Pair the first N fixed seeds of original/reduced aircraft meshes, lidar on/off."""
import argparse
import json
from pathlib import Path

STEP_S = .001
LABELS = ("original_on", "reduced_on", "original_off", "reduced_off")
CONTRASTS = {"reduced_minus_original_on": ("reduced_on", "original_on"),
             "reduced_minus_original_off": ("reduced_off", "original_off"),
             "lidar_on_minus_off_original": ("original_on", "original_off"),
             "lidar_on_minus_off_reduced": ("reduced_on", "reduced_off")}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_run(path):
    directory = path if path.is_dir() else path.parent
    if path.is_file():
        require(path.name in ("episodes.jsonl", "run.json"), f"{path}: expected a run.json or episodes.jsonl")
    info = json.loads((directory/"run.json").read_text())
    rows = [json.loads(line) for line in (directory/"episodes.jsonl").read_text().splitlines() if line.strip()]
    meta, = [r for r in rows if r["kind"] == "run"]
    launch = dict(arg.split(":=", 1) for arg in info["argv"] if ":=" in arg)
    scene = info["scene"]
    require(scene in ("wing-original","wing-reduced"), f"{directory}: unexpected world")
    require(Path(launch["world"]).name == scene+".world" and launch["gui"] == "false", f"{directory}: world/GUI")
    lidar = not meta["no_lidar"]
    require((launch["enable_lidar"] == str(lidar).lower()) and
            (("--no-lidar" in info["bench_argv"]) == (not lidar)), f"{directory}: lidar configuration differs")
    require(meta["duration"] == 30 and not meta["drop_command"], f"{directory}: expected 30 s normal replay")
    pose = tuple(map(float, info["spawn"])) + (float(info["yaw_rad"]),)
    require(pose[:3] == tuple(meta["spawn"]) and pose == tuple(float(launch[k]) for k in ("x","y","z","yaw")),
            f"{directory}: spawn or yaw mismatch")
    physics = dict(t.split("=",1) for t in (directory/"physics.txt").read_text().split() if "=" in t)
    require(physics["engine"] == "ODE" and float(physics["step"]) == STEP_S and
            float(physics["update_rate"]) == 0 and int(physics["four_same_sample"]) > 0,
            f"{directory}: physics/contact preflight differs")
    episodes = [r for r in rows if r["kind"] == "episode"]
    formal = {r["seed"]: r for r in episodes if not r["warmup"]}
    require(len(formal) == sum(not r["warmup"] for r in episodes), f"{directory}: duplicate formal seed")
    for seed, row in formal.items():
        require(seed == meta["seed"] + row["number"] and 0 <= row["number"] < meta["episodes"],
                f"{directory}: unexpected seed {seed}")
        if not row["ok"]:
            continue
        require(set(row["phase_peaks"]) == {"forward","curve","lateral","return_lateral","reverse","return_curve","stop"}
                and row["command_count"] > 0 and row["max_travel_m"] > 0,
                f"{directory}: seed {seed} lacks timed movement/stop phases")
        sensors = row["sensors"]
        endpoints = row["cmd_vel_subscribers"]
        require(set(sensors) == ({"imu","odom","joints","lidar"} if lidar else {"imu","odom","joints"})
                and all(v["count"] > 0 for v in sensors.values())
                and row["cmd_vel_matched_subscribers"] == len(endpoints) == 1
                and endpoints[0]["type"] == "geometry_msgs/msg/Twist" and endpoints[0]["reliability"] == "RELIABLE",
                f"{directory}: seed {seed} did not see the requested sensor and command graph")
        require(row["sim_s"] >= 30-1e-6 and row["gzserver_active_cpu_s"] > 0 and
                0 < row["active_wall_s"] <= row["total_wall_s"] and row["gzserver_rss_kib"] > 0,
                f"{directory}: seed {seed} lacks 30-second timing or resource evidence")
    warm = [r for r in episodes if r["warmup"]]
    fail = {r["seed"]: r.get("error", "failed") for r in formal.values() if not r["ok"]}
    full_counts = {"directory":str(directory), "planned":meta["episodes"], "attempted":len(formal),
                   "passed":len(formal)-len(fail), "failed":len(fail), "failed_seeds":fail,
                   "unattempted_seeds":sorted(set(range(meta["seed"],meta["seed"]+meta["episodes"]))-formal.keys()),
                   "warmup_planned":meta["warmup"], "warmup_attempted":len(warm),
                   "warmup_failed_seeds":{r["seed"]:r.get("error","failed") for r in warm if not r["ok"]},
                   "launch_exit":info["launch_exit"], "client_exit":info["client_exit"]}
    label = scene.split("-")[1] + ("_on" if lidar else "_off")
    settings = {"pose":pose,"step_s":STEP_S,"duration_s":meta["duration"], "seed":meta["seed"],
                "radius_m":meta["radius"],"config":launch["chassis_config"],"world_directory":str(Path(launch["world"]).parent),
                "display":info["display"],"domain":meta["ros_domain"],"gazebo_master":meta["gazebo_master"]}
    return label,settings,formal,full_counts

def metrics(rows):
    sim = sum(r["sim_s"] for r in rows)
    active = sum(r["active_wall_s"] for r in rows)
    total = sum(r["total_wall_s"] for r in rows)
    cpu = sum(r["gzserver_active_cpu_s"] for r in rows)
    steps = sim / STEP_S
    return {"active_rtf":sim/active, "end_to_end_rtf":sim/total,
            "active_wall_us_per_step":1e6*active/steps, "end_to_end_wall_us_per_step":1e6*total/steps,
            "gzserver_cpu_us_per_step":1e6*cpu/steps,
            "peak_gzserver_rss_mib":max(r["gzserver_rss_kib"] for r in rows)/1024,
            "peak_client_rss_mib":max(r["bench_rss_kib"] for r in rows)/1024}

def differences(table):
    return {name:{metric:table[a][metric]-table[b][metric] for metric in table[a]}
            for name,(a,b) in CONTRASTS.items()}

def compare(paths, n):
    conditions, counts = {}, {}
    common_settings = None
    for path in paths:
        label,settings,formal,report = read_run(path)
        require(label not in conditions, f"Repeated condition {label}")
        require(common_settings is None or settings == common_settings, f"{label}: pose, world path or run settings differ")
        common_settings = settings
        conditions[label],counts[label] = formal,report
    require(set(conditions) == set(LABELS), "Need both meshes with lidar on and off")
    requested = list(range(common_settings["seed"], common_settings["seed"] + n))
    pairs, excluded = {}, {}
    for seed in requested:
        cases = {label:conditions[label].get(seed) for label in LABELS}
        present = [r for r in cases.values() if r is not None]
        if present:
            require(all(r["variant"] == present[0]["variant"] for r in present), f"seed {seed}: different commands")
        bad = {label:("unattempted" if r is None else r.get("error","failed"))
               for label,r in cases.items() if r is None or not r["ok"]}
        if bad:
            excluded[seed] = bad
            continue
        table = {label:metrics([r]) for label,r in cases.items()}
        pairs[seed] = {"variant":present[0]["variant"],"conditions":table,"deltas":differences(table),
                       "measured_behaviour":{label:{"max_travel_m":r["max_travel_m"],
                                                   "settled_after_last_nonzero_s":r["settled_after_last_nonzero_s"]}
                                             for label,r in cases.items()}}
    table = {label:metrics([conditions[label][seed] for seed in pairs]) for label in LABELS} if pairs else {}
    return {"settings":common_settings,"all_run_counts":counts, "requested_seeds":requested,
            "common_successes":len(pairs),"excluded_seeds":excluded,"paired_aggregate":table,
            "aggregate_deltas":differences(table) if pairs else {}, "per_seed":pairs,
            "interpretation":"Fixed-seed common successful pairs. Ratios use sums. Full-run failures and missing "
            "attempts are listed separately. Differences subtract the second named condition from the first. "
            "Steps are simulated elapsed time divided by 1 ms. Active wall and gzserver process CPU per step "
            "include enabled sensors, contact, communications and scheduling; these are not solver-only timers. "
            "End-to-end includes reset/observation/command overhead. Peak RSS is sampled. A few serial pairs "
            "show observed differences and are sensitive to warm-up and changing host load."}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths",type=Path,nargs=4,help="Four run directories or their evidence files, any order")
    parser.add_argument("--pairs",type=int,default=5)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    try:
        print(json.dumps(compare(args.paths,args.pairs),indent=2,allow_nan=False))
    except (ValueError,KeyError,OSError) as exc:
        parser.exit(2,f"Comparison rejected: {exc}\n")
