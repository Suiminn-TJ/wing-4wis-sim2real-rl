"""Independent replay of the sealed three-seeds-02 B4 development gate under the approved P5 rule."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

from gate_b.onboard_pose import capture_geometry
from gate_b.terminal_score import P1_TRUTH_M, P5_TRUTH_M, within_truth_tolerance
from gate_scene.geometry import TAG_YAW, route

REPO = Path(__file__).resolve().parents[2]
CLOSURE = REPO / "evidence/focused-inspection/closure-08"
OLD_LOCK = {
    "score.json": "0e8602d67e281a62b0aceb88217e4fddcd2515a8116ea510871c349974648364",
    "registration.json": "4a8f8ae866d45be97d65a0946070d8bf2fa6b9e3983081a41f9922bf034b33dc",
    "source-lock.json": "5ecc299972011fe9b4c23f9e567a86cbb3cadab1a307984f4d7aa21ba4f0e05f",
}
RECEIPT_SHA = "bc097cf6f8dc8c3e87ef33989b91d98e89baddece4818c3c5bd3576c13e49077"
EXTRA_SOURCE = ("gate_b/terminal_score.py", "gate_b/tournament_eval/p5_rescore.py",
                "gate_scene/geometry.py", "assets/route/putn_waypoint_generator/src/sample_waypoints.h",
                "gate_b/tournament_eval/native.py", "gate_b/tournament_eval/run.py")
POLICY = dict(schema="wing-p5-truth50-v1", p1_truth_m=P1_TRUTH_M, p5_truth_m=P5_TRUTH_M,
              public_p5_m=.008, true_yaw_deg=3, stopped_rpm=.5, dwell_s=.5, exclusive_elapsed_s=95,
              requires_centered_and_released=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x") as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked(root, files):
    for name, expected in files.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()) and digest(path) == expected, f"hash mismatch: {name}")


def source_lock(old):
    hashes = dict(old["source_sha256"])
    for p in ("gate_b/plant.py", *EXTRA_SOURCE):
        hashes[p] = digest(REPO / p)
    return dict(old, scorer_p5_m=POLICY["p5_truth_m"], source_sha256=hashes)


def limits(row, goal, heading, public=False):
    x, y, yaw = ("nav_x", "nav_y", "nav_yaw") if public else ("x", "y", "yaw")
    distance = math.dist([float(row[x]), float(row[y])], goal)
    error = abs(math.remainder(float(row[yaw]) - heading, math.tau))
    require(math.isfinite(distance) and math.isfinite(error), "nonfinite pose")
    return distance, error


def public_windows(engine, start, end, points, decisions):
    with (engine / "public-pose.csv").open() as f:
        rows = [(round(float(r["sim_s"]) * 1000), r) for r in csv.DictReader(f)]
    public = {t: r for t, r in rows if start <= t <= end}
    require([t for t, _ in rows if start <= t <= end] == list(range(start, end+1, 20)),
            "incomplete or duplicated 20ms public pose")
    require(list(dict.fromkeys(int(r["leg"]) for r in public.values())) == [0,1,2,3,4],
            "unexpected leg sequence")
    p1_at = next(t for t,r in public.items() if int(r["leg"]) == 1) - 20
    actual = [round(d["sim_t"]*1000) for d in decisions if d.get("option_end") == "p1_dwell"]
    require(actual == [p1_at], "P1 leg change disagrees with logged dwell")
    for t in range(p1_at-500, p1_at+1, 20):
        require(capture_geometry(*limits(public[t], points[0], TAG_YAW, True), True),
                "public P1 geometry during dwell")
    candidates = [t for t,r in public.items() if int(r["leg"]) == 4
                  and capture_geometry(*limits(r, points[-1], TAG_YAW, True), False)]
    runs = []
    for t in candidates:
        if runs and runs[-1][1] == t-20:
            runs[-1][1] = t
        else:
            runs.append([t,t])
    require(any(b-a >= 500 for a,b in runs), "no half-second public P5 capture interval")
    return p1_at, candidates[0], runs


def recompute_case(root, old, extras):
    run = root / "attempts" / str(old["seed"]) / "attempt-01"
    episode, window = read(run/"episode.json"), read(run/"native-window.json")
    case, terminal, initial = read(run/"case.json"), read(run/"terminal.json"), read(run/"initial.json")
    engine = (run / window["source"]).parent
    raw_terminal = engine / f"terminal-{window['epoch'][1]}.json"
    receipt = read(raw_terminal)
    additional = {str(p.relative_to(root)):digest(p) for p in
                  (run/"terminal.json", run/"deployment.json", run/"initial.json", raw_terminal)}
    extras.update(additional)
    checked(root, old["source_sha256"])
    require(case["method"] == "B4" and case["seed"] == episode["seed"] == receipt["seed"] == old["seed"]
            and case["layout"] == old["layout"] == receipt["options"]["layout"]
            and case["route_angle"] == -30, "development case metadata disagree")
    require(window["epoch"] == initial["generation"] == episode["generation"] == receipt["generation"]
            and receipt["engine"] == engine.name and receipt["world_id"] == window["epoch"][0],
            "mixed simulation worlds or native generations")
    require(window["source_sha256"] == digest(engine/"contacts.csv.gz"), "native data hash")
    require(receipt["metrics"] == terminal["physics"] and receipt["outcome"] == terminal["reason"] ==
            episode["reason"] == old["outcome"] and old["outcome"] in ("success","early_finish"),
            "historical terminal records disagree or unrelated physical failure")
    manifest = root/"bundles/B4/static/manifest.json"
    identity = read(run/"deployment.json")["identity"]
    require(episode["manifest_sha256"] == identity["manifest_sha256"] == digest(manifest), "wrong model deployed")
    checked(REPO, identity["source_sha256"])
    motion = terminal["physics"]
    released = (motion["p5_exit_in_progress"] and motion["h16_centered"] and motion["h16_phase"] == "idle"
                and motion["owner_present"] is False and episode["p5_exit_result"] == "centered_and_released"
                and receipt["latched"] is False)
    require(episode["p1_reached"] and released, "P1 qualification or centered H16 handoff missing")
    start, end = window["start_exclusive_ns"]//1_000_000, window["end_inclusive_ns"]//1_000_000
    require(start == round(receipt["start_s"]*1000) and end == round(receipt["terminal_s"]*1000)
            and math.isclose((end-start)/1000, old["elapsed_s"], abs_tol=1e-8), "window time mismatch")
    decisions = [json.loads(line) for line in (run/"decisions.jsonl").read_text().splitlines()]
    points = route(case["route_angle"])
    p1_at, p5_start, runs = public_windows(engine, start, end, points, decisions)
    snapshots = [[], []]
    next_stamp = (start+1)*1_000_000
    prev_step = None
    all_four = 0
    with gzip.open(engine/"contacts.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            stamp = int(r["sim_ns"])
            if stamp <= start*1_000_000 or stamp > end*1_000_000:
                continue
            step = int(r["step"])
            require(stamp == next_stamp and (prev_step is None or step == prev_step+1),
                    "missing, duplicate or nonmonotonic 1ms native frame")
            next_stamp += 1_000_000
            prev_step = step
            require(all(int(r[k]) == 0 for k in ("obstacle_mask","body_obstacle","body_wing","ground_mask")),
                    "physical contact outside the wheel/wing pairs")
            all_four += int(int(r["mask"]) == 15)
            t = stamp//1_000_000
            if p1_at-500 <= t <= p1_at:
                snapshots[0].append(limits(r,points[0],TAG_YAW))
            elif p5_start <= t <= end:
                snapshots[1].append(limits(r,points[-1],math.radians(case["route_angle"])))
    require(next_stamp == (end+1)*1_000_000 and prev_step == window["last_physical_step"]["step"] and
            end-start == window["expected_steps"] == window["counted_steps"] and window["missing_steps"] == 0
            and all_four == window["four_wheel_steps"], "incomplete native episode")
    require([len(x) for x in snapshots] == [501,end-p5_start+1], "incomplete dwell evidence")
    p1, p5 = snapshots
    final_m, final_yaw = p5[-1]
    require(math.isclose(final_m,old["final_p5_truth_m"],abs_tol=1e-10) and
            math.isclose(math.degrees(final_yaw),old["final_true_yaw_error_deg"],abs_tol=1e-8),
            "independent endpoint and old endpoint disagree")
    truth_ok = (all(within_truth_tolerance(*v,p1=True) for v in p1) and
                all(within_truth_tolerance(*v,p1=False) for v in p5))
    success = bool(released and truth_ok)
    proof = dict(world_generation=window["epoch"], native_episode_frames=end-start, control_interval_ms=20,
        native_interval_ms=1, p1_dwell_ms=[p1_at-500,p1_at], p1_frames=len(p1),
        p1_max_m=max(v[0] for v in p1), p1_max_yaw_deg=math.degrees(max(v[1] for v in p1)),
        p5_superset_ms=[p5_start,end], p5_frames=len(p5), p5_max_m=max(v[0] for v in p5),
        p5_max_yaw_deg=math.degrees(max(v[1] for v in p5)), public_capture_runs_ms=runs,
        rpm_evidence="Sealed H16 exit follows the public <=0.5 RPM / 0.5 s dwell in original/plant.py. "
                     "Individual control-tick RPM samples were not archived. The complete native P5 "
                     "interval from first admissible public position through handoff covers that dwell.",
        h16_centered=motion["h16_centered"], h16_phase=motion["h16_phase"], owner_present=motion["owner_present"])
    return dict(old, original_outcome=old["outcome"], outcome="success" if success else "early_finish",
                qualified=success and old["elapsed_s"]<POLICY["exclusive_elapsed_s"], true_p5_mm=1000*final_m,
                source_sha256={**old["source_sha256"],**additional}, native_dwell_audit=proof)


def compute(review_dir):
    root = Path(review_dir).resolve()
    checked(root/"original", OLD_LOCK)
    checked(CLOSURE, OLD_LOCK)
    old_lock = read(root/"original/source-lock.json")
    checked(root/"original", {"plant.py":old_lock["source_sha256"]["gate_b/plant.py"]})
    lock = read(root/"source-lock.json")
    require(lock == source_lock(old_lock), "unexpected live scoring source or configuration")
    checked(REPO, lock["source_sha256"])
    require(read(root/"score-policy.json") == POLICY, "score policy mismatch")
    orig_reg = read(root/"original/registration.json")
    require(read(root/"registration.json") == dict(orig_reg, required_p5_position_m=POLICY["p5_truth_m"]),
            "registration mismatch")
    bundle = root/"bundles/B4/static"
    manifest = read(bundle/"manifest.json")
    model = read(bundle/"model.json")
    checked(bundle,manifest["files"])
    require(manifest["method"] == model["method"] == "B4" and model["probe"] is False and
            digest(bundle/"model.json") == orig_reg["model_sha256"] == old_lock["model_sha256"], "B4 model identity")
    checked(REPO,model["public_source"])
    checked(REPO,model["runtime"])
    old = read(root/"original/score.json")
    extras = {}
    cases = [recompute_case(root, case, extras) for case in old["cases"]]
    require(canonical(extras) == RECEIPT_SHA, "historical deployment or native handoff receipt mismatch")
    require([(v["seed"],v["layout"]) for v in cases] == list(zip(orig_reg["seeds"],orig_reg["layouts"])),
            "wrong paired cases")
    return dict(old, passed=all(c["qualified"] for c in cases), cases=cases, schema=POLICY["schema"],
                derivation="Rescore of the original physical runs; no new simulation or training episodes.",
                score_policy_sha256=digest(root/"score-policy.json"), old_score_sha256=OLD_LOCK["score.json"],
                source_lock_sha256=digest(root/"source-lock.json"))


def verify(review_dir):
    root = Path(review_dir).resolve()
    result = compute(root)
    require(read(root/"score.json") == result, "published verdict diverges from native replay")
    return result


def publish(original, old_plant, destination):
    original, destination = Path(original).resolve(), Path(destination).resolve()
    require(not destination.exists(), "review directory already exists")
    checked(original, OLD_LOCK)
    with tempfile.TemporaryDirectory(prefix=".p5-replay-",dir=destination.parent) as tmp:
        root = Path(tmp)/"release"
        (root/"original").mkdir(parents=True)
        for f in OLD_LOCK:
            shutil.copyfile(original/f,root/"original"/f)
        shutil.copyfile(old_plant,root/"original/plant.py")
        shutil.copytree(original/"bundles",root/"bundles")
        for c in read(original/"score.json")["cases"]:
            paths = set(c["source_sha256"])
            attempt = Path("attempts")/str(c["seed"])/"attempt-01"
            engine = (attempt/read(original/attempt/"native-window.json")["source"]).parent
            paths.update(str(attempt/p) for p in ("terminal.json","initial.json","deployment.json"))
            paths.add(str(engine/"terminal-3.json"))
            for name in paths:
                (root/name).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(original/name, root/name)
        write(root/"registration.json",dict(read(original/"registration.json"),required_p5_position_m=P5_TRUTH_M))
        write(root/"score-policy.json",POLICY)
        write(root/"source-lock.json",source_lock(read(original/"source-lock.json")))
        write(root/"score.json",compute(root))
        result = verify(root)
        for p in root.rglob("*"):
            p.chmod(0o555 if p.is_dir() else 0o444)
        root.rename(destination)
        destination.chmod(0o555)
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("review_dir",type=Path)
    cli.add_argument("--publish-from",type=Path)
    cli.add_argument("--old-plant",type=Path)
    args = cli.parse_args()
    if (args.publish_from is None) != (args.old_plant is None):
        cli.error("publishing requires both --publish-from and --old-plant")
    score = (publish(args.publish_from,args.old_plant,args.review_dir)
             if args.publish_from else verify(args.review_dir))
    print(json.dumps(dict(passed=score["passed"],cases=[(c["seed"],c["true_p5_mm"]) for c in score["cases"]])))
