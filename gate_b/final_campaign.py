"""Replay sealed policies and run preregistered paired Gazebo trials in three isolated slots."""
import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

from gate_b.evaluation import STATIC, append_attempt, identity
from gate_b.learning.focus_watch import commands
from gate_b.tournament import exclusive_slots, immutable_json
from gate_b.tournament_eval.bundle import ROOT, locate, sha, verify
from gate_b.tournament_eval.run import dump, finalize, key_slug, lines, read, sealed, work_case

RUNS = Path(os.environ.get("WING_FINAL_RUNS", Path.home() / "wing_tournament_runs")).resolve()
OLD = ROOT / "evidence/milestone2-focus-tournament/m2-focus8h-02"
METHODS = ("B2", "B3", "B4", "B5", "M1", "M1-no-residual", "M2")
PROFILES = {"nominal": (1., 50, 0), "friction": (.55, 50, 0), "steer": (1., 35, 0),
            "delay": (1., 50, 40), "extreme": (.30, 25, 80)}


def case(method, angle, layout, seed):
    return dict(method=method, train_seed=None if method in STATIC else 7321,
                route_angle=angle, layout=layout, seed=seed)


def scenarios(draw):
    generator = random.Random(draw)
    seeds = generator.sample(range(100_000_000, 900_000_000), 8)
    return [(angle, layout, seed) for (angle, layout), seed in zip(
        [(a, l) for a in (-30, -40) for l in ("parallel", "diagonal") for _ in range(2)], seeds)]


def paired_domains(fresh):
    """Balance each single-factor exposure within route and initial wheel layout."""
    conditions = {group:{} for group in PROFILES}
    for start in range(0, len(fresh), 2):
        first, second = fresh[start:start+2]
        assert first[:2] == second[:2]
        rng = random.Random(90331 + first[2])
        doses = {}
        for group, values in (("friction", [.30,.55]), ("steer", [25,35]), ("delay", [40,80])):
            rng.shuffle(values)
            doses[group] = values
        for index, (_, _, seed) in enumerate((first,second)):
            for group in PROFILES:
                params = list(PROFILES[group])
                if group in doses:
                    params[{"friction":0, "steer":1, "delay":2}[group]] = doses[group][index]
                conditions[group][str(seed)] = params
    return conditions


def runtime_sources(stage):
    files = ["gate_a/run.py", "gate_a/run.sh", "gate_b/plant.py", "gate_b/worker.py", "gate_b/env.py",
             "gate_b/tournament_profile.py", "gate_b/tournament_eval/run.py", "gate_b/tournament_eval/bundle.py",
             "gate_b/tournament_eval/server.py", "gate_b/tournament_eval/deployment.py", "gate_b/tournament_eval/jail.sh",
             "gate_b/actions.py", "gate_b/terminal_score.py", "gate_b/tournament_eval/native.py",
             "src/wing_nav_chassis_sim/launch/chassis.launch.py"]
    if stage == "m3":
        files += ["gate_b/transport_delay.py", "gate_m3/physical.py", "gate_m3/chassis_dr.launch.py",
                  "gate_b/onboard_pose.py","gate_b/scan.py","gate_b/motion_guard.py","gate_b/native_score.py",
                  "gate_b/observations.py","gate_b/safety.py","gate_b/steering_trace.py",
                  "gate_scene/score.py","gate_b/final_campaign.py","evidence/milestone3/physical-models.json"]
    return {f:sha(ROOT / f) for f in files}


def bind_weights(directory):
    signatures = {}
    for method in METHODS:
        seed = None if method in STATIC else 7321
        src = locate(OLD / "bundles", method, seed)
        spec = verify(src, method, seed)
        dest = locate(directory / "bundles", method, seed)
        dest.parent.mkdir(parents=True, exist_ok=True)
        for name in spec["files"]:
            if name == "model.json":
                model = read(src.parent / name)
                for path, original in model["public_source"].items():
                    actual = sha(ROOT / path)
                    if path != "gate_b/actions.py" and original != actual:
                        raise ValueError(f"unexpected planner change {path}")
                    model["public_source"][path] = actual
                immutable_json(dest.parent / name, model)
            else:
                if not (dest.parent / name).exists():
                    shutil.copyfile(src.parent / name, dest.parent / name)
                if sha(dest.parent / name) != spec["files"][name]:
                    raise ValueError(f"frozen weight/calibration differs {method}/{name}")
        spec["files"] = {name: sha(dest.parent / name) for name in spec["files"]}
        immutable_json(dest, spec)
        verify(dest, method, seed)
        signatures[method] = dict(archived=sha(src), rebound=sha(dest), files=spec["files"])
    return signatures


def register(stage, root):
    root.mkdir(parents=True, exist_ok=True)
    if stage == "m3" and not (root/"clock.json").exists():
        start = time.time()
        immutable_json(root/"clock.json",dict(budget_s=21600,charged_from_utc_s=start,
            deadline_utc_s=start+21600,trial_cutoff_utc_s=start+21000,preflight_included=True))
    fresh = scenarios(730129 if stage == "m2" else 731137)
    jobs = []
    if stage == "m2":
        with (OLD / "per-scenario.csv").open() as stream:
            for r in csv.DictReader(stream):
                if r["method"] == "M2" or (r["method"] in ("M1","B4") and r["reason"] != "success"):
                    jobs.append(["regression", case(r["method"], int(r["route_angle"]), r["layout"], int(r["seed"]))])
        jobs.extend(["fresh", case("M2", *s)] for s in fresh)
    else:
        for index in (0, 6, 2, 4, 1, 7, 3, 5):
            s = fresh[index]
            block = [[profile, case(method, *s)] for profile in PROFILES for method in METHODS]
            random.Random(s[2]).shuffle(block)
            jobs.extend(block)
    if len(jobs) != (20 if stage == "m2" else 280):
        raise ValueError("incomplete trial matrix")
    signatures = bind_weights(root)
    immutable_json(root / "registration.json", dict(stage=stage, base="7c61210",
        scenarios=fresh, jobs=jobs, runtime=runtime_sources(stage), profiles=PROFILES if stage=="m3" else {}, models=signatures,
        adaptation_episodes=0, bootstrap_repetitions=10000, failure_cost_s=135,
        **(dict(conditions=paired_domains(fresh), bootstrap_seed=20261129,
                ranking="success rate descending, then all-attempt capped-time IQM ascending; exact ties shared",
                heldout_extreme="simultaneous minimum friction and RPM and maximum delay; never fitted",
                clock=read(root/"clock.json")) if stage=="m3" else {})))


def worker(root, slot):
    plan = read(root / "registration.json")
    for area, c in plan["jobs"][slot::3]:
        if runtime_sources(plan["stage"]) != plan["runtime"]:
            raise ValueError("shared runtime differs from the preregistered revision")
        if sha(locate(root / "bundles", c["method"], c["train_seed"])) != plan["models"][c["method"]]["rebound"]:
            raise ValueError("deployment bundle changed after registration")
        led = root / area / "ledger.jsonl"
        if any(identity(r)==identity(c) and r["reason"]!="infrastructure_error" for r in lines(led)):
            continue
        if plan["stage"]=="m3":
            mu, rpm, delay = plan["conditions"][area][str(c["seed"])]
            os.environ.update(WING_M3_MU=str(mu), WING_M3_STEER_RPM=str(rpm), WING_GATE_DELAY_MS=str(delay))
        for attempt in range(2):
            try:
                r = work_case(root / area, c, slot, root / "bundles")
                print(area, c["method"], c["seed"], r["reason"], r["elapsed_s"],flush=True)
                break
            except Exception:
                if attempt:
                    raise
                import traceback
                traceback.print_exc()


def reconcile_terminals(root):
    """Count physical terminals sealed before shutdown, without starting a new world."""
    plan=read(root/"registration.json")
    for group,c in plan["jobs"]:
        area=root/group
        ledger=area/"ledger.jsonl"
        already=[r for r in lines(ledger) if identity(r)==identity(c)]
        if any(r["reason"]!="infrastructure_error" for r in already):
            continue
        bucket=area/"attempts"/key_slug(c)
        for trial in sorted(bucket.glob("attempt-*")):
            if sealed(trial):
                row=read(trial/"episode.json") if (trial/"episode.json").exists() else finalize(trial,c,read(trial/"case.json")["slot"])
                append_attempt(ledger,row)
                break
            trace=str((trial/"infrastructure.json").relative_to(area))
            if not any(r["trace"]==trace for r in already):
                if not (trial/"infrastructure.json").exists():
                    dump(trial/"infrastructure.json",dict(error="worker stopped with no sealed physics terminal"))
                append_attempt(ledger,dict(**c,reason="infrastructure_error",source="gazebo",
                    error=read(trial/"infrastructure.json")["error"],trace=trace))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op",choices=("register","run","worker","recover"))
    parser.add_argument("stage",choices=("m2","m3"))
    parser.add_argument("--slot",type=int,choices=range(3))
    parser.add_argument("--deadline-utc", type=float)
    args=parser.parse_args()
    root=RUNS / ("m2-a6-final" if args.stage=="m2" else "m3-dr-final")
    if args.op=="register":
        register(args.stage, root)
    elif args.op=="recover":
        with exclusive_slots():
            reconcile_terminals(root)
    elif args.op=="worker":
        worker(root, args.slot)
    else:
        if not args.deadline_utc:
            parser.error("--deadline-utc is required for a hard wall limit")
        if args.stage == "m3":
            args.deadline_utc = min(args.deadline_utc, read(root/"clock.json")["trial_cutoff_utc_s"])
            from gate_m3.physical import PROFILES as wheel_pairs, key
            if not read(root/"calibration-order.json")["passed"]:
                raise ValueError("matched-condition physical calibration is missing")
            if not all(read(root/"calibration"/key(*pair)/"measured.json")["checks_passed"] for pair in wheel_pairs):
                raise ValueError("traction or steering calibration is incomplete")
            if not all((root/"development"/str(delay)/"commissioning.json").exists() for delay in (0,40,80)):
                raise ValueError("business transport loop is not commissioned")
        with exclusive_slots():
            argv=[[sys.executable,"-B","-m","gate_b.final_campaign","worker",args.stage,"--slot",str(slot)] for slot in range(3)]
            commands(root/"commands", args.stage, argv, args.deadline_utc-time.time(), os.environ.copy())


if __name__=="__main__":
    main()
