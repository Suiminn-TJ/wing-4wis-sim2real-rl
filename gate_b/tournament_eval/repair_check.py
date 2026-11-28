"""Run and score three public B4 development drives. This entry point never trains."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from gate_b.tournament import digest_file, exclusive_slots
from gate_scene.geometry import route
from .bundle import publish
from .run import dump
from .teacher_check import development_episode


def millis(seconds):
    return round(float(seconds) * 1000)


def episode_metrics(root, seed):
    run = root / "attempts" / str(seed) / "attempt-01"
    native = json.loads((run / "native-window.json").read_bytes())
    score = json.loads((run / "episode.json").read_bytes())
    terminal = json.loads((run / "terminal.json").read_bytes())
    engine, = run.glob("engine-*/public-pose.csv")
    engine = engine.parent
    start = native["start_exclusive_ns"] // 1_000_000
    end = native["end_inclusive_ns"] // 1_000_000
    with (engine / "public-pose.csv").open() as f:
        public = {millis(r["sim_s"]): r for r in csv.DictReader(f) if start <= millis(r["sim_s"]) <= end}
    with gzip.open(engine / "contacts.csv.gz", "rt") as f:
        truth = {t: (float(r["x"]), float(r["y"]), float(r["yaw"])) for r in csv.DictReader(f)
                 if (t := int(r["sim_ns"]) // 1_000_000) in public}
    if set(public) != set(truth) or start not in truth or end not in truth:
        raise ValueError("missing time-aligned public/physical pose")
    points = route(-30)
    pose_error = [math.dist((float(r["nav_x"]), float(r["nav_y"])), truth[t][:2])
                  for t, r in public.items()]
    last = public[end]
    last_xy = (float(last["nav_x"]), float(last["nav_y"]))
    leg_start = {}
    for t, r in public.items():
        leg_start.setdefault(r["leg"], (t-start)/1000)
    timing = {}
    for label, radius in (("200mm", .20), ("30mm", .03)):
        arrivals = [t for t,pos in truth.items() if math.dist(pos[:2], points[-1]) <= radius]
        timing[label] = (min(arrivals)-start)/1000 if arrivals else None
    counts = Counter()
    p4_cases = []
    events = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
    for req, res in zip(events[::2], events[1::2], strict=True):
        begin, finish = millis(req["sim_t"]), millis(res["sim_t"])
        leg = int(public[begin]["leg"])
        xy = float(public[begin]["nav_x"]), float(public[begin]["nav_y"])
        action = req["executing"]
        counts[str(action)] += 1
        # Both approach and departure are measured relative to P4 in public coordinates.
        if leg not in (3, 4) or math.dist(xy, points[3]) > .6:
            continue
        options = {}
        for a in (3, 4):
            opt = req["pivot_options"][str(a)]
            options[str(a)] = dict(legal=req["masks"][a], pivot=opt["pivot"],
                                   reasons=[v["reason"] for v in opt["candidates"]],
                                   margin_m=opt["margin_m"])
        angle = math.degrees(math.remainder(truth[finish][2] - truth[begin][2], math.tau))
        p4_cases.append(dict(relative_s=(begin-start)/1000, leg=leg, requested=req["requested"],
                             executed=action, signed_body_turn_deg=angle, active_s=res["active_s"],
                             stop=res["option_end"], actual_pivot=res["pivot_after"],
                             angles_before_rad=req["angles_before"], angles_after_rad=res["angles_after"],
                             heading_request_deg=math.degrees(math.atan2(req["public"][38], req["public"][39])),
                             sector_m=[5*x for x in req["public"][43:51]], options=options))
    physical_pivots = [e for e in p4_cases if e["executed"] in (3, 4) and e["active_s"] > 0
                       and abs(e["signed_body_turn_deg"]) >= 1.
                       and e["actual_pivot"] == e["options"][str(e["executed"])]["pivot"]]
    metrics = terminal["physics"]
    elapsed = score["elapsed_s"]
    caution = .02 * sum(metrics["public_caution_ticks"].values())
    final_error = math.dist(truth[end][:2], points[-1])
    yaw_error = abs(math.degrees(math.remainder(truth[end][2] - math.radians(-30), math.tau)))
    return dict(seed=seed, layout=score["layout"], outcome=score["reason"], elapsed_s=elapsed,
                qualified=(score["success"] and elapsed<95 and final_error<=.03 and yaw_error<=3 and score["p5_exit_result"]=="centered_and_released"),
                public_leg_started_s=leg_start, first_p5_disk_entry_20ms_s=timing,
                final_p5_truth_m=final_error, final_true_yaw_error_deg=yaw_error,
                final_public_to_p5_m=math.dist(last_xy, points[-1]),
                final_nav_truth_m=math.dist(last_xy, truth[end][:2]), max_nav_truth_m=max(pose_error),
                p95_nav_truth_m=float(np.percentile(pose_error,95)), pose_pairs=len(pose_error),
                caution_s=caution, caution_fraction=caution / elapsed,
                bypass_ticks=metrics.get("obstacle_bypass_ticks",0),guard_hold_s=metrics["public_guard_holds"]*.02, guard_reasons=metrics["public_guard_reasons"],
                p4_decisions=len(p4_cases), p4_with_safe_pivot=sum(any(o["legal"] for o in x["options"].values())
                                                                  for x in p4_cases),
                p4_real_pivots=len(physical_pivots), p4_events=p4_cases, actions=dict(counts),
                contact_fraction=score["four_wheel_contact_fraction"], minimum_clearance_m=score["min_clearance_m"],
                p5_exit=score["p5_exit_result"], steering_excess_s=score["tracking_excess_s"],
                source_sha256={str(p.relative_to(root)):digest_file(p) for p in
                               (run/"case.json",run/"episode.json",run/"decisions.jsonl",run/"native-window.json",
                                engine/"public-pose.csv",engine/"public-guard.csv",engine/"contacts.csv.gz",engine/"physics-attestation.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    os.environ["WING_REPAIR_TRACE"] = "1"
    seeds = (381001,381002,381003)
    dump(root/"registration.json",dict(scope="B4 development only",seeds=seeds,angle=-30,
         model_sha256=digest_file(args.model),layouts=["parallel","diagonal","parallel"],
         deadline_s=135,required_success_before_s=95,required_p5_position_m=.03,required_p5_yaw_deg=3,
         required_exit="centered_and_released",p4_pivot_as_diagnostic=True,p4_neighborhood_m=.6,minimum_executed_pivot_turn_deg=1))
    timing_start = time.monotonic()
    with exclusive_slots():
        manifest = publish(root/"bundles","B4",None,args.model.resolve())
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(development_episode, root, manifest, slot) for slot in range(3)]
            for future in futures:
                future.result()
    wall_seconds = time.monotonic() - timing_start
    cases = [episode_metrics(root,s) for s in seeds]
    result = dict(passed=all(c["qualified"] for c in cases), development_only=True, cases=cases, wall_s=wall_seconds,
                  batch_rtf=sum(c["elapsed_s"] for c in cases) / wall_seconds)
    dump(root / "score.json", result)
    print(json.dumps([{k:v for k,v in c.items() if k not in ("source_sha256","p4_events")} for c in cases]),flush=True)
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
