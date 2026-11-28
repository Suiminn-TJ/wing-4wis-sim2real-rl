"""Exercise the revised frozen teacher on three existing -30 degree development seeds."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

from gate_b.tournament import digest_file, exclusive_slots
from .bundle import publish
from .run import dump, finalize, simulate


def development_episode(out, manifest, slot):
    case = dict(method="B4", train_seed=None, route_angle=-30, seed=381001+slot,
                layout=("parallel","diagonal","parallel")[slot])
    run = out/"attempts"/str(case["seed"])/"attempt-01"
    run.mkdir(parents=True, exist_ok=False)
    dump(run/"case.json", {**case, "slot":slot})
    simulate(run, case, slot, manifest)
    row = finalize(run, case, slot)
    actions = Counter()
    streak = longest = 0.
    aligned_count = 0
    approach_streak = longest_approach = 0.
    with (run/"decisions.jsonl").open() as decisions:
        for line in decisions:
            record = json.loads(line)
            if record["op"] == "request":
                x = record["public"]
                requested = record["requested"]
                actions[requested] += 1
                patrol = x[27] == 1
                distance = math.hypot(*(x[34:36] if patrol else x[28:30]))*(8 if patrol else 6)
                heading = math.atan2(*(x[38:40] if patrol else x[30:32]))
                aligned = patrol and requested == 2 and abs(heading)<math.radians(3) and distance>.03
                # Match the independent development counterexample at the 30 mm gate,
                # with enough physical time left to execute a full translation and rotation.
                near_gate = (requested in (2,6) and abs(heading)<math.radians(3 if patrol else 1.5)
                             and .03<distance<=.30 and x[51]*135>4.5)
            else:
                aligned_count += int(aligned)
                streak = streak+record["tau"] if aligned else 0.
                longest = max(longest, streak)
                approach_streak = approach_streak+record["tau"] if near_gate else 0.
                longest_approach = max(longest_approach,approach_streak)
    return dict(seed=case["seed"], layout=case["layout"], outcome=row["reason"], sim_s=row["elapsed_s"],
                p1_public=row["p1_reached"], decisions=row["decisions"], actions=dict(actions),
                aligned_patrol_center_requests=aligned_count, longest_consecutive_aligned_center_s=longest,
                longest_repeated_alignment_at_near_gate_s=longest_approach,
                public_guard_reasons=row["guard_reasons"], physical_trace=row["trace"],
                physical_trace_sha256=digest_file(out/row["trace"]))


def check(out, model):
    out = out.resolve()
    if not (out/"summary.json").is_file():
        out.mkdir(parents=True, exist_ok=False)
        bundle = publish(out/"bundles","B4",None,model)
        deployed = digest_file(bundle.parent/"model.json")
        with ThreadPoolExecutor(max_workers=3) as group:
            cases = list(group.map(lambda i: development_episode(out,bundle,i), range(3)))
        data = dict(role="three preregistered calibration seeds replayed as development QA only",
                    model_sha256=deployed, deployment_sha256=digest_file(bundle), cases=cases)
        dump(out/"summary.json",data)
    data = json.loads((out/"summary.json").read_bytes())
    if data["model_sha256"] != digest_file(model) or [r["seed"] for r in data["cases"]] != [381001,381002,381003]:
        raise ValueError("teacher or development assignments changed")
    for r in data["cases"]:
        if digest_file(out/r["physical_trace"])!=r["physical_trace_sha256"]:
            raise ValueError("teacher development trace no longer matches its receipt")
        if r["longest_repeated_alignment_at_near_gate_s"]>3.:
            raise ValueError(f"repeated aligned rotation persisted for over a full rotation option at seed {r['seed']}")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with exclusive_slots():
        print(json.dumps(check(args.out,args.model)), flush=True)


if __name__ == "__main__":
    main()
