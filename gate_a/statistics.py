"""Paired Gate A estimates with explicit exclusions and reproducible seed resampling."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

METHODS = {"dock": ("omni", "turn_drive"), "turn": ("pivot", "center")}
CONDITIONS = {"primary": ("parallel","diagonal"), "stop_roll": ("stopped","rolling")}
SEED = 20261127
REPS = 10000


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if r.get("kind") in (*METHODS, "route")]


def read_design(directory):
    design = directory / "design.json"
    return json.loads(design.read_text()) if design.is_file() else None


def angle_gap(a, b):
    return abs(math.atan2(math.sin(a-b), math.cos(a-b)))


def geom_gap(a, b):
    p, q = a["start_pose"], b["start_pose"]
    return math.dist(p[:2], q[:2]), math.degrees(angle_gap(p[5], q[5]))


def finite_vector(v, size):
    return isinstance(v, (list, tuple)) and len(v) == size and all(
        isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def safe(r):
    return (r.get("valid_start") is True and r.get("success") is True
            and r.get("coverage_valid") is not False and not r.get("physical_obstacle_contact") and all(
        isinstance(r.get(k), (int, float)) and math.isfinite(r[k])
        for k in ("elapsed_s", "min_clearance_m", "min_edge_m", "min_obstacle_m")
    ) and r["elapsed_s"] > 0 and min(r["min_edge_m"], r["min_obstacle_m"], r["min_clearance_m"]) > 0)


def full_wheel_support(r):
    return r.get("coverage_valid") is True and r.get("four_wheel_fraction") == 1.0


def sensor_coverage(row):
    counts = [row.get(k) for k in ("clouds","last_cloud_xyz","gyro_samples","samples")]
    if not all(isinstance(v, (float,int)) and math.isfinite(v) for v in counts):
        return False, None
    clouds, xyz, gyro, samples = counts
    fraction = gyro / samples if samples > 0 else None
    return clouds > 0 and xyz > 0 and fraction is not None and fraction >= .95, fraction


def check_pair(a, b, condition):
    if not a or not b: return "missing method", {}
    if not all(r.get("valid_start") for r in (a,b)): return "invalid physical start", {}
    if not all(finite_vector(r.get(k), length) for r in (a,b)
               for k,length in (("start_pose",6),("start_angles",4),("start_rpm",4))):
        return "missing/nonfinite initial feedback", {}
    xy, yaw = geom_gap(a,b)
    # Steering joint feedback has a bounded, unwrapped physical range.
    steer = max(math.degrees(abs(x-y)) for x,y in zip(a["start_angles"],b["start_angles"]))
    rpms = [max(abs(x) for x in r["start_rpm"]) for r in (a,b)]
    gaps = {"start_xy_diff_m":xy,"start_yaw_diff_deg":yaw,
            "max_steer_diff_deg":steer,"candidate_start_max_rpm":rpms[0],
            "reference_start_max_rpm":rpms[1]}
    if xy > .002 or yaw > .25 or steer > 1: return "unmatched initial pose/steering", gaps
    if condition == "rolling":
        if min(rpms) <= .5: return "rolling start below stopped band", gaps
    elif max(rpms) > .5: return "static start above stopped band", gaps
    sensor_valid = []
    for label,row in (("candidate",a),("reference",b)):
        ok,frac = sensor_coverage(row)
        sensor_valid.append(ok)
        gaps[f"{label}_cloud_frames"] = row.get("clouds")
        gaps[f"{label}_last_valid_cloud_xyz"] = row.get("last_cloud_xyz")
        gaps[f"{label}_gyro_fraction"] = frac
        gaps[f"{label}_sensor_qualified"] = ok
    if not all(sensor_valid): return "inadequate cloud/IMU coverage", gaps
    if not safe(a) or not safe(b): return "unsuccessful/unsafe method", gaps
    return "", gaps


def estimate(x, nboot=REPS):
    if not x: return {"n":0,"median":None,"ci95":None}
    y = np.asarray(x, dtype=float)
    rng = np.random.default_rng(SEED)
    # Resample complete seed pairs as a unit, keeping each before/after difference intact.
    draws = np.median(y[rng.integers(0,len(y),size=(nboot,len(y)))],axis=1)
    return {"n":len(y),"median":float(np.median(y)),"ci95":np.quantile(draws,[.025,.975]).tolist()}


def calculate(rows, design=None):
    keyed, routes = {}, []
    for r in rows:
        kind = r["kind"]
        if kind == "route":
            routes.append(r)
            continue
        block = "primary" if r["condition"] in CONDITIONS["primary"] else "stop_roll"
        if (r["method"] not in METHODS[kind] or r["condition"] not in CONDITIONS[block]
                or (block == "stop_roll" and kind != "dock")):
            raise ValueError(f"Unexpected {kind} method or condition: {r['method']}/{r['condition']}")
        key = (kind, r.get("route_angle"), r["condition"], int(r["seed"]), r["method"])
        if key in keyed: raise ValueError(f"Duplicate episode key: {key}; resolve attempts before comparison")
        keyed[key] = r
    groups = {}
    for kind,angle,condition,seed,method in keyed:
        block = "primary" if condition in CONDITIONS["primary"] else "stop_roll"
        groups.setdefault((kind,angle,block),set()).add(seed)
    if design:
        angle = int(design["angle"])
        for kind in METHODS:
            groups.setdefault((kind, angle, "primary"), set()).update(design["seeds"])
        groups.setdefault(("dock", angle, "stop_roll"), set()).update(design["rolling_seeds"])
    pairs, effects, cross = [], [], []
    for (kind,angle,block),seeds in sorted(groups.items(),key=str):
        preferred,reference = METHODS[kind]
        by_condition = {}
        for condition in CONDITIONS[block]:
            good = {}
            for seed in sorted(seeds):
                a,b = (keyed.get((kind,angle,condition,seed,m)) for m in (preferred,reference))
                reason,gaps = check_pair(a,b,condition)
                line = {"kind":kind,"block":block,"route_angle":angle,"condition":condition,"seed":seed,
                        "candidate":preferred,"reference":reference,"included":not bool(reason),
                        "exclusion":reason,"candidate_reason":a.get("reason","") if a else "absent",
                        "reference_reason":b.get("reason","") if b else "absent",**gaps}
                if not reason:
                    choices = [a.get("geometry_choice"), b.get("geometry_choice")]
                    frozen = design["cases"][kind]["geometry_choice"] if design else choices[0]
                    if len(set(choices)) != 1 or choices[0] != frozen or choices[0] not in METHODS[kind]:
                        raise ValueError(f"Invalid or inconsistent frozen geometry choice: {keyed[kind,angle,condition,seed,preferred]}")
                    line["geometry_choice"] = choices[0]
                    line["both_four_wheel_every_step"] = full_wheel_support(a) and full_wheel_support(b)
                    line["time_saved_s"] = b["elapsed_s"] - a["elapsed_s"]
                    line["extra_clearance_m"] = a["min_clearance_m"] - b["min_clearance_m"]
                    line["edge_clearance_difference_m"] = a["min_edge_m"] - b["min_edge_m"]
                    line["obstacle_clearance_difference_m"] = a["min_obstacle_m"] - b["min_obstacle_m"]
                    line["candidate_min_clearance_m"] = a["min_clearance_m"]
                    line["reference_min_clearance_m"] = b["min_clearance_m"]
                    line["frozen_time_advantage_s"] = line["time_saved_s"] * (1 if choices[0]==preferred else -1)
                    adv = line["frozen_time_advantage_s"]
                    line["geometry_outcome"] = "tie" if abs(adv) <= .02000000001 else ("win" if adv > 0 else "loss")
                    good[seed] = line
                pairs.append(line)
            by_condition[condition] = good
            excluded = Counter(r["exclusion"] for r in pairs if r["kind"]==kind and r["route_angle"]==angle
                               and r["condition"]==condition and not r["included"])
            wins = Counter(r["geometry_outcome"] for r in good.values())
            strict = [r for r in good.values() if r["both_four_wheel_every_step"]]
            effects.append({"kind":kind,"block":block,"route_angle":angle,"condition":condition,"candidate":preferred,
                            "reference":reference,"expected_or_observed_seeds":len(seeds),
                            "excluded":dict(excluded),
                            "both_four_wheel_every_step":{
                                "qualified_pairs":len(strict),"seeds":[r["seed"] for r in strict],
                                "time_saved_s":estimate([r["time_saved_s"] for r in strict]),
                                "extra_clearance_m":estimate([r["extra_clearance_m"] for r in strict])},
                            "frozen_geometry_outcomes":{k:wins[k] for k in ("win","tie","loss")},
                            "frozen_win_fraction_all_qualified":wins["win"]/len(good) if good else None,
                            "candidate_min_clearance_m":estimate([r["candidate_min_clearance_m"] for r in good.values()]),
                            "reference_min_clearance_m":estimate([r["reference_min_clearance_m"] for r in good.values()]),
                            "frozen_time_advantage_s":estimate([r["frozen_time_advantage_s"] for r in good.values()]),
                            "time_saved_s":estimate([r["time_saved_s"] for r in good.values()]),
                            "extra_clearance_m":estimate([r["extra_clearance_m"] for r in good.values()]),
                            "edge_clearance_difference_m":estimate([r["edge_clearance_difference_m"] for r in good.values()]),
                            "obstacle_clearance_difference_m":estimate([r["obstacle_clearance_difference_m"] for r in good.values()])})
        c0,c1 = CONDITIONS[block]
        eligible=[]
        cross_reject=[]
        for seed in sorted(by_condition[c0].keys() & by_condition[c1].keys()):
            same_geom = [geom_gap(keyed[kind,angle,c0,seed,m],keyed[kind,angle,c1,seed,m]) for m in METHODS[kind]]
            if any(x>.002 or yaw>.25 for x,yaw in same_geom):
                cross_reject.append(seed)
            else: eligible.append(seed)
        strict_cross = [s for s in eligible if by_condition[c0][s]["both_four_wheel_every_step"]
                        and by_condition[c1][s]["both_four_wheel_every_step"]]
        gain0 = [by_condition[c0][s]["time_saved_s"] for s in eligible]
        gain1 = [by_condition[c1][s]["time_saved_s"] for s in eligible]
        e0,e1=estimate(gain0),estimate(gain1)
        cross.append({"kind":kind,"block":block,"route_angle":angle,"condition_order":[c0,c1],
                      "paired_seeds":eligible,"excluded_cross_geometry":cross_reject,
                      "both_conditions_all_four_every_step_seeds":strict_cross,
                      "time_saved_by_condition":[e0,e1],
                      "median_per_seed_time_gain_change_s":estimate([y-x for x,y in zip(gain0,gain1)]),
                      "opposite_median_signs":(bool(e0["median"]*e1["median"]<0) if eligible else None),
                      "bootstrap_flip":(bool((e0["ci95"][0]>0 and e1["ci95"][1]<0)
                                          or (e0["ci95"][1]<0 and e1["ci95"][0]>0)) if eligible else None)})
    route_summary=[]
    for angle in sorted({r.get("route_angle") for r in routes},key=str):
        batch=[r for r in routes if r.get("route_angle")==angle]
        route_summary.append({"route_angle":angle,"attempts":len(batch),"successes":sum(safe(r) for r in batch),
            "failures":dict(Counter(str(r.get("reason","unspecified")) for r in batch if not safe(r)))})
    safety = []
    for r in rows:
        support = r.get("scored_h16_masks")
        entry = {k:r.get(k) for k in ("id","kind","condition","route_angle","method","seed",
                                       "reason","min_clearance_m","min_edge_m","min_obstacle_m")}
        entry["nonpositive_edge_clearance"] = r.get("min_edge_m") is not None and r["min_edge_m"] <= 0
        entry["nonpositive_obstacle_clearance"] = r.get("min_obstacle_m") is not None and r["min_obstacle_m"] <= 0
        entry["reported_physical_obstacle_contact"] = r.get("physical_obstacle_contact",r.get("obstacle_contact"))
        entry["full_support_samples"],entry["contact_samples"] = support if support is not None else (None,None)
        # Contact window postprocessing covers every 1 ms physics substep.
        fraction = r.get("four_wheel_fraction")
        entry["four_wheel_fraction"] = fraction
        entry["coverage_valid"] = r.get("coverage_valid")
        entry["longest_no_contact_s_by_wheel"] = r.get("longest_gap_s")
        entry["partial_support_observed"] = (fraction < 1. if fraction is not None else
                support[0] < support[1] if support is not None and support[1] else None)
        safety.append(entry)
    return {"bootstrap":{"replicates":REPS,"seed":SEED,"confidence":.95,"resampling_unit":"matched seed"},
            "paired_time_definition":"T(reference) - T(candidate); positive is faster for candidate",
            "paired_clearance_definition":"min clearance(candidate) - min clearance(reference)",
            "sensor_sensitivity_rule":"Each method needs positive frame and last valid XYZ counts, plus gyro coverage at least 0.95 per active decision sample",
            "four_wheel_every_step_definition":"Complete 1 ms scorer coverage and four_wheel_fraction = 1 for both methods",
            "qualified_pairs":sum(r["included"] for r in pairs),
            "qualified_pairs_with_every_step_four_wheel_support":sum(r.get("both_four_wheel_every_step",False) for r in pairs),
            "attempted":len(rows),"effects":effects,"cross_state":cross,"routes":route_summary,
            "all_attempts_safety":safety,"geometry_win_tie_s":.020}, pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mission",type=Path,default=Path("evidence/gate-a/mission"))
    p.add_argument("--out",type=Path,default=Path("evidence/gate-a/figures"))
    args=p.parse_args()
    summary,pairs=calculate(read_rows(args.mission/"episodes.jsonl"),read_design(args.mission))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"paired-statistics.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    fields=list(dict.fromkeys(k for row in pairs for k in row)) or ["kind","seed","included","exclusion"]
    with (args.out/"paired-seeds.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    print(f"{summary['attempted']} attempts, {sum(r['included'] for r in pairs)}/{len(pairs)} qualified pairs")


if __name__ == "__main__": main()
