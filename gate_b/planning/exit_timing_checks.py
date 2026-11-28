"""Audit P5 return scoring on the archived A0 dead-zone snapshots, without simulating."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ..actions import progress_mask
from ..native import ROOT
from . import policy
from .fsm import goal
from .model import DT, P5_CONTROL_M, PublicHorizon, exit_bonus, exit_duration, option, project

HISTORICAL_REVISION = "64dbc3b"


def load_json(path):
    return json.loads(path.read_bytes())


@contextmanager
def archived_implementation(manifest):
    """Load only the Git blobs named by the signed original deployment manifest."""
    with TemporaryDirectory(prefix="m1-exit-regression-") as temp:
        snapshot = Path(temp)/"legacy_m1_exit"
        for name, expected in manifest["public_source"].items():
            data = subprocess.check_output(["git", "show", f"{HISTORICAL_REVISION}:{name}"], cwd=ROOT)
            assert hashlib.sha256(data).hexdigest() == expected, name
            dest = snapshot/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        for name, expected in manifest["runtime"].items():
            assert policy.sha(ROOT/name) == expected, name
            dst = snapshot/name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(ROOT/name)
        sys.path.insert(0,temp)
        try:
            yield importlib.import_module("legacy_m1_exit.gate_b.planning.policy")
        finally:
            sys.path.remove(temp)
            for name in tuple(sys.modules):
                if name.split(".")[0] == "legacy_m1_exit":
                    del sys.modules[name]


def selected_scores(planner, public, mask):
    """Read the two-level beam on return, keeping the historical decision path intact."""
    scores = {}
    act_code = planner.act.__func__.__code__
    def capture(frame, event, arg):
        if frame.f_code is act_code and event == "return":
            scope = frame.f_locals
            for state, _, reward, disc, path, _ in scope["beam"]:
                first = int(path[0])
                if first not in scores:
                    leaf = disc*planner.terminal_value(state, scope["root"])
                    scores[first] = {"path": list(path), "score": float(reward+leaf),
                                     "reward": float(reward), "discounted_leaf": float(leaf)}
    previous = sys.getprofile()
    try:
        sys.setprofile(capture)
        action = planner.act(public,mask)
    finally:
        sys.setprofile(previous)
    assert action == next(iter(scores))
    return {"choice": action, "by_first_action": scores}


def postconditions():
    # Arrival already inside the public disk, wheel angles still at 35°, 25 RPM.
    x = np.zeros(100,np.float32)
    x[27] = x[39] = x[51] = x[16] = x[20] = 1.
    x[34] = x[36] = .006/8.
    x[:4] = .35
    x[4:8] = .65
    x[8:12] = 25./450.
    mask = np.ones(7,dtype=bool)
    q = option(x,5)
    assert q.terminal_exit and not x[19] and q.physical[4]>0.
    tau = exit_duration(q)
    y, _ = project(x,mask,q,tau)
    assert exit_bonus(q,tau,y) == 40.
    shortened = tau-DT
    incomplete, _ = project(x,mask,q,shortened)
    assert exit_bonus(q,shortened,incomplete) == 0.
    for index, value in ((0,.011),(8,.501/450.),(19,0.),(20,1.),(34,.0081/8.)):
        blocked = y.copy()
        blocked[index] = value
        assert exit_bonus(q,tau,blocked) == 0.
    q.remaining = tau
    assert exit_bonus(q,tau,y) == -20.
    return {"moving_parent_rpm": 25, "uncentered_parent_deg": 35,
            "minimum_complete_s": tau, "post_execution_bonus": 40, "deadline_tie": -20,
            "shortened_dwell_or_center_denied": True, "incomplete_successor_denied": True}


def replay(run):
    endpoint = postconditions()
    model = run/"bundles/M1/7321/model.json"
    manifest = load_json(model)
    archive = run/"paired-evaluation"
    rows = []
    with archived_implementation(manifest) as frozen:
        before = frozen.load_policy(model)
        after = policy.Planner("M1",before.coefficients,before.network)
        live_project = policy.project
        def previous_permissions(x,m,opt,tau):
            y,_ = live_project(x,m,opt,tau)
            _,oldmask = frozen.project(x,m,opt,tau)
            return y,oldmask
        with (archive/"per-scenario.csv").open() as f:
            cases = [r for r in csv.DictReader(f) if r["method"] == "M1"]
        for case in cases:
            source = (archive/case["trace"]).parent/"decisions.jsonl"
            raw = [json.loads(line) for line in source.read_text().splitlines()]
            start = raw[0]["sim_t"]
            for request in raw[::2]:
                x = np.asarray(request["public"],dtype=np.float32)
                mask = np.asarray(request["masks"],dtype=bool)
                dx,dy,angle = goal(x)
                distance = float(np.hypot(dx,dy))
                if (request["requested"] != 0 or not PublicHorizon.from_root(x).final
                    or not P5_CONTROL_M < distance < .023):
                    continue
                old = selected_scores(before,x,mask)
                assert old["choice"] == request["requested"]
                with patch.object(policy,"project",previous_permissions):
                    priced = selected_scores(after,x,mask)
                actual_mask = progress_mask(mask.copy(),angle,True,distance,bool(x[19]))
                joint = selected_scores(after,x,actual_mask)
                rows.append({"route": int(case["route_angle"]), "seed": int(case["seed"]),
                             "elapsed_s": request["sim_t"]-start, "public_distance_mm": 1000*distance,
                             "old_mask": mask.tolist(), "new_mask": actual_mask.tolist(),
                             "archived": old, "pricing_only": priced, "pricing_and_mask": joint})
    counts = {name: dict(Counter(row[name]["choice"] for row in rows))
              for name in ("archived","pricing_only","pricing_and_mask")}
    assert len(rows) == 106 and counts["archived"] == {0:106}
    assert all(row["pricing_only"]["choice"] in (1,5) and row["pricing_and_mask"]["choice"] in (1,5)
               for row in rows), counts
    return {"source_run":str(run),"baseline_revision":HISTORICAL_REVISION,"snapshots":len(rows),
            "reproduce": f"~/.local/wing-rl/bin/python -B -m gate_b.planning.exit_timing_checks {run}",
            "semantics":"Offline rankings at identical archived observations; no new sampled trajectories.",
            "choices":counts,"unit_checks":endpoint,"rows":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=replay(args.run)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x") as out:
            json.dump(result,out,indent=2,allow_nan=False)
            out.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},allow_nan=False))
