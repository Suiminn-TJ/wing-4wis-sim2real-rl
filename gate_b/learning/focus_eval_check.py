"""Pure CPU regressions for focused evaluation. All method outputs below are temporary fixtures."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from rliable import metrics

from gate_b.evaluation import PROPORTIONS, WHEELS, append_attempt, identity
from gate_b.safety import SteeringSafety
from gate_b.steering_trace import SteeringTrace
from gate_b.tournament_eval import native
from gate_b.tournament_eval.bundle import PLANNERS, publish, verify
from gate_scene.geometry import route
from . import focus_eval as ev
from .episode_store import atomic_json, read, sha
from .focus_protocol import SEEDS, STATIC, METHODS


def fails(call, expected):
    try:
        call()
    except expected:
        return
    raise AssertionError("expected negative control to reject input")


def prepare(root):
    scenarios = [dict(seed=900+i, layout=("parallel","diagonal")[i%2]) for i in range(4)]
    split = dict(routes=[-30,-40],scenarios=scenarios)
    campaign = dict(paired_evaluation=split)
    atomic_json(root/"focus-protocol.json",campaign)
    train = SEEDS[0]
    pairs = [[m, None if m in STATIC else train] for m in METHODS]
    plan = dict(**split, full_initializations=[train], bundles=pairs, sha256={})
    for method, seed in pairs:
        path = None
        if method in PLANNERS:
            path = root/"input"/method/"model.json"
            atomic_json(path,dict(method=method, train_seed=seed, abi="public100-mask7",files={},probe=True))
        elif method not in STATIC:
            path = root/"input"/method/"actor.onnx"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"synthetic opaque payload used only for manifest hashing")
        manifest = publish(root/"bundles",method,seed,path,allow_probe=True)
        plan["sha256"][str(manifest.relative_to(root))] = sha(manifest)
    return plan,campaign


class FlatClearance:
    def __init__(self, _, angle): pass
    def sample(self,*args): pass
    def result(self):
        return dict(post_min_m=.1,edge_min_bracket_m=[.06,.07])


def native_fixture(base, angle, end, offset, generation):
    engine=base/"engine-0-fixture"
    engine.mkdir(parents=True)
    source=engine/"contacts.csv.gz"
    p5=route(angle)[-1]
    with gzip.open(source,"wt") as f:
        writer=csv.writer(f)
        writer.writerow(["sim_ns","step","x","y"])
        # Include records before and after the terminal. Only the exact terminal is authoritative.
        writer.writerow([end-1000000,8,p5[0]+5,p5[1]])
        writer.writerow([end,9,p5[0]+offset,p5[1]+.004])
        writer.writerow([end+1000000,10,p5[0]+2,p5[1]])
    proof=dict(source=str(source.relative_to(base)),start_exclusive_ns=end-1000000,end_inclusive_ns=end,
               counted_steps=1,last_physical_step=dict(step=9,sim_ns=end))
    with patch.object(native,"surface", return_value=None), patch.object(native,"ClearanceTrace",FlatClearance):
        result=native.clearance(base,proof,angle)
        if angle == -30 and math.isclose(offset,.003):
            fails(lambda:native.clearance(base,{**proof,"last_physical_step":{"step":8}},angle),ValueError)
            fails(lambda:native.clearance(base,{**proof,"end_inclusive_ns":end+1},angle),ValueError)
    assert math.isclose(result["terminal_p5"]["true_p5_mm"],1000*math.hypot(offset,.004),abs_tol=1e-8)
    # Coverage below uses synthetic duration/counters; no CAD or Gazebo run is asserted.
    return source,proof,result


def make_row(area, plan, case):
    idx=case["seed"]-900
    m=case["method"]
    reason=("success" if idx==0 or m=="M1" else "timeout" if idx in (1,2) else "collision")
    elapsed=135. if reason=="timeout" else 10.+idx
    slug="-".join(map(str,identity(case)))
    base=area/"attempts"/slug/"attempt-cpu"
    epoch=["test-world",7]
    offset=.003+idx*.01
    source,proof,clear=native_fixture(base,case["route_angle"],int(1e9*elapsed),offset,epoch)
    n=round(elapsed*1000)
    proof.update(start_exclusive_ns=0,epoch=epoch,counted_steps=n,expected_steps=n,missing_steps=0,
                 source_sha256=sha(source),four_wheel_steps=n,wheel_mask_histogram={"15":n},clearance=clear)
    proofpath=base/"native-window.json"
    atomic_json(proofpath,proof)
    measured=SteeringSafety()
    csvpath=source.parent/"steering.csv"
    with csvpath.open("w") as f:
        trace=SteeringTrace(f)
        for i in range(4):
            rad=math.radians
            raw=[rad(x) for x in (-96,0,0,0)] if i==0 else [rad(96),0,0,0] if i<=2 else None
            cmd=[rad(i*3),0.,0.,0.];act=[0.,0.,0.,0.]
            if i==1: act[1]=.151
            event=SimpleNamespace(generation=7,t=.02*i,angles=act,angle_targets=cmd)
            trace.record(event,raw);measured.update(event.t,cmd,act,raw)
    s=measured.summary()
    series=csvpath.relative_to(area)
    atomic_json(base/"terminal.json",dict(physics=s))
    decisions=base/"decisions.jsonl"
    decisions.write_text('{}\n')
    row=dict(**case,source="gazebo",reason=reason,elapsed_s=elapsed,success=reason=="success",
        trace=str((base/"episode.json").relative_to(area)),native_proof=str(proofpath.relative_to(area)),
        generation=epoch,physics_steps=n,four_wheel_contact_fraction=1.,min_clearance_m=.06,
        true_p5_mm=clear["terminal_p5"]["true_p5_mm"],mode_changes=0,extra_stops=0,
        shield_interventions=0,public_guard_holds=0,public_caution_ticks=0,p5_exit_result="not_started",
        raw_pair_fraction=s["raw_comparable_intervals"]/s["control_intervals"],
        steering_trace=str(series) if m=="B2" else None,
        failure_trace=str(decisions.relative_to(area)) if reason!="success" else None,
        manifest_sha256=plan["sha256"][f"bundles/{m}/{case['train_seed'] or 'static'}/manifest.json"],
        **{k:s[k] for k in ("control_intervals","raw_comparable_intervals","tracking_excess_s",
            "max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg")},
        **{f"contact_fraction_{w}":1. for w in WHEELS},
        **{f"tracking_excess_{w}_s":float(s["tracking_excess_s_wheel"][i]) for i,w in enumerate(WHEELS)})
    atomic_json(area/row["trace"],row)
    return row


def check_stats(plan,rows):
    # Second fitted replicate with a different continuous score and success status.
    second={**plan,"full_initializations":list(SEEDS),"bundles":plan["bundles"]+[[m,SEEDS[1]] for m in METHODS if m not in STATIC]}
    records={**rows}
    for c in ev.cases(second):
        if c["train_seed"]==SEEDS[1]:
            old=records[identity({**c,"train_seed":SEEDS[0]})]
            value=[10.,14.,5.,1.][c["seed"]-900]
            records[identity(c)]={**old,**c,"true_p5_mm":value}
    # Same cases but distinct empirical distributions. Difference of IQMs and IQM of paired differences diverge.
    for key,row in list(records.items()):
        m,_,_,_,scene=key
        if m=="B4":records[key]={**row,"true_p5_mm":[0.,100.,40.,40.][scene-900]}
        if m=="M1":records[key]={**row,"true_p5_mm":[0.,70.,45.,100.][scene-900]}
    stat=ev.statistics(second,records,repetitions=101)
    r=stat["routes"]["-30"]
    b1=r["methods"]["B1"]
    assert b1["success"]["estimator"]=="proportion" and b1["success"]["point"]==.25
    assert b1["timeout"]["point"]==.5 and b1["collision"]["point"]==.25
    assert b1["successful_elapsed_s"]["defined_episodes"]==1 and b1["true_p5_mm"]["defined_episodes"]==4
    assert r["methods"]["M1"]["true_p5_mm"]["defined_episodes"]==8
    delta=r["paired_differences"]["M1 minus B4"]["true_p5_mm"]
    assert delta["point"]==17.5
    assert delta["point"]!=metrics.aggregate_iqm(np.array([0.,-30.,5.,60.]))
    assert r["layouts"]["parallel"]["methods"]["B1"]["true_p5_mm"]["defined_episodes"]==2
    assert r["layouts"]["diagonal"]["methods"]["B1"]["successful_elapsed_s"]["ci95"] is None
    # Independent slow reference on the exact shared scenario and seed draws.
    rng=np.random.default_rng(20261128)
    scenes=np.empty((101,4),int)
    for ids in ([0,2],[1,3]): scenes[:,ids]=rng.choice(ids,(101,2))
    seeds=rng.integers(2,size=(101,2))
    ref=[]; static=[]
    for which,f in zip(scenes,seeds,strict=True):
        xs=[records[identity(dict(method="M2",train_seed=SEEDS[i],route_angle=-30,**plan["scenarios"][j]))]["true_p5_mm"] for i in f for j in which]
        ys=[records[identity(dict(method="B2",train_seed=None,route_angle=-30,**plan["scenarios"][j]))]["true_p5_mm"] for j in which]
        ref.append(metrics.aggregate_iqm(np.array(xs))-metrics.aggregate_iqm(np.array(ys)))
        static.append(metrics.aggregate_iqm(np.array(ys)))
    np.testing.assert_allclose(r["paired_differences"]["M2 minus B2"]["true_p5_mm"]["ci95"],np.percentile(ref,[2.5,97.5]))
    np.testing.assert_allclose(r["methods"]["B2"]["true_p5_mm"]["ci95"],np.percentile(static,[2.5,97.5]))
    return dict(rate=b1["success"],iqm_delta=delta,slow_paired_reference_draws=len(ref),
                static_physical=4,two_seed_trained_physical=8)


def run():
    with TemporaryDirectory() as temp:
        root=Path(temp)
        plan,registration=prepare(root)
        with patch.object(ev,"config",return_value=registration):
            area=root/"paired-evaluation"
            fails(lambda:ev.coverage(root,plan),FileNotFoundError)
            assert not area.exists()
            atomic_json(root/"evaluation-freeze.json",plan)
            fails(lambda:ev.run_cases(root,plan),ValueError) # a diagnostic probe cannot deploy
            assert not area.exists()
            with patch.object(ev,"verify",side_effect=lambda p,m,s:verify(p,m,s,allow_probe=True)):
                assert ev.coverage(root,plan)["physical"]==0
                cases=ev.cases(plan);ledger=area/"ledger.jsonl"
                err=area/"infra.json"
                atomic_json(err,dict(error="CPU injected reset failure"))
                append_attempt(ledger,dict(**cases[0],reason="infrastructure_error",source="gazebo",
                    trace=str(err.relative_to(area)),error=read(err)["error"]))
                for c in cases[:-1]:
                    append_attempt(ledger,make_row(area,plan,c))
                partial=ev.report(root,plan)
                assert partial["physical"]==71 and len(partial["missing"])==1 and len(partial["infrastructure_attempts"])==1
                assert not (root/"focused-statistics.json").exists() and len(list(csv.DictReader((area/"per-scenario.csv").open())))==72
                with patch("gate_b.tournament_eval.run.work_case") as worker:
                    ev.run_cases(root,plan)
                    assert worker.call_count==1 and worker.call_args.args[1]==cases[-1]
                append_attempt(ledger,make_row(area,plan,cases[-1]))
                full=ev.report(root,plan)
                assert full["complete"] and full["physical"]==72 and read(root/"focused-statistics.json")["repeats"]==10000
                with patch("gate_b.tournament_eval.run.work_case") as worker:
                    ev.run_cases(root,plan);worker.assert_not_called()
                _,rows=ev.ledger_rows(area,plan)
                csvrows=list(csv.DictReader((area/"per-scenario.csv").open()))
                assert len(csvrows)==72 and all(x["true_p5_mm"] and x["native_proof_sha256"] for x in csvrows)
                b2=next(row for row in rows.values() if row["method"]=="B2")
                assert math.isclose(b2["max_raw_request_jump_deg"],192.) and math.isclose(b2["tracking_excess_fr_s"],.02)
                assert math.isclose(b2["raw_pair_fraction"],2/3)
                fails(lambda:ev.evidence(area,{**b2,"true_p5_mm":9999}),ValueError)
                fails(lambda:ev.evidence(area,{**b2,"max_raw_request_jump_deg":168.}),ValueError)
                result=dict(cpu_synthetic_only=True,gazebo_processes=0,heldout_opened=False,
                    no_freeze_or_probe_before_read=True,partial=[71,72],complete=[72,72],infra_attempts=1,
                    resumed_single_unfinished_case=True,exact_1ms_end_step_and_route_required=True,
                    known_3_4_5_mm=5.,both_routes=True,b2_raw_unwrapped_jump_deg=192.,b2_raw_coverage=2/3,
                    paired_reference=check_stats(plan,rows),all_outcome_p5_csv_fields=72,regular_bootstrap_reps=10000)
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=run()
    if args.out:atomic_json(args.out,result)
    print(json.dumps(result,allow_nan=False))
