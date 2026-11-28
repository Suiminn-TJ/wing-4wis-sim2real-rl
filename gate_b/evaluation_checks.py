"""Synthetic bookkeeping checks for paired intervals; no Gate B episode data is generated."""
import argparse
import json
from pathlib import Path
import tempfile

from .evaluation import METHODS, STATIC, append_attempt, evaluate, expected


def checks():
    config={"smdp":{"full_deadline_s":135.},"training":{
        "seeds":[51,52],"routes":[-30,-40],
        "held_out":[dict(seed=i,layout="diagonal" if i%2 else "parallel") for i in range(12,16)],
        "paired_resamples":40,"bootstrap_seed":5551}}
    rows=[]
    for m,s,a,layout,i in sorted(expected(config),key=str):
        delay=(s or 51)-51
        # Identical held-out effects for all policies; M2 finishes exactly two seconds sooner than M1.
        t=50.+i/2+abs(a)/20+delay+(2. if m=="M1" else 0.)
        rows.append(dict(method=m,train_seed=s,route_angle=a,layout=layout,seed=i,source="gazebo",
                         trace="fixture-only.json",reason="success",elapsed_s=t,min_clearance_m=.05,
                         mode_changes=1,extra_stops=0,tracking_excess_s=.02,
                         max_reference_jump_deg=.5,max_actual_jump_deg=.4,max_raw_request_jump_deg=None,
                         raw_comparable_intervals=0,control_intervals=100,raw_pair_fraction=0.,
                         four_wheel_contact_fraction=.98,public_guard_holds=0,public_caution_ticks=0,
                         **{f"tracking_excess_{k}_s":.01 for k in ("fl","fr","rl","rr")},shield_interventions=0))
    a=evaluate(rows,config)
    b=evaluate(rows,config)
    assert a==b
    ci=a["estimates"]["M1 minus M2"]["capped_elapsed_s"]
    assert abs(ci["point"]-2.)<1e-8 and all(abs(x-2.)<1e-8 for x in ci["ci95"])
    assert a["coverage"]["physical"]==len(rows) and a["raw_request_jump"]["B1"]["absolute_peak_measured_deg"] is None
    # Equal time at failed terminal cannot win speed scores.
    for r in rows:
        if r["method"]=="B2":r.update(reason="collision",elapsed_s=.5)
    failed=evaluate(rows,config)["estimates"]["B2"]
    assert failed["capped_elapsed_s"]["point"]==135. and failed["success"]["point"]==0.
    assert failed["successful_elapsed_s"]=={"point":None,"ci95":None,"defined_resamples":0}
    assert failed["collision"]["point"]==1. and failed["h16_fault"]["point"]==0.
    for strata in a["stratified_estimates"].values():
        assert all(key in strata["M1"] for key in ("success","early_finish","h16_fault","p5_protected_abort","collision","off_wing","timeout"))
        assert strata["M1 minus M2"]["capped_elapsed_s"]["ci95"]==[2.,2.]
    partial=evaluate(rows[:-1],config)
    assert not partial["coverage"]["complete"] and "estimates" not in partial
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);p=d/"ledger.jsonl"
        row=rows[0]
        append_attempt(p,{**row,"reason":"infrastructure_error","error":"deliberate test"})
        append_attempt(p,row)
        try:
            append_attempt(p,row)
        except ValueError:
            blocked=True
        else:blocked=False
        assert blocked
        assert [json.loads(l)["attempt"] for l in p.read_text().splitlines()]==[1,2]
        try:
            append_attempt(p,{**row,"source":"contract_fixture"})
        except ValueError:
            rejected=True
        else:rejected=False
        assert rejected
    return {"source":"deterministic synthetic accounting test; no real Gate B scores",
            "methods":len(METHODS),"static_methods":len(STATIC),"paired_known_difference_s":ci,
            "controlled_failed_episode_score_s":failed["capped_elapsed_s"]["point"],
            "incomplete_matrix_suppresses_rankings":True,"identical_bootstrap_replay":True,
            "duplicate_physical_attempt_rejected":blocked,"fixture_rows_rejected_by_formal_ledger":rejected}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    data=checks()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data))
