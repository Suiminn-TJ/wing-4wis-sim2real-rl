"""Private scorer checks on the three signed upstream P4 snapshots and explicit negative controls."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

from .actions import PIVOT_EDGE_MARGIN_M
from .pivot_score import score_candidates,summarize

ROOT=Path(__file__).resolve().parents[1]


def check():
    from gate_scene.geometry import WingSurface
    surface=WingSurface()
    archive=ROOT/"evidence/tournament/upstream-5d324254/p4"
    matches=[];sums=[];cpu=0.
    for name in ("nominal-d-a3-01","nominal-p-a3-02","danger-d-a4-02"):
        folder=archive/name
        doc=json.loads((folder/"summary.json").read_bytes())
        req=doc["turn_decisions"][0]
        opts=req["choices"];pose=doc["arrival"]["scorer_pose"];angle=req["target_error"]
        masks=[True]*7
        for a in (3,4):masks[a]=opts[str(a)]["authorized"] and opts[str(a)]["margin_m"]>=PIVOT_EDGE_MARGIN_M
        before=time.perf_counter()
        scored=score_candidates(surface,-30,pose,opts,angle,masks)
        cpu+=time.perf_counter()-before
        true_pose_method=doc["scorer_candidate_geometry"]["first_3_active_seconds"]
        for act,r in scored.items():
            if not r["legal"]:
                assert r["clearance_lower_m"] is None and r["geometry_positive"] is None
                continue
            legacy=next(x for x in true_pose_method["actions"][act] if list(x["pivot"])==r["pivot"])
            assert abs(legacy["min_edge_m"]-r["sampled_edge_m"])<1e-7
            assert abs(legacy["min_post_m"]-r["sampled_post_m"])<1e-7
            assert 0<r["clearance_lower_m"]<=r["clearance_sampled_m"]
            assert math.isclose(r["clearance_sampled_m"]-r["clearance_lower_m"],r["interval_allowance_m"])
        act=int(doc["design"]["action"]);actual=req["requested_pivot"]
        window=json.loads((folder/"native-option-check.json").read_bytes())["windows"][0]
        assert scored[str(act)]["safe"] and actual==scored[str(act)]["pivot"]
        sums.append(dict(candidates=scored,executed_action=act,actual_pivot=actual,option_active_s=req["active_s"],
                         native_delta_yaw_rad=math.radians(window["realized_yaw_deg"])))
        matches.append(dict(input=str((folder/"summary.json").relative_to(ROOT)),sha256=hashlib.sha256((folder/"summary.json").read_bytes()).hexdigest(),
                    active_s=req["active_s"],native_realized_yaw_deg=window["realized_yaw_deg"],private_scored=scored))
    # Deliberately bypass the public mask only in this local negative fixture: geometry still denies
    # both unsafe axes in the signed danger snapshot. The official report scores its actual legal axes.
    dangers=[]
    for axis in ([1,1],[1,0]):
        wrong=copy.deepcopy(opts)
        wrong["3"].update(pivot=axis,authorized=True,margin_m=.10)
        forced=score_candidates(surface,-30,pose,wrong,angle,[True]*7)["3"]
        assert forced["legal"] and not forced["safe"] and forced["post_lower_m"]<0
        dangers.append(dict(pivot=axis,private_lower_m=forced["clearance_lower_m"]))
    refused=score_candidates(surface,-30,pose,opts,angle,[False]*7)
    assert all(not r["safe"] and r["clearance_lower_m"] is None for r in refused.values())
    one=score_candidates(surface,-30,pose,opts,math.radians(.5),masks)
    assert math.isclose(one["4"]["arc_rad"],math.radians(.5)) and one["4"]["safe"]
    extras=dict(candidates=one,executed_action=4,actual_pivot=one["4"]["pivot"],option_active_s=1.,
                native_delta_yaw_rad=.1,native_active_delta_yaw_rad=math.radians(.2))
    test=summarize(sums+[extras,{**extras,"option_active_s":0.},{**extras,"actual_pivot":[0,0]}])
    assert test["decisions"]==6 and test["decisions_with_legal_positive_target_at_least_3deg"]==3
    assert test["by_action"]["4"]["native_option_at_least_1deg"]==2
    assert test["by_action"]["4"]["native_active_yaw_covered"]==1 and test["by_action"]["4"]["native_active_at_least_1deg"]==0
    return dict(scope="Private offline CPU checks on three signed development snapshots, no demonstration or evaluation episode accrued",
                source_sha256=hashlib.sha256(Path(__file__).with_name("pivot_score.py").read_bytes()).hexdigest(),
                matches=matches,genuine_summary=summarize(sums),forced_unsafe_public_permission_only_in_negative_fixture=dangers,
                short_target_vs_observed_yaw_and_active_gate_checked=True,scoring_wall_s=cpu)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args();result=check()
    if args.out:args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(genuine_summary=result["genuine_summary"],forced_unsafe=result["forced_unsafe_public_permission_only_in_negative_fixture"],
                          ms_3_snapshots=1000*result["scoring_wall_s"]),ensure_ascii=False))
