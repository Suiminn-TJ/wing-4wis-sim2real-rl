"""CPU checks for independently aged static tyre support and dynamic hull/obstacle evidence."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .scan import SectorMap, STATIC_SUPPORT_MAX_S, STATIC_SUPPORT_DISTANCE_M, MEMORY_MAX_S, MEMORY_DISTANCE_M
from .scan_checks import regress

P=(0.,0.,0.)


def fixture():
    g=SectorMap();g._center(P)
    pts=np.stack(np.meshgrid(np.arange(-.5,.52,.02),np.arange(-.42,.44,.02)),axis=-1).reshape(-1,2)
    def clock(t,travel):
        g.last=t;g.last_pose=P;g.travel=travel
        while g.motion_history and (t-g.motion_history[0][0]>MEMORY_MAX_S or travel-g.motion_history[0][1]>MEMORY_DISTANCE_M):
            g.motion_history.popleft()
        g.motion_history.append((t,travel))
        g.obstacle_cache=None
    def move(t):
        return g.sweep(t,P,(0,0),0.,dx=.066)
    clock(0.,0.)
    g._mark(0,pts,0.);g._mark(1,pts,0.)
    assert move(0.)['authorized']
    clock(30.,3.)
    expired_hull=move(30.)
    assert expired_hull['reason']=='unknown_hull' and expired_hull['unknown_support']==0
    g._mark(1,pts,30.)
    assert move(30.)['authorized']
    g._mark(3,pts,30.)
    assert move(30.)['reason']=='below_surface'
    clock(60.,5.);g._mark(1,pts,60.)
    old_drop=move(60.)
    assert old_drop['reason']=='below_surface' and not old_drop['authorized']
    g._mark(0,pts,60.)
    assert move(60.)['authorized']
    g._mark(4,pts,61.)
    clock(61.,5.);assert move(61.)['reason']=='occluded_sweep'
    clock(95.,6.);g._mark(1,pts,95.)
    assert move(95.)['reason']=='unknown_support'   # the old pre-shadow support does not reappear
    g._mark(0,pts,95.);assert move(95.)['authorized']
    g._mark(2,pts,96.)
    voxels=np.array([[65,0]],int)
    g.occupied_history.append((96.,voxels))
    clock(96.,6.)
    assert move(96.)['reason']=='obstacle'
    clock(125.,7.);g._mark(1,pts,125.)
    old_obstacle=move(125.)
    assert old_obstacle['obstacle_cells']==0 and old_obstacle['reason']=='unknown_support'
    g._mark(0,pts,125.);assert move(125.)['authorized']
    clock(245.,19.);g._mark(1,pts,245.);assert move(245.)['authorized']
    clock(245.001,19.);assert move(245.001)['reason']=='unknown_support'
    g._mark(0,pts,245.001);clock(246.,31.001);g._mark(1,pts,246.)
    assert move(246.)['reason']=='unknown_support'
    assert not move(246.251)['authorized']
    g._mark(0,pts,246.);g._mark(0,pts,-math.inf)
    assert not move(246.)['authorized']
    fresh=SectorMap()
    assert not fresh.sweep(246.,P,(0,0),0.,dx=.066)['authorized']
    # New generation, pose jump, and temporal discontinuity clear both stamp and travel layers.
    for stamp,x in ((1.1,.5),(2.,0.)):
        m=SectorMap();m._center(P);m.last=1.;m.last_pose=P;m.travel=2.;m._mark(0,np.array([[0.,0.]]),1.)
        m.motion_history.append((1.,2.))
        assert m.observe(stamp,np.array([[1.5,0.,-.25]]),(x,0.,0.),(0.,0.))
        i,j=m._indices(np.array([[0.,0.]]))[0]
        assert not np.isfinite(m.layers[0,i,j]) and not np.isfinite(m.layers[5,i,j])
    return dict(static_only_30s_3m=True,unchanged_shell_limit=True,new_drop_short_window_expired_still_veto=True,
                reobserved_ground_after_drop_recovers=True,old_obstacle_expires_without_resurrecting_support=True,
                shadow_postexpiry_revoked_until_reobserved=True,age_and_motion_at_boundary_inclusive=True,
                age_or_motion_beyond_boundary_unknown=True,unsupported_surface_revokes=True,
                stale_pose_stream_and_fresh_epoch_denied=True,pose_and_time_discontinuities_clear_static=True)


def measured(cohort):
    rows=[]
    for path in sorted(cohort.rglob("public-missing-cells.jsonl")):
        raw=path.read_bytes()
        events=[json.loads(line) for line in raw.splitlines()]
        counts=Counter();times=[];distances=[]
        for e in events:
            for c in e["missing_support"]:
                counts["recorded_support_missing"]+=1
                age=c["last_positive_age_s"];distance=c["since_positive_motion_m"]
                if age is None or distance is None:counts["unretained"]+=1;continue
                times.append(age);distances.append(distance)
                if age>STATIC_SUPPORT_MAX_S or distance>STATIC_SUPPORT_DISTANCE_M:counts["beyond_static"]+=1;continue
                counts["within_static_age_and_path"]+=1
                shadow_age=c["last_shadow_age_s"]
                if c["positive_revoked"] or c["shadow_blocks"] or (shadow_age is not None and shadow_age<=age):
                    counts["observed_shadow_or_revoke"]+=1
                else:counts["no_logged_contradiction"]+=1
            counts["recorded_missing_hull"]+=len(e["missing_hull"])
        rows.append(dict(seed=int(path.parents[2].name),source=str(path.relative_to(cohort)),sha256=hashlib.sha256(raw).hexdigest(),
                         snapshots=len(events),counts=dict(counts),max_positive_age_s=max(times),max_positive_motion_m=max(distances)))
    assert [r['seed'] for r in rows]==[381001,381002,381003]
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke02",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    out=dict(implementation_sha256=hashlib.sha256(Path(__file__).with_name('scan.py').read_bytes()).hexdigest(),
             bounds=dict(support_s=STATIC_SUPPORT_MAX_S,support_motion_m=STATIC_SUPPORT_DISTANCE_M,
                         shell_obstacle_s=MEMORY_MAX_S,shell_obstacle_motion_m=MEMORY_DISTANCE_M),
             static_checks=fixture(),previous_checks=regress(),smoke02=measured(args.smoke02),
             interpretation="The recorded positive support, age, travelled distance and shadow attributes are actual public evidence. Old snapshots did not include every expired positive-obstacle/drop timestamp. This is a support eligibility calculation; it cannot certify how many revised full sweeps would run or the terminal outcomes.")
    if args.out:args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out,ensure_ascii=False))
