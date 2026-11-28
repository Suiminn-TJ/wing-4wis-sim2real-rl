"""Independent CAD score of candidate arcs at the true arrived pose; never provides a control input."""
import csv
import gzip
import json
import math

import numpy as np

from gate_scene.geometry import obstacle

from gate_a.policy import turn2, wrap
from .actions import pivot_candidates


def candidate_geometry(surface,pose,heading):
    x,y,z,roll,pitch,yaw=pose
    requested=wrap(heading-yaw)
    bounded=math.copysign(min(abs(requested),.90),requested)
    result={}
    for horizon,arc in (("first_3_active_seconds",bounded),("full_heading_change",requested)):
        n=max(1,math.ceil(abs(math.degrees(arc))/.25))
        rows={}
        for action in (2,3,4):
            group=[]
            for pivot in pivot_candidates(action,requested):
                px,py=.185*pivot[0],.130*pivot[1]
                wx,wy=turn2(px,py,yaw)
                ax,ay=x+wx,y+wy
                closest_post=closest_edge=math.inf
                earliest=None
                for j in range(n+1):
                    a=yaw+arc*j/n
                    dx,dy=turn2(-px,-py,a)
                    q=surface.clearance(ax+dx,ay+dy,a,-30,roll,pitch)
                    closest_post=min(closest_post,q["obstacle_m"])
                    closest_edge=min(closest_edge,q["edge_m"])
                    if earliest is None and q["min_m"]<=0.:
                        earliest=math.degrees(arc*j/n)
                group.append(dict(pivot=pivot,min_post_m=closest_post,min_edge_m=closest_edge,
                                  first_nonpositive_at_deg=earliest))
            rows[str(action)]=group
        result[horizon]=dict(arc_rad=arc,samples=n+1,actions=rows)
    return dict(definition="true start pose, fixed initial roll/pitch, in-plane rigid vehicle arc, 0.25 degree max grid; game scores come from native physics",
                **result)


def classify_returns(root,surface):
    """Match fresh occupied cells to the exact onboard beams that set them and the private cylinder."""
    with gzip.open(root/"p4-positive-cells.json.gz","rt") as f:
        map_view=json.load(f)
    cell=map_view["cell_m"]
    cells={(ix,iy):stamp for ix,iy,stamp in map_view["cells"]}
    with gzip.open(root/"cloud-index.jsonl.gz","rt") as f:
        clouds=[json.loads(line) for line in f]
    requests={round(q["t"]*1e9) for q in clouds if q["t"]<=map_view["t"]}
    poses={}
    with gzip.open(root/"contacts.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            ns=int(r["sim_ns"])
            if ns in requests:
                poses[ns]=[float(r[k]) for k in ("x","y","z","roll","pitch","yaw")]
    cx,cy,radius,height=obstacle(-30)
    base=surface.height(cx,cy)
    band=.024  # three times the simulated measurement standard deviation (8 mm)
    fine_size=map_view.get("fine_cell_m",.004)
    fine_cells={(i,j):stamp for i,j,stamp in map_view.get("fine_cells",[])}
    get_cell=lambda xy,step:tuple(np.floor(np.asarray(xy)/step).astype(int))
    fine_witnesses={}
    witnesses={}
    counts=dict(post=0,nearby_other=0,remote=0)
    with gzip.open(root/"positive-xyz-mapxy.npy.gz","rb") as f:
        for q in clouds:
            points=np.load(f,allow_pickle=False)
            if q["t"]>map_view["t"] or len(points)==0:
                continue
            index=np.floor(points[:,3:5]/cell).astype(int)
            small_indices=np.floor(points[:,3:5]/fine_size).astype(int)
            selected=[i for i,(k,small) in enumerate(zip(index,small_indices))
                      if cells.get(tuple(k))==q["t"] or fine_cells.get(tuple(small))==q["t"]]
            if not selected:
                continue
            ns=round(q["t"]*1e9)
            if ns not in poses:
                raise RuntimeError(f"no native pose at the exact positive cloud timestamp {q['t']}")
            x,y,z,roll,pitch,yaw=poses[ns]
            cr,sr,cp,sp,ca,sa=math.cos(roll),math.sin(roll),math.cos(pitch),math.sin(pitch),math.cos(yaw),math.sin(yaw)
            rot=np.array(((ca*cp,ca*sp*sr-sa*cr,ca*sp*cr+sa*sr),
                          (sa*cp,sa*sp*sr+ca*cr,sa*sp*cr-ca*sr),
                          (-sp,cp*sr,cp*cr)))
            world=(points[selected,:3]+[0.,0.,.20])@rot.T+[x,y,z]
            for pos,hit in zip(selected,world):
                distance=math.hypot(hit[0]-cx,hit[1]-cy)
                dz=hit[2]-base
                on_post=((abs(distance-radius)<=band and .03<=dz<=height+band)
                         or (distance<=radius+band and abs(dz-height)<=band))
                category="post" if on_post else ("nearby_other" if distance<=.8 else "remote")
                cell_id=tuple(index[pos])
                if cells.get(cell_id)==q["t"]:
                    counts[category]+=1
                    stats=witnesses.setdefault(cell_id,{"post":0,"nearby_other":0,"remote":0})
                    stats[category]+=1
                voxel_id=tuple(small_indices[pos])
                if fine_cells.get(voxel_id)==q["t"]:
                    fine_witnesses.setdefault(voxel_id,set()).add(category)
    audit={}
    evidence=json.loads((root/"summary.json").read_text()).get("turn_decisions",[])
    for name,option in (evidence[0]["choices"].items() if evidence else ()):
        results=[]
        for candidate in option["candidates"]:
            keys={get_cell(q,fine_size) for q in candidate.get("blocked_4mm_xy",[])}
            results.append(dict(pivot=candidate["pivot"],reported_blocked=candidate["obstacle_cells"],
                                exact_ids=len(keys),post_confirmed=sum("post" in fine_witnesses.get(k,()) for k in keys),
                                nearby_other_only=sum(fine_witnesses.get(k)=={"nearby_other"} for k in keys),
                                no_exact_source=sum(k not in fine_witnesses for k in keys)))
        audit[name]=results
    by_cell=[dict(ix=int(k[0]),iy=int(k[1]),last_t=cells[k],**v) for k,v in witnesses.items()]
    return dict(snapshot_s=map_view["t"],cell_m=cell,fresh_positive_cells=len(cells),
                witnessed_cells=len(witnesses),post_confirmed_cells=sum(v["post"]>0 for v in witnesses.values()),
                only_nearby_other_cells=sum(v["post"]==0 and v["nearby_other"]>0 for v in witnesses.values()),
                count=counts,initial_blockers_by_action=audit,fine_occupied_cells=len(fine_cells),
                fine_source_matched=len(fine_witnesses),post_centre=[cx,cy,base],radius_m=radius,height_m=height,
                tolerance_m=band,min_side_contact_height_m=.03,nearby_radius_m=.8,
                method="Latest actual positive return per retained odometry cell; original sensor XYZ transformed by the independent 1 ms native pose at acquisition. Near-wing ambiguous base hits excluded from post side.",
                cells=by_cell)
