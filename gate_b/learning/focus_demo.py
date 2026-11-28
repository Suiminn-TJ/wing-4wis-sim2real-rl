"""Post-episode scorer for the initial B5 demonstration batch; no privileged observations enter training."""
import csv
import gzip
import json
import math
from pathlib import Path

from .episode_store import atomic_json, read, sha


def judge(rows):
    known=[r for r in rows if r["safe_candidates"] is not None]
    return dict(diagnostic_coverage=len(known),role="diagnostic only; all outcome counts continue training",
                successes=sum(r["success"] for r in rows),safe_candidates=sum(r["safe_candidates"] for r in known),
                executed_pivots=sum(r["executed_pivots"] for r in known),turned_at_least_1_deg=sum(r["turned_at_least_1_deg"] for r in known),
                episodes=rows)


def audit(base,row,surface):
    from gate_scene.geometry import route
    from gate_b.pivot_score import score_candidates
    native=Path(row["native_terminal"]);src=native.parent/"contacts.csv"
    if not src.exists():src=src.with_suffix(".csv.gz")
    journal=base/"episodes"/f'{row["assignment"]["id"]:05d}'/row["attempt"]/"actions.jsonl.gz"
    with gzip.open(journal,"rt") as f:events=[json.loads(l) for l in f]
    # A durable terminal can legitimately be recovered before its last RPC reply.
    if len(events)%2:
        from .episode_store import terminal_reply
        events.append(terminal_reply(events[-1],read(native)))
    pairs=list(zip(events[::2],events[1::2],strict=True))
    ticks=lambda t:round(t*1e9)
    need={ticks(req["time"]) for req,_ in pairs}|{ticks(req["time"]+res["tau_s"]) for req,res in pairs}
    poses={}
    with (gzip.open(src,"rt") if src.suffix==".gz" else src.open()) as f:
        for sample in csv.DictReader(f):
            t=int(sample["sim_ns"])
            if t in need:
                poses[t]=tuple(float(sample[k]) for k in ("x","y","z","roll","pitch","yaw"))
    if not need.issubset(poses):raise ValueError("missing native decision boundary for demonstration audit")
    p4=route(-30)[3];safe=executed=turned=0
    witnesses=[]
    for req,res in pairs:
        t=ticks(req["time"]);pose=poses[t]
        if math.dist(pose[:2],p4)>.6 or req["actor"][27]!=1:continue
        a=res["executed_action"];options=req["pivot_options"];mask=req["hard_mask"]
        arc=math.atan2(req["actor"][38],req["actor"][39])
        ratings=score_candidates(surface,-30,pose,options,arc,mask)
        for key,item in ratings.items():
            action=int(key)
            if mask[action] and item["safe"]:
                safe+=1
                witnesses.append(dict(sim_ns=t,action=action,pivot=options[str(action)]["pivot"],
                                     clearance_lower_m=float(item["clearance_lower_m"])))
        if a in (3,4) and res["physics"].get("option_active_s",0)>0 and res.get("actual_pivot")==options[str(a)]["pivot"]:
            executed+=1
            dy=math.remainder(poses[ticks(req["time"]+res["tau_s"])][5]-pose[5],math.tau)
            turned+=int(abs(dy)>=math.radians(1))
    return dict(id=row["assignment"]["id"],seed=row["assignment"]["scene_seed"],success=row["reason"]=="success",
                safe_candidates=safe,executed_pivots=executed,turned_at_least_1_deg=turned,witnesses=witnesses,
                outcome=row["reason"],native_terminal_sha256=sha(native),raw_journal_sha256=sha(journal))


def first_batch(out,rows):
    from gate_scene.geometry import WingSurface
    if [row["assignment"]["id"] for row in rows]!=[0,1,2] or any(r["source"]!="gazebo" or r["assignment"]["stage"]!="bc" for r in rows):
        raise ValueError("expected first three registered physical demonstrations")
    path=out/"first-demonstrations.json"
    if path.exists():
        recorded=read(path)
        if [d["seed"] for d in recorded["episodes"]]!=[r["assignment"]["scene_seed"] for r in rows]:
            raise ValueError("first-batch diagnostic belongs to another registration")
        return recorded
    surface=WingSurface()
    receipts=[]
    for row in rows:
        try:
            receipts.append(audit(out,row,surface))
        except (ValueError,RuntimeError,KeyError,OSError) as error:
            receipts.append(dict(id=row["assignment"]["id"],seed=row["assignment"]["scene_seed"],
                success=row["reason"]=="success",outcome=row["reason"],safe_candidates=None,
                executed_pivots=None,turned_at_least_1_deg=None,diagnostic_unavailable=str(error)))
    result=judge(receipts)
    atomic_json(path,result)
    return result
