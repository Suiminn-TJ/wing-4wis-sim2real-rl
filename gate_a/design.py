"""Freeze candidate paths and the geometry-only decision before the first rollout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from gate_scene.geometry import TAG, TAG_YAW, WingSurface, entry, route
from .policy import turn2, wrap


def shifted(point,yaw,x,y):
    dx,dy=turn2(x,y,yaw)
    return [point[0]+dx,point[1]+dy]


def geometry_case(kind, angle, surface):
    pts=route(angle)
    if kind=="dock":
        start=shifted(pts[0],TAG_YAW,-.15,-.065)+[TAG_YAW+math.radians(8)]
        goal=[*pts[0],TAG_YAW]
        methods=("omni","turn_drive")
    else:
        yaw=math.atan2(pts[3][1]-pts[2][1],pts[3][0]-pts[2][0])
        out=math.atan2(pts[4][1]-pts[3][1],pts[4][0]-pts[3][0])
        start=[*pts[3],yaw]
        goal=shifted(pts[3],out,.32,0)+[out]
        methods=("pivot","center")
    def ideal(method,pivot=(0,0)):
        x,y,yaw=start
        gx,gy,gyaw=goal
        poses=[(x,y,yaw)]
        elapsed=0.
        def move(qx,qy,qa,rotation=None):
            nonlocal x,y,yaw,elapsed
            d=math.hypot(qx-x,qy-y)
            delta=wrap(qa-yaw)
            duration=max(d/.16,abs(delta)/.27)
            count=max(1,math.ceil(duration/.04))
            if rotation is not None:
                anchor=shifted((x,y),yaw,*rotation)
            for i in range(1,count+1):
                u=i/count
                a=yaw+u*delta
                cx,cy=(x+u*(qx-x),y+u*(qy-y))
                if rotation is not None:
                    cx,cy=shifted(anchor,a,-rotation[0],-rotation[1])
                poses.append((cx,cy,a))
            x,y,yaw=poses[-1]
            elapsed+=duration
        if method=="omni":
            move(gx,gy,gyaw)
        elif method=="turn_drive":
            bearing=math.atan2(gy-y,gx-x)
            move(x,y,bearing); move(gx,gy,bearing); move(gx,gy,gyaw)
        else:
            arm=(.185*pivot[0],.130*pivot[1])
            move(x,y,gyaw,arm); move(gx,gy,gyaw)
        clearance=min(surface.clearance(px,py,pa,angle)["min_m"] for px,py,pa in poses)
        return dict(method=method,pivot=list(pivot),ideal_s=elapsed,clearance_m=clearance)
    def key(option):
        return (option["clearance_m"]<=0,option["ideal_s"],-option["clearance_m"],option["pivot"])
    choices=[]
    for method in methods:
        variants=[ideal(method,p) for p in ((1,1),(1,-1),(-1,1),(-1,-1))] if method=="pivot" else [ideal(method)]
        choices.append(min(variants,key=key))
    return dict(start=start,goal=goal,methods=choices,geometry_choice=min(choices,key=key)["method"])


def freeze(dest):
    if dest.exists():
        return json.loads(dest.read_text())
    surface=WingSurface()
    design=dict(angle=-30,seeds=list(range(201,211)),rolling_seeds=[501,502,503],
                cases={k:geometry_case(k,-30,surface) for k in ("dock","turn")},
                steer_deg={"parallel":[90]*4,"diagonal":[-90,90,90,-90],
                           "stopped":[0]*4,"rolling":[0]*4},
                tag=list(TAG),speed_limit_mps=.16,yaw_limit_radps=.27,
                safety="positive signed edge and obstacle clearance, no obstacle contact; four-wheel continuity reported separately",
                base_matching_m=.002,yaw_matching_deg=.25,angle_matching_deg=1.,
                route_seeds=[101,102],clock="simulation seconds including neutral and settling")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",encoding="utf-8") as f:
        json.dump(design,f,ensure_ascii=False,indent=2); f.write("\n")
    return design


if __name__=="__main__":
    import sys
    out=Path(sys.argv[1])
    print(json.dumps(freeze(out)["cases"],indent=2))
    print("sha256",hashlib.sha256(out.read_bytes()).hexdigest())
