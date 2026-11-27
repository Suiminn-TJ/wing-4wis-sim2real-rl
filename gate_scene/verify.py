"""Offline geometry, marker, and original positive / negative contact reference checks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from bench.scene.prepare import wheel_clearance
from .camera import TagCamera
from .geometry import (GRID, P1, ROOT, TAG, TAG_YAW, WHEELS, WingSurface,
                       entry, obstacle, route)


def axle_height(s,x,y,wheel_yaw):
    ids=set()
    for bx in range(math.floor((x-.06)/s.bucket),math.floor((x+.06)/s.bucket)+1):
        for by in range(math.floor((y-.06)/s.bucket),math.floor((y+.06)/s.bucket)+1):
            ids.update(s.bins.get((bx,by),()))
    c,b=math.cos(wheel_yaw),math.sin(wheel_yaw)
    triangles=s.tri[list(ids)].copy()
    ox,oy=triangles[:,:,0]-x,triangles[:,:,1]-y
    triangles[:,:,0],triangles[:,:,1]=c*ox+b*oy,-b*ox+c*oy
    support=wheel_clearance(triangles.tolist(),0,0)
    if not math.isfinite(support):
        raise ValueError("No cylindrical wheel support")
    return support


def twist(s,x,y,heading):
    c,b=math.cos(heading),math.sin(heading)
    axles=[axle_height(s,x+c*dx-b*dy,y+b*dx+c*dy,heading) for dx,dy in WHEELS]
    return 1000*(axles[0]+axles[3]-axles[1]-axles[2])


def stations(points):
    for seg,(p,q) in enumerate(zip(points,points[1:])):
        dx,dy=q[0]-p[0],q[1]-p[1]
        n=math.ceil(math.hypot(dx,dy)/GRID)
        for i in range(0 if seg==0 else 1,n+1):
            yield seg,i/n,p[0]+dx*i/n,p[1]+dy*i/n,math.atan2(dy,dx)


def geometry(s,angle):
    points=route(angle)
    post=obstacle(angle)
    # Verify the entire cylinder's bottom lies on the wing. Include interior samples to catch holes.
    cx,cy,r,h=post
    floor=[s.height(cx+dx,cy+dy) for dx in np.linspace(-r,r,15) for dy in np.linspace(-r,r,15)
           if dx*dx+dy*dy<=r*r+1e-9]
    rows=[]
    for scope,pts in (("approach",[entry(angle),P1]),("route",points)):
        for seg,f,x,y,track in stations(pts):
            fixed=TAG_YAW if scope=="approach" else math.radians(angle)
            fixed_safe=s.clearance(x,y,fixed,angle)
            course_safe=s.clearance(x,y,track,angle)
            rows.append(dict(scope=scope,segment=seg,f=f,x=x,y=y,wing_z=s.height(x,y),
                             probe_twist_fixed_mm=twist(s,x,y,fixed),
                             probe_twist_tangent_mm=twist(s,x,y,track),
                             edge_fixed_m=fixed_safe["edge_m"],obstacle_fixed_m=fixed_safe["obstacle_m"],
                             edge_tangent_m=course_safe["edge_m"],obstacle_tangent_m=course_safe["obstacle_m"]))
    if any(min(r[k] for k in ("edge_fixed_m","obstacle_fixed_m","edge_tangent_m","obstacle_tangent_m"))<=0 for r in rows):
        raise AssertionError("Nominal path footprint crosses discrete wing or fixed post")
    result={"angle_deg":angle,"waypoints":[[x,y,s.height(x,y)] for x,y in points],
            "entry":[*entry(angle),s.height(*entry(angle))],"post":post,
            "post_base_z":s.height(cx,cy),"post_base_surface_range_m":[min(floor),max(floor)],
            "footprint_m":[.50,.40],"grid_pitch_m":GRID,"grid_clearance_deduction_m":GRID/math.sqrt(2)}
    for scope in ("approach","route"):
        part=[r for r in rows if r["scope"]==scope]
        worst=max(part,key=lambda x:abs(x["probe_twist_fixed_mm"]))
        result[scope]=dict(stations=len(part),four_footprint_queries=len(part)*4,
                    wing_z_range_m=[min(r["wing_z"] for r in part),max(r["wing_z"] for r in part)],
                    min_fixed_edge_m=min(r["edge_fixed_m"] for r in part),
                    min_fixed_post_m=min(r["obstacle_fixed_m"] for r in part),
                    max_abs_fixed_twist_mm=abs(worst["probe_twist_fixed_mm"]),
                    worst_fixed={"x":worst["x"],"y":worst["y"],"segment":worst["segment"],"f":worst["f"]})
    return result,rows


def camera_checks(surface):
    def packets(x,y,burst=None):
        cam=TagCamera(20261127,burst)
        pose=(x,y,surface.height(x,y)+.0535,0,0,TAG_YAW)
        return [p for i in range(1001) for p in cam.tick(i*.02,pose,surface,-30)]
    aligned=packets(*P1)
    again=packets(*P1)
    hidden=packets(*entry())
    blackout=packets(*P1,burst=(1.,1.30))
    kept=[p for p in aligned if p["valid"]]
    assert 0<len(kept)<len(aligned) and aligned==again
    assert not any(p["valid"] for p in hidden)
    burst=[p for p in blackout if 1<=p["sample_t"]<1.3]
    assert len(burst)==3 and not any(p["valid"] for p in burst)
    assert all(set(p)<={"sample_t","delivery_t","valid","id","x_m","y_m","z_m","yaw_rad"} for p in aligned)
    delays=[p["delivery_t"]-p["sample_t"] for p in aligned]
    assert min(delays)>=.06-1e-10 and max(delays)<=.10+1e-10
    return dict(tag_world_xyz=TAG,tag_axis_yaw_rad=TAG_YAW,world_tag_surface_z=surface.height(*TAG[:2]),
                seed=20261127,aligned_delivered=len(aligned),aligned_valid=len(kept),
                aligned_mean_x_m=float(np.mean([p["x_m"] for p in kept])),
                aligned_mean_y_m=float(np.mean([p["y_m"] for p in kept])),
                aligned_sd_x_m=float(np.std([p["x_m"] for p in kept])),
                aligned_sd_y_m=float(np.std([p["y_m"] for p in kept])),
                delay_s=[min(delays),max(delays)],entry_valid=sum(p["valid"] for p in hidden),
                burst_dropped=len(burst),identical_replay=aligned==again)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    surface=WingSurface()
    result={"description":"Original STL; XY registration plus CAD upper-skin projection. A clean height query is geometric support only."}
    for angle in (-30,-40):
        detail,rows=geometry(surface,angle)
        result[str(angle)]=detail
        p=args.out/f"stations{angle}.jsonl"
        with p.open("x") as f:
            for row in rows:
                f.write(json.dumps(row,allow_nan=False)+"\n")
    result["camera"]=camera_checks(surface)
    result["historic_contact_reference"]={}
    for key in ("wing-smoke-01","wing-supported-01"):
        old=(ROOT/f"evidence/runs/{key}/physics.txt").read_text().strip()
        result["historic_contact_reference"][key]=old
    with (args.out/"geometry-camera.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:result[k]["route"] for k in ("-30","-40")},indent=2))


if __name__=="__main__":
    main()
