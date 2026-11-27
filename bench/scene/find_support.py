"""Find alternative four-wheel static verification poses using the original aircraft mesh."""
import json
import math
import random
import sys
from collections import defaultdict
from prepare import ROOT, REGION, OUT, SPAWN, WING, load_stl, world_vertex, overlaps, wheel_clearance, plane_height

CORNERS = [(.185,.130),(.185,-.130),(-.185,.130),(-.185,-.130)]
BIN = .1

def command_clearance(pose):
    sys.path.insert(0,str(ROOT/"bench"))
    from run_benchmark import motion
    radius = math.hypot(.25,.20)
    worst = math.inf
    bounds = [math.inf,-math.inf,math.inf,-math.inf]
    for i in range(50):
        rng = random.Random(20261127+i)
        variant = rng.uniform(.95,1.05),rng.choice((-1,1))
        x,y,_,yaw = pose
        for j in range(1500):
            _,(vx,vy,w) = motion((j+.5)/1500,variant)
            angle = yaw + w*.01
            x += .02*(vx*math.cos(angle)-vy*math.sin(angle))
            y += .02*(vx*math.sin(angle)+vy*math.cos(angle))
            yaw += .02*w
            bounds = [min(bounds[0],x),max(bounds[1],x),min(bounds[2],y),max(bounds[3],y)]
            worst = min(worst,x-REGION[0],REGION[1]-x,y-REGION[2],REGION[3]-y)
    return {"ideal_30s_xy_envelope":bounds,"minimum_body_to_protected_boundary_m":worst-radius}

def search():
    vertices, faces = load_stl(WING)
    world = [world_vertex(v) for v in vertices]
    bins = defaultdict(list)
    for f in faces:
        if not overlaps(f, world):
            continue
        tri = tuple(world[i] for i in f)
        xs,ys,_ = zip(*tri)
        for ix in range(math.floor(min(xs)/BIN), math.floor(max(xs)/BIN)+1):
            for iy in range(math.floor(min(ys)/BIN), math.floor(max(ys)/BIN)+1):
                bins[ix,iy].append(tri)

    def wheel_points(x,y,yaw):
        c,s = math.cos(yaw),math.sin(yaw)
        return [(x+c*dx-s*dy, y+s*dx+c*dy) for dx,dy in CORNERS]

    def point_heights(x,y,yaw):
        values = []
        for tx,ty in wheel_points(x,y,yaw):
            hits = [v for tri in bins[math.floor(tx/BIN),math.floor(ty/BIN)]
                    if (v:=plane_height(tri,tx,ty)) is not None]
            values.append(max(hits))
        return values

    def rolling_heights(x,y,yaw):
        c,s = math.cos(yaw),math.sin(yaw)
        result = []
        for tx,ty in wheel_points(x,y,yaw):
            tris = set()
            for ix in range(math.floor((tx-.06)/BIN),math.floor((tx+.06)/BIN)+1):
                for iy in range(math.floor((ty-.06)/BIN),math.floor((ty+.06)/BIN)+1):
                    tris.update(bins[ix,iy])
            local = [[(c*(a-tx)+s*(b-ty), -s*(a-tx)+c*(b-ty), z)
                     for a,b,z in t] for t in tris]
            result.append(wheel_clearance(local,0.,0.))
        return result

    def twist(h):
        return (h[0]-h[1]) - (h[2]-h[3])

    def grade(h):
        return math.hypot((h[0]+h[1]-h[2]-h[3])/.74,(h[0]-h[1]+h[2]-h[3])/.52)

    def record(x,y,yaw,bounds):
        return {"pose":[x,y,round(max(bounds)+.016,4),yaw], "wheel_axle_z_FL_FR_RL_RR_m":bounds,
                "surface_z_FL_FR_RL_RR_m":point_heights(x,y,yaw),
                "diagonal_residual_mm":1000*twist(bounds),
                "inclination_deg":math.degrees(math.atan(grade(bounds)))}

    shortlist = []
    for ix in range(22):
        for iy in range(27):
            x,y = round(-42.65+ix*.04,2), round(-94.54+iy*.04,2)
            for yaw in (0.,-.2,.2,-.4,.4,-.6,.6):
                h = point_heights(x,y,yaw)
                shortlist.append((abs(twist(h)),x,y,yaw))
    exact = []
    for _,x,y,yaw in sorted(shortlist)[:420]:
        vals = rolling_heights(x,y,yaw)
        offsets = [(x+.014,y),(x-.014,y),(x,y+.014),(x,y-.014)]
        near = [abs(twist(rolling_heights(a,b,yaw))) for a,b in offsets]
        score=abs(twist(vals))+.5*max(near)+.0002*grade(vals)
        exact.append((score,x,y,yaw,vals,max(near)))
    chosen=[]
    for _,x,y,yaw,vals,near in sorted(exact):
        if any(math.hypot(x-r["pose"][0],y-r["pose"][1])<.24 for r in chosen):
            continue
        r=record(x,y,yaw,vals)
        r["maximum_diagonal_residual_neighbour_14mm_mm"]=1000*near
        chosen.append(r)
        if len(chosen)==4: break
    orig=record(SPAWN[0],SPAWN[1],0,rolling_heights(*SPAWN[:2],0.))
    orig["pose"]=[*SPAWN,0.]
    for row in [orig, *chosen]:
        row.update(command_clearance(row["pose"]))
    out={"method":"Horizontal cylinder footprint support at each corner; origin frame X/Y rotated to candidate body yaw. Positive diagonal = FL+RR - FR-RL. Pose candidates are geometry-only until simulated.","original":orig,"candidates":chosen}
    (OUT/"support-candidates.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
if __name__=="__main__": search()
