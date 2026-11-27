"""Score Gazebo post-ODE CSV windows using (start,end] on simulation seconds or iteration."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path


NS=1_000_000
WHEEL_NAMES=("fl","fr","rl","rr")


class ClearanceTrace:
    """Private, post-run scoring of physical-step poses; calculations never enter observations."""
    def __init__(self,surface,angle):
        from .geometry import projected_box, post_clearance
        self.surface=surface
        self.project=projected_box
        self.post=post_clearance
        self.angle=angle
        self.last=None
        self.edge_upper=self.edge_lower=self.post_min=math.inf
        self.edge_loc=self.post_loc=None
        self.anchor_count=0
        self.max_bound=0.

    def sample(self,row,step,t,contiguous):
        x,y,roll,pitch,yaw=(float(row[k]) for k in ("x","y","roll","pitch","yaw"))
        post=self.post(self.project(x,y,yaw,roll,pitch),self.angle)
        if post<self.post_min:
            self.post_min=post
            self.post_loc={"sim_t":t/1e9,"x":x,"y":y}
        if self.last is None or not contiguous or step%20==0:
            edge=self.surface.clearance(x,y,yaw,self.angle,roll,pitch)["edge_m"]
            self.last=(x,y,roll,pitch,yaw,edge)
            self.anchor_count+=1
            if edge<self.edge_upper:
                self.edge_upper=edge
                self.edge_loc={"sim_t":t/1e9,"x":x,"y":y}
            lower=edge
        else:
            ax,ay,ar,ap,aa,edge=self.last
            delta=sum(abs(math.remainder(v-a,math.tau)) for v,a in
                      ((roll,ar),(pitch,ap),(yaw,aa)))
            # Max 3-D corner radius <0.35 m. sqrt(2)*0.35 bounds movement of
            # the yaw-aligned 2-D bounding rectangle under a change of each Euler angle.
            deviation=math.hypot(x-ax,y-ay)+.50*delta
            self.max_bound=max(self.max_bound,deviation)
            lower=edge-deviation
            if lower<=0:
                # Re-evaluate the support mask explicitly when the sign could change.
                lower=self.surface.clearance(x,y,yaw,self.angle,roll,pitch)["edge_m"]
                if lower<self.edge_upper:
                    self.edge_upper=lower
                    self.edge_loc={"sim_t":t/1e9,"x":x,"y":y}
        self.edge_lower=min(self.edge_lower,lower)

    def result(self):
        if self.last is None:
            return None
        return {"post_min_m":self.post_min,"post_min_location":self.post_loc,
                "edge_min_bracket_m":[self.edge_lower,self.edge_upper],
                "edge_sample_min_location":self.edge_loc,"edge_samples":self.anchor_count,
                "max_interpolated_pose_bound_m":self.max_bound}


class Window:
    def __init__(self,data,surface):
        self.data=dict(data)
        self.id=str(data["id"])
        self.epoch=data.get("epoch")
        self.time="start_t" in data
        if self.time:
            self.start,self.end=[round(float(data[k])*1e9) for k in ("start_t","end_t")]
            self.expected=self.end//NS-self.start//NS
        else:
            self.start,self.end=[int(data[k]) for k in ("start_step","end_step")]
            self.expected=self.end-self.start
        if self.end<=self.start:
            raise ValueError(f"Empty scoring window: {self.id}")
        self.epochs=set()
        self.last_step=self.last_t=self.last_epoch=None
        self.longest=[0]*4
        self.active_missing=[0]*4
        self.missing=[0]*4
        self.start_missing=[None]*4
        self.long_pos=[None]*4
        self.seen=self.all4=self.obstacle=self.wheel_obstacle=0
        self.gaps=self.duplicates=0
        self.stamp_offsets=Counter()
        self.run=None
        self.clearance=ClearanceTrace(surface,data["angle"]) if data.get("angle") in (-30,-40) else None
        self.checkpoints={}
        if data.get("checkpoints"):
            from .geometry import ROOT, route
            angle=data["angle"]
            path=ROOT/"evidence/gate-a/scene/geometry-camera.json"
            with path.open() as f:
                worst=json.load(f)[str(angle)]["route"]["worst_fixed"]
            goals={f"P{i+1}":p for i,p in enumerate(route(angle))}
            goals["worst_fixed"]=(worst["x"],worst["y"])
            for name,(x,y) in goals.items():
                self.checkpoints[name]={"xy":[x,y],"radius_m":.10,"closest_m":None,"visits":0,"steps":0,
                                    "four_wheel_steps":0,"missing_steps":[0]*4,"longest_missing_steps":[0]*4,
                                    "_current":[0]*4,"_inside":False}


    def finish_run(self,writer):
        if self.run:
            writer.writerow([self.id,*self.run])
            self.run=None

    def update(self,row,epoch,step,t,writer):
        self.epochs.add(epoch)
        mask=int(row["mask"])
        obs=int(row["obstacle_mask"])
        body=int(row["body_obstacle"])
        if mask>15 or mask<0 or obs>15 or obs<0:
            raise ValueError("Invalid bit mask")
        self.seen+=1
        self.all4+=mask==15
        self.obstacle+=body!=0
        self.wheel_obstacle+=bool(obs)
        contiguous=(epoch==self.last_epoch and self.last_step is not None and
                    step==self.last_step+1 and t==self.last_t+NS)
        if self.last_step is not None and not contiguous:
            self.gaps+=1
            self.duplicates+=int(epoch==self.last_epoch and (t<=self.last_t or step<=self.last_step))
        if self.clearance:
            self.clearance.sample(row,step,t,contiguous)
        if self.checkpoints:
            x,y=float(row["x"]),float(row["y"])
            for target in self.checkpoints.values():
                tx,ty=target["xy"]
                d=math.hypot(x-tx,y-ty)
                if target["closest_m"] is None or d<target["closest_m"]:
                    target["closest_m"]=d
                if d>target["radius_m"]:
                    target["_inside"]=False
                    continue
                if not (contiguous and target["_inside"]):
                    target["visits"]+=1
                    target["_current"]=[0]*4
                target["_inside"]=True
                target["steps"]+=1
                target["four_wheel_steps"]+=int(mask==15)
                for i in range(4):
                    missing=not bool(mask&(1<<i))
                    target["missing_steps"][i]+=int(missing)
                    target["_current"][i]=target["_current"][i]+1 if missing else 0
                    target["longest_missing_steps"][i]=max(target["longest_missing_steps"][i],target["_current"][i])

        self.last_step,self.last_t,self.last_epoch=step,t,epoch
        if self.run is None or not contiguous or self.run[5:] != [mask,obs,body]:
            self.finish_run(writer)
            self.run=[epoch,step,step,t,t,mask,obs,body]
        else:
            self.run[2]=step
            self.run[4]=t
        if int(row["n_contacts"]) and int(row["contact_min_ns"])>=0:
            diff=(int(row["contact_min_ns"])-t,int(row["contact_max_ns"])-t)
            self.stamp_offsets[diff]+=1
        for i in range(4):
            if mask&(1<<i):
                self.active_missing[i]=0
                continue
            if not contiguous:
                self.active_missing[i]=0
            if self.active_missing[i]==0:
                self.start_missing[i]={"sim_t":t/1e9,"x":float(row["x"]),"y":float(row["y"])}
            self.active_missing[i]+=1
            self.missing[i]+=1
            if self.active_missing[i]>self.longest[i]:
                self.longest[i]=self.active_missing[i]
                self.long_pos[i]=self.start_missing[i]

    def result(self):
        ck={name:{k:v for k,v in metric.items() if not k.startswith("_")}
            for name,metric in self.checkpoints.items()}
        return dict(window=self.data,checkpoints=ck,clearance=self.clearance.result() if self.clearance else None,logged_epochs=sorted(self.epochs),expected_steps=self.expected,
                    measured_steps=self.seen,missing_steps=max(0,self.expected-self.seen),
                    coverage_valid=self.seen==self.expected and self.gaps==0 and len(self.epochs)==1,
                    discontinuities=self.gaps,nonmonotone_steps=self.duplicates,
                    four_wheel_steps=self.all4,four_wheel_fraction=self.all4/self.seen if self.seen else None,
                    any_chassis_post_contact_s=self.obstacle/1000,wheel_post_contact_s=self.wheel_obstacle/1000,
                    wheels={k:dict(no_contact_s=self.missing[i]/1000,longest_no_contact_s=self.longest[i]/1000,
                                   longest_start=self.long_pos[i]) for i,k in enumerate(WHEEL_NAMES)},
                    contact_time_offsets_ns=[dict(oldest_ns=a,newest_ns=b,steps=n)
                                             for (a,b),n in sorted(self.stamp_offsets.items())])


def summarize_windows(csv_path,windows,output):
    """Write a lossless step-mask run table, window stats, and selected 1 ms pose evidence."""
    csv_path,output=Path(csv_path),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    surface=None
    if any(w.get("angle") in (-30,-40) for w in windows):
        from .geometry import WingSurface
        surface=WingSurface()
    items=[Window(d,surface) for d in windows]
    if len({w.id for w in items})!=len(items):
        raise ValueError("Window ids must be unique within an invocation")
    have_pose=any(w.data.get("keep_pose") for w in items)
    pose_file=gzip.open(output/"selected-steps.csv.gz","xt",newline="") if have_pose else None
    open_csv=gzip.open if csv_path.suffix==".gz" else open
    try:
        with open_csv(csv_path,"rt",newline="") as src,gzip.open(output/"contact-runs.csv.gz","xt",newline="") as runs:
            record=csv.writer(runs)
            record.writerow(["id","epoch","first_step","last_step","first_ns","last_ns","wing_mask","obstacle_mask","body_obstacle"])
            reader=csv.DictReader(src)
            if pose_file:
                pose_writer=csv.writer(pose_file)
                pose_writer.writerow(["id",*reader.fieldnames])
            # Index pending windows by clock kind, resetting lists only when an episode changes.
            previous=None
            active=[]
            pending={}
            for row in reader:
                epoch,step,t=(int(row[k]) for k in ("epoch","step","sim_ns"))
                if epoch!=previous:
                    pending={kind:sorted([w for w in items if w.time==kind and w.epoch in (None,epoch)],
                                         key=lambda w:w.start,reverse=True) for kind in (True,False)}
                    active=[]
                    previous=epoch
                for kind,stamp in ((True,t),(False,step)):
                    queue=pending[kind]
                    while queue and queue[-1].start<stamp:
                        active.append(queue.pop())
                if not active:
                    continue
                active=[w for w in active if (t if w.time else step)<=w.end]
                for w in active:
                    w.update(row,epoch,step,t,record)
                    if w.data.get("keep_pose"):
                        pose_writer.writerow([w.id,*row.values()])
            for w in items:
                w.finish_run(record)
    finally:
        if pose_file:
            pose_file.close()
    result=[w.result() for w in items]
    with (output/"contact-windows.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv",type=Path)
    ap.add_argument("windows",type=Path,help="JSON list of id/start_t/end_t or id/start_step/end_step")
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    results=summarize_windows(args.csv,json.loads(args.windows.read_text()),args.out)
    print(json.dumps([{k:d[k] for k in ("window","measured_steps","coverage_valid","four_wheel_fraction")}
                      for d in results],indent=2))
