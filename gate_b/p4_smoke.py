"""Drive into the registered P4 fixtures with onboard wheel/IMU odometry and time-aligned LiDAR."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np

from gate_a.mission import reset_and_claim, tick_option
from gate_a.policy import Navigation, limit, turn2, wrap
from gate_a.ros_sensors import Sensors
from gate_h16.session import Session
from gate_h16.units import H16Units
from gate_scene.geometry import WingSurface, route
from gate_scene.score import ClearanceTrace
from .native_score import NativeScore
from .onboard_pose import captured_pose
from .safety import SteeringSafety


def write_json(stream, value):
    stream.write(json.dumps(value, allow_nan=False, separators=(",",":"))+"\n")


def fixture(kind,profile):
    pts=route(-30)
    p3,p4,p5=pts[2:]
    incoming=math.atan2(p4[1]-p3[1],p4[0]-p3[0])
    outgoing=math.atan2(p5[1]-p4[1],p5[0]-p4[0])
    # World XY metres. Both fixtures share the same approach start and outbound course.
    target=(*p4,incoming) if kind=="nominal" else (p4[0]+.17,p4[1]-.33,wrap(incoming+math.pi/2))
    if profile=="heading_conditioned":
        # One registered rule for every seed, layout and requested pivot. A large heading
        # change is completed at the upstream viewpoint before the final straight line.
        profile="oblique" if abs(wrap(target[2]-incoming))>math.radians(30) else "direct_fast"
    lead=.50 if profile in ("crossview","oblique") else .20
    start=(p3[0]-lead*math.cos(incoming),p3[1]-lead*math.sin(incoming),incoming)
    waypoints=[]
    if profile=="oblique":
        offset=turn2(-.50,-.24,incoming)
        start=(p3[0]+offset[0],p3[1]+offset[1],incoming)
    if profile=="crossview":
        approach=math.atan2(target[1]-start[1],target[0]-start[0])
        for longitudinal,lateral in ((-1.20,-.20),(-.98,.20)):
            dx,dy=turn2(longitudinal,lateral,approach)
            waypoints.append((target[0]+dx,target[1]+dy,target[2]))
    return start,target,outgoing,waypoints,profile


class Acquisition:
    def __init__(self,sim,row,sensors,surface,files,start,use_map):
        self.sim,self.row,self.sensors=sim,row,sensors
        self.units=H16Units.from_session(sim)
        self.clouds,self.index,self.telemetry,self.scorer,self.positives,self.native=files
        self.pose_history=Navigation(dict(kind="turn",method="center",goal_yaw=start[2],points=[start],
                                         tag=[],prior=start))
        self.generation=row.generation
        self.native.begin(row.t)
        self.geometry=ClearanceTrace(surface,-30)
        self.safety=SteeringSafety()
        self.map=None
        if use_map:
            from .scan import SectorMap
            self.map=SectorMap()
        self.last_cloud=-math.inf
        self.count=self.fused=0
        self.collision=False
        self.sample("reset",None)

    def sample(self,stage,command):
        r=self.row
        if r.generation!=self.generation:
            raise RuntimeError("generation changed after physical ingress began")
        imu_t,imu=self.sensors.inertial(r.t)
        self.pose_history.estimate(dict(t=r.t,angles=r.angles,rpm=r.rpm,gyro=imu[0] if imu else None,tag_samples=[]))
        self.pose=(self.pose_history.x,self.pose_history.y,self.pose_history.yaw)
        stamp,cloud=self.sensors.scan(r.t)
        if cloud is not None and stamp>self.last_cloud:
            self.last_cloud=stamp
            near=min(self.pose_history.history,key=lambda p:abs(p[0]-stamp))
            ct,meas=self.sensors.inertial(stamp)
            capture=captured_pose(self.pose_history.history,stamp)
            attitude=(meas[2],meas[1]) if meas else None
            aligned=capture is not None and attitude is not None and 0<=stamp-ct<=.025
            xyz=cloud[1] if cloud[1] is not None else np.empty((0,3),np.float32)
            np.save(self.clouds,xyz.astype(np.float32,copy=False),allow_pickle=False)
            write_json(self.index,dict(i=self.count,t=stamp,pose=capture,pose_t=stamp if capture is not None else None,nearest_odom_t=near[0],imu_t=ct,
                                       attitude=attitude,aligned=aligned,finite_xyz=cloud[0],stored=len(xyz),
                                       generation=r.generation))
            self.count+=1
            positive=np.empty((0,5),dtype=np.float64)
            if aligned:
                self.fused+=1
                if self.map is not None and self.map.observe(stamp,xyz,capture,attitude=attitude):
                    positive=np.column_stack((self.map.last_obstacle_xyz,self.map.last_obstacle_xy))
            np.save(self.positives,positive,allow_pickle=False)
        self.collision|=self.native.read(r.t,self.geometry)
        self.safety.update(r.t,r.angle_targets,r.angles)
        write_json(self.telemetry,dict(t=r.t,seq=r.seq,generation=r.generation,stage=stage,pose=self.pose,
                    imu_t=imu_t,imu=imu,angles=r.angles,targets=r.angle_targets,rpm=r.rpm,stopped=r.stopped,
                    h16=self.sim.control.phase,selection=self.sim.control.selection,command=command,
                    requested_h16_reference=self.units.reference(command) if command is not None else None))
        write_json(self.scorer,dict(t=r.t,pose=r.pose,contacts=r.contact_masks))
        if self.collision or self.geometry.edge_lower<=0 or self.geometry.post_min<=0:
            raise RuntimeError("private adjudicator stopped a physical contact/wing-edge violation")
        if r.fault or self.sim.control.phase in ("blocked","control_lost","fault_hold"):
            raise RuntimeError(f"H16 fault at {r.t}: {self.sim.control.phase}")

    def tick(self,stage,mode,pivot=(0,0),forward=0.,left=0.,turn=0.):
        cmd=self.units.encode(mode,pivot,forward_mps=forward,left_mps=left,yaw_radps=turn)
        tick_option(self.sim,cmd)
        self.row=self.sim.read()
        self.sample(stage,cmd)

    def orient_before_ingress(self,heading):
        begin=self.row.t
        while self.row.t-begin<=16.:
            err=wrap(heading-self.pose[2])
            if abs(err)<math.radians(1.5):
                if self.row.stopped:
                    return
                self.tick("upstream_heading_stop",3)
            else:
                self.tick("upstream_heading",3,turn=limit(1.6*err,.30))
        raise TimeoutError("upstream physical heading did not settle before P3")

    def ingress(self,target,*,passing=False,gain=.85):
        begin=self.row.t
        while self.row.t-begin<32.:
            x,y,a=self.pose
            dx,dy=turn2(target[0]-x,target[1]-y,-a)
            d=math.hypot(dx,dy)
            err=wrap(target[2]-a)
            if passing and d<.08:
                return
            if d<.014 and abs(err)<math.radians(1.5):
                if self.row.stopped:
                    return
                self.tick("approach_stop",5)
            else:
                speed=.22 if passing else min(.22,gain*d)
                self.tick("approach",5,forward=dx*speed/max(d,1e-12),left=dy*speed/max(d,1e-12),
                          turn=limit(1.6*err,.30))
        raise TimeoutError(f"physical approach did not meet public fixture tolerance: {self.pose}, {target}")

    def export_occupancy(self,path):
        grid=self.map
        now=self.row.t
        stamps=grid.layers[2]
        valid=np.argwhere((stamps>=now-grid.lifetime)&(stamps<=now+1e-8))
        fine={}
        for stamp,voxels in grid.occupied_history:
            if 0<=now-stamp<=grid.lifetime:
                fine.update({(int(i),int(j)):stamp for i,j in voxels})
        with gzip.open(path,"xt",compresslevel=2) as out:
            write_json(out,dict(frame="continuous wheel/IMU odometry, registered prior",t=now,
                                fine_cell_m=.004,fine_cells=[[i,j,t] for (i,j),t in fine.items()],
                                cell_m=grid.cell,lifetime_s=grid.lifetime,
                                columns=["cell_x","cell_y","latest_measurement_s"],
                                cells=[[int(q[0]+grid.origin[0]),int(q[1]+grid.origin[1]),float(stamps[tuple(q)])]
                                       for q in valid]))

    def decision(self,heading,action):
        from .actions import pivot_options
        p=dict(phase=1,heading_rad=wrap(heading-self.pose[2]),sectors=self.map.distances(self.row.t,self.pose))
        choices=pivot_options(p,self.map,self.row.t,self.pose)
        arc=math.copysign(min(abs(p["heading_rad"]),.90),p["heading_rad"])
        for candidate in choices.values():
            for trial in candidate["candidates"]:
                if not trial["authorized"]:
                    detail=self.map.sweep(self.row.t,self.pose,trial["pivot"],arc,debug=True)
                    trial.update(missing_support=detail.get("missing_support",[]),
                                 missing_hull=detail.get("missing_hull",[]),
                                 blocked_4mm_xy=detail.get("blocked_4mm_xy",[]))
        return choices,str(action),p


def compress_contacts(path):
    if not path.is_file():
        return
    copy=path.with_suffix(".csv.gz")
    with path.open("rb") as src,gzip.open(copy,"xb",compresslevel=2) as dst:
        shutil.copyfileobj(src,dst)
    with path.open("rb") as src,gzip.open(copy,"rb") as dst:
        if hashlib.file_digest(src,"sha256").digest()!=hashlib.file_digest(dst,"sha256").digest():
            raise IOError("native contact compression mismatch")
    path.unlink()


def run(args):
    root=Path(args.out).resolve()
    root.mkdir(parents=True,exist_ok=False)
    start,target,outgoing,waypoints,selected_profile=fixture(args.fixture,args.ingress)
    design=dict(seed=202,fixture=args.fixture,layout=args.layout,action=args.action,
                start=start,target=target,outgoing_rad=outgoing,domain=args.domain,
                ingress=args.ingress,selected_ingress=selected_profile,observation_stations=waypoints,
                seed_scope="registered scenario identifier; simulator launch does not explicitly seed the LiDAR noise generator",
                source="direct physical ingress with wheel/IMU-only continuous odometry; native CAD independently scored",
                cloud_format="ordered NPY arrays; original received XYZ cropped to +/-4m XY and +/-1m Z")
    source_dir=Path(__file__).resolve().parent
    design["source_sha256"]={name:hashlib.sha256((source_dir/name).read_bytes()).hexdigest()
                             for name in ("p4_smoke.py","scan.py","actions.py","onboard_pose.py","../gate_h16/units.py",
                                          "../vendor/chassis_sdk/config/chassis.rk3588.yaml")}
    report=dict(design=design)
    (root/"design.json").write_text(json.dumps(design,indent=2)+"\n")
    track=None
    wall=time.monotonic()
    try:
        from .tournament_profile import profiled_world
        surface=WingSurface()
        os.environ["GATE_LIVE_NATIVE"]="1"
        os.environ["WING_GATE_SYNC_COHORT"]="1"
        with ExitStack() as stack:
            address,contacts=stack.enter_context(profiled_world(args,root))
            sensors=Sensors()
            stack.callback(sensors.close)
            sim=stack.enter_context(Session(address))
            init=np.radians([90]*4 if args.layout=="parallel" else [-90,90,90,-90]).tolist()
            row=reset_and_claim(sim,surface,start,init,5,sensors,seat_above_skin_m=.052,
                                claim_log=root/"initial-claim.json")
            report["initial"]=dict(sim_t=row.t,angles=row.angles,stopped=row.stopped,
                                   ready=sensors.reset_proof,world_pose=row.pose)
            if not row.stopped or max(abs(a-b) for a,b in zip(row.angles,init))>math.radians(1):
                raise RuntimeError("initial wheel layout not physically reproduced")
            streams=[stack.enter_context(gzip.open(root/name,mode,compresslevel=2))
                     for name,mode in (("clouds.npy.gz","xb"),("cloud-index.jsonl.gz","xt"),
                                       ("onboard.jsonl.gz","xt"),("score-20ms.jsonl.gz","xt"),
                                       ("positive-xyz-mapxy.npy.gz","xb"))]
            native=NativeScore(contacts)
            stack.callback(native.close)
            track=Acquisition(sim,row,sensors,surface,(*streams,native),start,args.action!="collect")
            if selected_profile=="oblique":
                track.orient_before_ingress(target[2])
            for station in waypoints:
                track.ingress(station,passing=True)
            track.ingress(target,gain=.85 if selected_profile=="direct" else 1.8)
            report["arrival"]=dict(t=track.row.t,angles=track.row.angles,rpm=track.row.rpm,stopped=track.row.stopped,
                                  public_pose=track.pose,scorer_pose=track.row.pose,public_turn_rad=wrap(outgoing-track.pose[2]),
                                  generation=track.generation,clouds=track.count,aligned=track.fused)
            arrival=report["arrival"]
            arrival.update(xy_error_m=math.dist(track.row.pose[:2],target[:2]),
                           yaw_error_deg=math.degrees(abs(wrap(track.row.pose[5]-target[2]))),
                           scorer_clearance=surface.clearance(*track.row.pose[:2],track.row.pose[5],
                                                              -30,*track.row.pose[3:5]))
            arrival["fixture_in_tolerance"]=arrival["xy_error_m"]<=.03 and arrival["yaw_error_deg"]<=3.
            print("arrival",arrival,flush=True)
            if args.action!="collect" and not arrival["fixture_in_tolerance"]:
                raise RuntimeError("onboard ingress reached its target but actual fixture missed its scoring tolerance")
            if args.action!="collect":
                track.export_occupancy(root/"p4-positive-cells.json.gz")
                turn(track,outgoing,int(args.action),report)
            report["status"]="collected" if args.action=="collect" else "finished"
    except BaseException as exc:
        report.update(status="error",error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        if track is not None:
            report.update(clouds=track.count,aligned=track.fused,native_steps=track.native.steps,
                          four_wheel_steps=track.native.full,native_clearance=track.geometry.result(),
                          safety=track.safety.summary(),physical_contact=track.collision)
        if report.get("arrival"):
            from .p4_scoring import candidate_geometry
            report["scorer_candidate_geometry"]=candidate_geometry(surface,report["arrival"]["scorer_pose"],outgoing)
        report["wall_s"]=time.monotonic()-wall
        (root/"summary.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
        compress_contacts(root/"contacts.csv")
        if (root/"p4-positive-cells.json.gz").exists():
            from .p4_scoring import classify_returns
            result=classify_returns(root,surface)
            (root/"post-return-check.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")


def turn(track,heading,action,report):
    decisions=[]
    report["turn_decisions"]=decisions
    for _ in range(5):
        choices,key,public=track.decision(heading,action)
        option=choices[key]
        event=dict(begin=track.row.t,public_yaw=track.pose[2],target_error=public["heading_rad"],choices=choices,
                   requested=action,requested_pivot=option["pivot"],public_sectors_m=public["sectors"],
                   authorized=bool(option["authorized"]),active_s=0.,active_drive_ticks=0,
                   active_measured_motion_ticks=0,peak_active_wheel_rpm=0.,peak_active_gyro_rad_s=0.)
        decisions.append(event)
        if not event["authorized"]:
            report["turn_status"]="public_sweep_denied"
            return
        pivot=tuple(option["pivot"])
        start_yaw=track.pose[2]
        while track.row.t-event["begin"]<12.:
            err=wrap(heading-track.pose[2])
            if abs(err)<math.radians(3) or event["active_s"]>=3.-1e-8:
                break
            remaining_s=max(0.,3.-event["active_s"])
            arc=math.copysign(min(abs(err),.30*remaining_s),err)
            check=track.map.sweep(track.row.t,track.pose,pivot,arc)
            write_json(track.telemetry,dict(t=track.row.t,stage="turn_guard",pivot=pivot,
                       remaining_arc_rad=arc,public_evidence=check))
            if not check["observable"] or not check["authorized"]:
                check=track.map.sweep(track.row.t,track.pose,pivot,arc,debug=True)
                event.update(end=track.row.t,yaw_change_rad=wrap(track.pose[2]-start_yaw),
                             end_error_rad=err,denial=check)
                begin_stop=track.row.t
                while track.row.t-begin_stop<6.:
                    track.tick("revoked_halt",4,pivot=pivot)
                    if track.row.stopped:
                        break
                report["verified_stop_after_revocation"]=bool(track.row.stopped)
                report["turn_status"]="revoked_in_motion"
                return
            previous_t=track.row.t
            active=track.sim.control.phase=="drive" and track.sim.control.selection==(4,pivot)
            track.tick("turn",4,pivot=pivot,turn=limit(1.6*err,.30))
            if active:
                event["active_s"]+=track.row.t-previous_t
                event["active_drive_ticks"]+=1
                peak=max(map(abs,track.row.rpm))
                event["active_measured_motion_ticks"]+=int(peak>.5)
                event["peak_active_wheel_rpm"]=max(event["peak_active_wheel_rpm"],peak)
                gyro=track.sensors.gyro(track.row.t)
                if gyro is not None:
                    event["peak_active_gyro_rad_s"]=max(event["peak_active_gyro_rad_s"],abs(gyro))
        else:
            raise TimeoutError("H16 did not execute this authorized turn within its physical time bound")
        event.update(end=track.row.t,yaw_change_rad=wrap(track.pose[2]-start_yaw),
                     end_error_rad=wrap(heading-track.pose[2]))
        if abs(event["end_error_rad"])<math.radians(3):
            report["turn_status"]="heading_reached"
            for _tick in range(300):
                track.tick("completion_halt",4,pivot=pivot)
                if track.row.stopped:
                    break
            report["verified_stop_after_completion"]=bool(track.row.stopped)
            return
    report["turn_status"]="option_limit"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--domain",required=True,type=int,choices=(111,112))
    parser.add_argument("--angle",type=int,default=-30,choices=(-30,))
    parser.add_argument("--fixture",required=True,choices=("nominal","danger"))
    parser.add_argument("--layout",required=True,choices=("parallel","diagonal"))
    parser.add_argument("--ingress",choices=("direct","crossview","direct_fast","oblique","heading_conditioned"),default="direct")
    parser.add_argument("--action",choices=("collect","3","4"),default="collect")
    run(parser.parse_args())
