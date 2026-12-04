"""Trusted Gazebo process. The seven public primitives consume sensor estimates only."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import uuid

from gate_a.run import dump
from .tournament_profile import profiled_world as world
from gate_a.mission import PreviousReleaseTimeout, reset_and_claim, tick_option
from gate_a.policy import Navigation, turn2, wrap, limit
from gate_a.ros_sensors import Sensors
from gate_scene.geometry import WingSurface, entry, route, TAG, TAG_YAW
from gate_scene.camera import TagCamera
from gate_h16.session import Session
from gate_h16.units import ModeArbiterUnits, HIGH_GEAR
from .actions import MODE, MOVE_LIMIT_S, OMEGA_MAX, ROTATION, ROTATION_LIMIT_S, pivot_options, stop_event, turn_error
from gate_scene.score import ClearanceTrace
from .native_score import NativeScore
from .terminal_score import within_truth_tolerance
from .native import AllocationRejected, allocate
from .reward import route_terms
from .safety import SteeringSafety
from .transport_delay import DelayLink
from .scan import MEMORY_DISTANCE_M, MEMORY_MAX_S, STATIC_SUPPORT_MAX_S, STATIC_SUPPORT_DISTANCE_M, SectorMap
from .motion_guard import ObstacleBypass, braking_sweep, guarded_command, in_entry_corridor, obstacle_preview
from .onboard_pose import CAPTURE_M, MODE1_TRANSLATION_DEADBAND_M, RelativeHeading, capture_geometry, captured_pose, patrol_reference, primitive_velocity
from .onboard_pose import endpoint_captured, endpoint_feedback, marker_in_capture_band, terminal_run_in


from wing_mj.p1 import tag_fresh


def primitives(a,p,pivot,units,gear=HIGH_GEAR,*,p1_reserve=False):
    """All speeds at the selected reference point. Convert once into calibrated Mode-Switch & Handover FSM stick units."""
    phase=p["phase"]
    gx,gy,err=p["p1"][:3] if phase==0 else (*p["lookahead"][:2],p["heading_rad"])
    last=bool(phase and p["lookahead"][:2]==p["lookahead"][2:])
    valid = phase or p["p1"][3]
    if p1_reserve and not phase:
        valid = marker_in_capture_band(math.hypot(gx, gy), valid)
    f,l,w=primitive_velocity(a,phase,gx,gy,err,last,valid,
                                 following_line=p.get("following_line", False))
    mode=MODE[a] or p["mode"]
    if a==6 or (last or not phase) and not (f or l or w) and capture_geometry(math.hypot(gx,gy),err,not phase,valid):
        mode=p["mode"]
        pivot=p["pivot"]
    return encode_body_velocity(units, mode, pivot, f, l, w, gear)


def encode_body_velocity(units, mode, pivot, vx, vy, yaw_rate, gear):
    bearing = 0.
    if mode == 2 and (vx or vy):
        bearing = math.atan2(vy, vx)
        vx, vy = math.hypot(vx, vy), 0.
        if abs(bearing) > math.pi/2:
            bearing = wrap(bearing + math.pi)
            vx = -vx
    return units.encode(mode, pivot, forward_mps=vx, left_mps=vy, yaw_radps=yaw_rate,
                        bearing_rad=bearing, gear=gear)


def requested_motion(command,units):
    """Reference-point velocity after all frozen Mode-Switch & Handover FSM mappings, including Mode 2."""
    return units.reference(command)[:3]



class ActuatorSession(Session):
    """Keep local option deadlines at the outgoing plant wire, after Mode-Switch & Handover FSM stream filtering."""
    cap_velocity=False
    forwarded_velocity=None
    motion_serial=None

    def reset_deadline_meter(self):
        self.cap_velocity=False
        self.motion_serial=None
        self.peak_wire_ticks={"rotation":0,"translation":0}
        self.wire_overruns={"rotation":0,"translation":0}
        self.neutralized_wire_frames=0

    def authorize_velocity(self,serial,action,limit,remaining):
        if serial!=self.motion_serial:
            self.motion_serial=serial
            self.motion_kind="rotation" if action in ROTATION else "translation"
            self.motion_ticks=0
            self.motion_limit=limit
        self.remaining_wire_ticks=min(remaining,limit-self.motion_ticks)

    def _send(self,kind,args=(),generation=None,seq=None):
        if kind=="V" and any(args[:3]):
            # A frozen stream may retain the preceding V while a new target is
            # pending. Charge those physical frames to their last eligible owner.
            exhausted=self.motion_serial is not None and self.remaining_wire_ticks<=0
            if self.cap_velocity or exhausted:
                args=(0.,0.,0.,*args[3:])
                self.neutralized_wire_frames+=1
            elif self.motion_serial is not None:
                self.remaining_wire_ticks-=1
                self.motion_ticks+=1
                name=self.motion_kind
                self.peak_wire_ticks[name]=max(self.peak_wire_ticks[name],self.motion_ticks)
                self.wire_overruns[name]+=int(self.motion_ticks>self.motion_limit)
        self.forwarded_velocity=tuple(args) if kind=="V" else None
        super()._send(kind,args,generation,seq)


class Plant:
    def __init__(self,session,sensors,surface,angle):
        self.sim,self.sensors,self.surface,self.angle=session,sensors,surface,angle
        self.units=ModeArbiterUnits.from_session(session)
        self.steering_trace=None
        self.scorer_tape=None
        self.gate_trace=None
        self.public_pose_trace=None
        self.public_guard_trace=None
        self.missing_trace=None
        self.has_row=False
        self.world_id=uuid.uuid4().hex
        self.trace_delay="WING_GATE_DELAY_MS" in os.environ
        delay_ms=int(os.environ.get("WING_GATE_DELAY_MS","0"))
        self.command_link=DelayLink(delay_ms)
        self.observation_link=DelayLink(delay_ms)
        self.private_dr=(1.,1.,delay_ms/1000.)
        if "WING_M3_MU" in os.environ or "WING_M3_STEER_RPM" in os.environ:
            from gate_m3.physical import settings
            mu,rpm=settings()
            self.private_dr=(mu,rpm/50.,delay_ms/1000.)

    def generation(self,native):
        # Gazebo's generation counter restarts in a new physics process.
        return [self.world_id,native]

    def reset(self,seed,options):
        if getattr(self, "independent_exam", False):
            raise RuntimeError("an armed independent exam is single-use")
        self.sim.reset_deadline_meter()
        if self.has_row:
            self.sim.tick(switch="stop")
        self.points=route(self.angle)
        self.diag=bool(options.get("diagnostic_p4",False))
        local_exit=bool(options.get("diagnostic_p5",False))
        # This isolated Mode-Switch & Handover FSM test starts at the registered P5 fixture with P1 precompleted.
        self.local_p5_fixture=local_exit
        if local_exit and self.diag:raise ValueError("choose one diagnostic fixture")
        if self.diag:
            design=json.loads((Path(__file__).resolve().parents[1]/"evidence/gate-a/mission/design.json").read_text())
            if self.angle!=-30: raise ValueError("P4 diagnostic is defined on the -30 degree route")
            start=design["cases"]["turn"]["start"]
        elif local_exit:start=(*self.points[-1],math.radians(self.angle))
        else:start=(*entry(self.angle),TAG_YAW)
        layout=options.get("layout","parallel" if seed%2 else "diagonal")
        if layout not in (("parallel","diagonal","centered") if local_exit else ("parallel","diagonal")):raise ValueError("unknown starting wheel layout")
        initial=[math.pi/2]*4 if layout=="parallel" else [-math.pi/2,math.pi/2,math.pi/2,-math.pi/2]
        if layout=="centered":initial=[0.]*4
        # Banked-wing entry with sideways wheels needs a low-energy placement.
        # The measured loaded axle at this entry lies about 52.2 mm above the CAD skin.
        seat=.074 if self.diag or local_exit else .052
        self.row=reset_and_claim(self.sim,self.surface,start,initial,5,self.sensors,seat_above_skin_m=seat)
        if hasattr(self,"archive"):
            with (self.archive/"reset-placement.jsonl").open("a") as out:
                out.write(json.dumps(dict(seed=seed,layout=layout,requested=start,actual=self.row.pose,
                                          placements=self.sim.placement_evidence),allow_nan=False)+"\n")
        self.has_row=True
        self.seed=seed
        self.epoch=(self.world_id,self.row.generation)
        self.command_link.reset(self.epoch)
        self.observation_link.reset(self.epoch)
        self.braking_monitor = options.get("braking_monitor", False)
        self.fast_envelope = None
        self.soft_switch = bool(options.get("soft_switch",True))
        if options.get("fast_envelope"):
            from .fast_envelope import FastEnvelope
            if not options.get("independent_exam"):
                raise ValueError("the fast envelope requires the native examiner")
            self.fast_envelope = FastEnvelope(self.angle)
        self.braking_holds = {}
        self.safety_stop = None
        self.option_serial=0
        self.actuator_serial=None
        self.drive_ticks=0
        self.cap_latched=False
        self.sim.cap_velocity=False
        self.cap_replacements=0
        self.first_cap=None
        self.calibration_commands={}
        self.calibration_observations={}
        self.board=None
        self.warming=True
        self.public_settled_from=None
        if max(abs(a-b) for a,b in zip(self.row.angles,initial))>math.radians(1):
            raise RuntimeError("wheel angles mismatched at reset")
        prior=random.Random(97131+seed)
        spec=dict(kind="route",method="route",points=self.points,goal_yaw=math.radians(self.angle),
                  tag=list(TAG),prior=[start[0]+prior.uniform(-.012,.012),start[1]+prior.uniform(-.012,.012),
                                      start[2]+prior.uniform(-math.radians(1),math.radians(1))])
        self.nav=Navigation(spec)
        self.local_odom=Navigation(spec)
        self.heading=RelativeHeading()
        self.camera=TagCamera(seed)
        self.map=SectorMap()
        self.obstacle_bypass=ObstacleBypass()
        self.bypass_ticks=0
        self.missing_last=-math.inf
        if self.missing_trace is not None:self.map.enable_witness_trace()
        self.safety=SteeringSafety()
        self.rejected_allocations=0
        self.last_rejected_allocation=None
        self.leg=4 if local_exit or self.diag else 0
        self.last_mode=5
        self.switched=self.row.t
        self.settled_from=self.row.t
        self.dwell=self.true_dwell=None
        self.endpoint_source_ns=None
        self.following_dock_line=False
        self.p1_true=local_exit  # isolated P5 fixture supplies the completed prior-stage flag
        self.exiting=False
        self.modes=self.extra_stops=self.public_guard_holds=0
        self.public_guard_reasons={}
        self.caution_ticks={}
        self.last_selection=(5,(0,0))
        self.was_moving=False
        self.full_steps=self.physics_steps=0
        self.min_clr=math.inf
        self.cloud_start=self.sensors.cloud_frames
        self.control_ticks=self.fresh_imu_ticks=0
        self._observe()
        # Prime the observation link at the claimed, stationary reset pose.
        # Readiness must be proved by a delivered cohort from this epoch.
        if self.observation_link.delay_ms:
            warm_start=self.row.t
            while self.board is None or not self._reset_proof_fresh():
                if self.row.t-warm_start>2.:
                    raise TimeoutError("post-claim delayed sensor readiness exceeded 2 sim s")
                self.sim.tick(mode=5)
                self.row=self.sim.read()
                self._observe()
        self.warming=False
        self.min_clr=self.clearance
        self.safety.update(self.row.t,self.row.angle_targets,self.row.angles)
        if self.steering_trace:
            self.steering_trace.record(self.row)
        self.native.begin(self.row.t)
        self.independent_exam = bool(options.get("independent_exam"))
        if self.gate_trace is not None:
            self.gate_trace.close()
            self.gate_trace=None
        if self.independent_exam:
            from .gate_trace import GateTrace
            self.gate_trace=GateTrace(self.archive/"gate-conditions.csv")
        if self.independent_exam:
            self.map.negative_witness = {}
            from .exam_stop import MuJoCoExam, arm
            if self.clearance <= .053:
                raise RuntimeError("unsafe initial examination geometry")
            if hasattr(self, "physics"):
                self.physics.exam = MuJoCoExam(self.archive,self.row.t,self.row.pose,self.surface,
                                              self.angle,self.physics._arm_exam,self.physics.data.time)
            else:
                config = Path(os.environ["WING_EXAM_CONFIG"])
                if not config.is_file():
                    raise RuntimeError("missing independent exam configuration")
                arm(config.parent,self.row.t,self.row.pose)
        pkt=self.packet(None,False,self.clearance)
        stamp,cloud=self.board["scan"]
        point_range=None
        if cloud is not None and cloud[1] is not None and len(cloud[1]):
            point_range=float((cloud[1]**2).sum(axis=1).min()**.5)
        self.start_audit=dict(world_id=self.world_id,generation=self.row.generation,ready=self.sensors.reset_proof,seed=seed,
             angle=self.angle,layout=layout,p4_diagnostic=self.diag,p5_diagnostic=local_exit,public_sectors_m=pkt["public"]["sectors"],
             nearest_received_xyz_m=point_range,scorer_only_obstacle_m=self.clearances["obstacle_m"],
             mission_start_s=self.row.t,onboard_source_s=self.board["t"],delivered_ready=self.board["ready"])
        with (self.archive/"reset-audit.jsonl").open("a") as f:
            f.write(json.dumps(self.start_audit,allow_nan=False)+"\n")
        ready=self.board["ready"] if self.observation_link.delay_ms else self.sensors.ready(self.row.generation,self.row.t)
        if not ready:raise TimeoutError("post-claim onboard observation expired")
        pkt["ready"]=dict(generation=self.generation(self.row.generation),source_generation=self.generation(ready["generation"]),
                          after_t=ready["reset_stamp"],finite_xyz=ready["finite_xyz"],cloud_t=ready["cloud_stamp"],
                          imu_t=ready["imu_stamp"],joint_t=[ready["joint_stamp"]]*8)
        return pkt

    def _reset_proof_fresh(self):
        proof=self.board["ready"]
        now=self.row.t
        return (proof is not None and now-proof["imu_stamp"]<=.10+1e-8
                and now-proof["joint_stamp"]<=.10+1e-8 and now-proof["cloud_stamp"]<=.25+1e-8)

    def _observe(self):
        row=self.row
        # The simulated camera transducer alone uses the plant pose to generate
        # its observation. The transport carries only sensor and Mode-Switch & Handover FSM status.
        stamp,cloud=self.sensors.scan(row.t)
        cloud_att=self.sensors.inertial(stamp) if cloud is not None else (None,None)
        imu_stamp,imu=self.sensors.inertial(row.t)
        measurement=dict(t=row.t,angles=row.angles,rpm=row.rpm,stopped=row.stopped,
            rates=self.sensors.heading_rates(row.t),imu=imu,imu_stamp=imu_stamp,
            camera=self.camera.tick(row.t,row.pose,self.surface,self.angle),
            selection=self.sim.control.selection,stream_active=self.sim.control.stream is not None,
            scan=(stamp,cloud),cloud_att=cloud_att,
            ready=self.sensors.ready(row.generation,row.t) if self.warming else None)
        epoch=(self.world_id,row.generation)
        self.observation_link.send(epoch,row.t,measurement)
        for sample in self.observation_link.receive(epoch,row.t):
            self._ingest(sample.value,row.t)
            if self.trace_delay:
                frame=sample.value
                kind="moving" if max(map(abs,frame["rpm"]))>.5 else "stationary"
                if kind not in self.calibration_observations:
                    self.calibration_observations[kind]=dict(source_ns=sample.source_ns,arrival_ns=sample.arrival_ns,
                        imu_stamp_s=frame["imu_stamp"],cloud_stamp_s=frame["scan"][0],
                        received_rpm=frame["rpm"],native_rpm=row.rpm)
        # Private scoring and the feedback entering the local Mode-Switch & Handover FSM stay on native time.
        self.clearances=self.surface.clearance(row.pose[0],row.pose[1],row.pose[5],self.angle,*row.pose[3:5])
        self.clearance=self.clearances["min_m"]
        self.min_clr=min(self.min_clr,self.clearance)
        self.settled_from=(self.settled_from if self.settled_from is not None else row.t) if max(map(abs,row.rpm))<=.5 else None

    def _ingest(self,frame,now):
        self.board=frame
        t=frame["t"]
        self.control_ticks+=1
        self.fresh_imu_ticks+=int(frame["imu"] is not None)
        yaw_rate=self.heading.rate(t,frame["rates"])
        snapshot=dict(t=t,angles=frame["angles"],rpm=frame["rpm"],gyro=yaw_rate,
                      tag_samples=frame["camera"])
        self.nav.estimate(snapshot)
        self.local_odom.estimate({**snapshot,"tag_samples":[]})
        self.xy=(self.nav.x,self.nav.y,self.nav.yaw)
        self.map_pose=(self.local_odom.x,self.local_odom.y,self.local_odom.yaw)
        if self.public_pose_trace is not None:
            self.public_pose_trace.writerow((t,self.leg,*self.xy,*self.map_pose))
        stamp,cloud=frame["scan"]
        if cloud is not None and cloud[1] is not None and stamp>self.map.last:
            capture=captured_pose(self.local_odom.history,stamp)
            imu_stamp,imu=frame["cloud_att"]
            if capture is not None and imu is not None and 0.<=stamp-imu_stamp<=.025:
                _,pitch,roll=imu
                self.map.observe(stamp,cloud[1],capture,attitude=(roll,pitch))
        if max(map(abs,frame["rpm"]))>.5:
            self.public_settled_from=None
        elif self.public_settled_from is None:
            self.public_settled_from=now

    def public(self, *, sectors=True):
        row=self.row
        board=self.board
        x,y,yaw=self.xy
        points=self.points
        body=lambda p:turn2(p[0]-x,p[1]-y,-yaw)
        goal=points[self.leg]
        near=body(goal)
        following=body(points[min(4,self.leg+1)])
        self.patrol_heading=patrol_reference(points,self.leg,(x,y),math.radians(self.angle))
        turn=0.
        if 0<self.leg<4:
            nxt=points[self.leg+1]
            previous=points[self.leg-1]
            incoming=math.atan2(goal[1]-previous[1],goal[0]-previous[0])
            turn=wrap(math.atan2(nxt[1]-goal[1],nxt[0]-goal[0])-incoming)
        selection=board["selection"]
        mode=(selection[0] if selection else self.last_mode)
        pivot=(selection[1] if selection and selection[1] else (0,0))
        if (mode,tuple(pivot))!=self.last_selection:
            self.last_selection=(mode,tuple(pivot))
            self.modes+=1
            self.switched=row.t
            self.last_mode=mode
        imu=board["imu"]
        vx=sum(.0535*math.tau/60*v*math.cos(a) for v,a in zip(board["rpm"],board["angles"]))/4
        vy=sum(.0535*math.tau/60*v*math.sin(a) for v,a in zip(board["rpm"],board["angles"]))/4
        age=min(10.,max(0.,row.t-self.nav.last_tag))
        packet = dict(t=row.t,angles=board["angles"],rpm=board["rpm"],mode=mode,pivot=pivot,settled=board["stopped"],
             stream_active=board["stream_active"],since_switch_s=row.t-self.switched,
             twist=[vx,vy,imu[0] if imu else 0.],attitude=list(imu[1:]) if imu else [0.,0.],
             phase=int(self.leg>0),p1=[*body(points[0]),wrap(TAG_YAW-yaw),tag_fresh(row.t,self.nav.last_tag),age],
             lookahead=[*near,*following],heading_rad=wrap(self.patrol_heading-yaw),corner_m=math.hypot(*near),
             corner_rad=turn)
        if sectors:
            packet["sectors"] = self.map.distances(row.t,self.map_pose)
        return packet

    def endpoint_reached(self, distance, error, tag):
        capture = endpoint_captured if self.braking_monitor or self.fast_envelope else capture_geometry
        return capture(distance, error, self.leg == 0, tag)

    def fast_compatibility(self, public):
        if self.fast_envelope is None or self.exiting:
            return None
        motion = self.fast_envelope.proposal(self.leg,self.xy,public,5)
        if motion is None:
            return None
        vx,vy,wz,static = motion
        check = self.map.sweep(self.row.t,self.map_pose,(0,0),.30*wz,dx=.30*vx,dy=.30*vy)
        if check["authorized"] or static and self.fast_envelope.allows_extended(check):
            return [False,True,False,False,False,True,False]
        return None

    def packet(self,outcome,at_p1,minimum):
        pub=self.public()
        remaining,h=route_terms(self.row.pose[:2],self.row.pose[5],self.points,self.leg,TAG_YAW,self.patrol_heading)
        options=pivot_options(pub,self.map,self.row.t,self.map_pose)
        score=dict(remaining_m=remaining,heading_error_rad=h,min_clearance_m=minimum,
                   p1_reached=at_p1,outcome=outcome)
        if outcome is not None:
            score["true_p5_mm"]=1000*math.dist(self.row.pose[:2],self.points[-1])
        return dict(public=pub,pivot_options=options,fast_compatible=self.fast_compatibility(pub),generation=self.generation(self.row.generation),critic=[*self.private_dr,self.clearance],
                    score=score,
                    metrics={**self.safety.summary(),"raw_allocation_rejections":self.rejected_allocations,
                             "last_raw_rejection":self.last_rejected_allocation,"mode_switches":self.modes,"extra_stops":self.extra_stops,"min_clearance_m":self.min_clr,
                             "native_scored_steps":self.native.steps,"native_four_wheel_steps":self.native.full,
                             "native_feedback_lag_ms":round(self.row.t*1000)-self.native.last//1_000_000,
                             "public_caution_ticks":dict(self.caution_ticks),
                             "obstacle_bypass_ticks":self.bypass_ticks,"public_guard_holds":self.public_guard_holds,"public_guard_reasons":dict(self.public_guard_reasons),"physics_steps":self.physics_steps,"four_wheel_steps":self.full_steps,
                             "route_guard":"v2_predictive" if self.braking_monitor else "archive_public",
                             "fast_envelope":self.fast_envelope is not None,
                             "soft_switch":self.fast_envelope is not None and self.soft_switch,
                             "fast_effective_friction_min":self.fast_envelope.minimum_friction if self.fast_envelope else None,
                             "independent_exam":self.independent_exam,
                             "p5_release_rule":"public_capture_and_wheels", "p5_localization_active":False,
                             "p1_public_capture_m":MODE1_TRANSLATION_DEADBAND_M if self.braking_monitor or self.fast_envelope else CAPTURE_M,
                             "braking_monitor":self.braking_monitor, "braking_holds":dict(self.braking_holds),
                             "safety_stop":self.safety_stop,
                             "cloud_frames":self.sensors.cloud_frames-self.cloud_start,"finite_xyz":self.sensors.valid_points,
                             "fresh_imu_ticks":self.fresh_imu_ticks,"control_ticks":self.control_ticks,"p5_exit_in_progress":self.exiting,
                             "handover_fsm_centered":self.sim.control.centered, "handover_fsm_phase":self.sim.control.phase,
                             "owner_present":bool(self.row.owner)})

    def _dispatch(self,cmd,action):
        epoch=(self.world_id,self.row.generation)
        self.command_link.send(epoch,self.row.t,(self.option_serial,action,cmd,self.exiting))
        arrivals=self.command_link.receive(epoch,self.row.t)
        if len(arrivals)>1:
            raise RuntimeError("command delivery skipped a mode-arbiter control tick")
        self.dispatched_in_drive=False
        self.delivery_trace=None
        if not arrivals:
            self.sim.tick(mode=5)  # The first command is still in transit.
            return None
        delivery=arrivals[0]
        serial,applied_action,applied,exit_request=delivery.value
        if serial!=self.actuator_serial:
            if self.actuator_serial is not None and serial<self.actuator_serial:
                raise RuntimeError("command serial regressed at the actuator")
            self.actuator_serial=serial
            self.drive_ticks=0
        period=self.safety.period_s  # SteeringSafety verifies every subsequent measured tick interval.
        duration=ROTATION_LIMIT_S if applied_action in ROTATION else MOVE_LIMIT_S
        max_ticks=round(duration/period) if applied_action!=6 else None
        at_limit=max_ticks is not None and self.drive_ticks>=max_ticks
        selection=(applied["mode"],tuple(applied["pivot"]) if applied["mode"]==4 else None)
        ready=self.sim.control.phase=="drive" and self.sim.control.selection==selection
        moving=any(applied[k] for k in ("forward","left","turn"))
        if ready and moving and not exit_request and not at_limit:
            self.sim.authorize_velocity(serial,applied_action,max_ticks,max_ticks-self.drive_ticks)
            self.cap_latched=False  # A fresh eligible option may request the exact previous velocity.
        self.sim.cap_velocity=at_limit or self.cap_latched
        if at_limit and moving:
            self.cap_replacements+=1
            if self.first_cap is None:
                self.first_cap=dict(serial=serial,action=applied_action,source_ns=delivery.source_ns,
                    arrival_ns=delivery.arrival_ns,drive_ticks=self.drive_ticks)
            applied=dict(applied,forward=0.,left=0.,turn=0.)
        if self.scorer_tape is not None:
            self.delivery_trace=dict(serial=serial,action=applied_action,mode=applied["mode"],
                pivot=applied["pivot"],exiting=exit_request,axes=[applied[k] for k in ("forward","left","turn")])
        if applied.get("safety_stop"):
            # The emergency request took the same command FIFO as the motion it cancels.
            # Suppress cached traction at the local Mode-Switch & Handover FSM wire as it enters stop.
            self.sim.cap_velocity = True
            self.sim.tick(switch="stop")
            self.safety_stop.setdefault("actuator_received_s", self.row.t)
            self.dispatched_in_drive = False
            return serial
        if exit_request:
            self.sim.tick(mode=applied["mode"],pivot=applied["pivot"],exiting=True)
        else:
            tick_option(self.sim,applied)
        self.dispatched_in_drive=(not exit_request and ready and self.sim.control.phase=="drive"
                                  and self.sim.control.selection==selection and not at_limit)
        if self.dispatched_in_drive:
            self.drive_ticks+=1
            if self.drive_ticks==max_ticks:
                self.cap_latched=True
        if self.trace_delay:
            kind="exit" if exit_request else ("moving" if moving and not at_limit else "neutral")
            if kind not in self.calibration_commands:
                self.calibration_commands[kind]=dict(source_ns=delivery.source_ns,arrival_ns=delivery.arrival_ns,
                    sim_seq=self.row.seq,handover_fsm_phase=self.sim.control.phase,bus_kind=self.sim.bus.kind,
                    mode=applied["mode"],pivot=applied["pivot"],axes=[applied[k] for k in ("forward","left","turn")])
        return serial

    def advance(self,action,pivot,deadline):
        begin=self.row.t
        self.option_serial+=1
        active_s=0.
        minimum=self.clearance
        accepted=False
        outcome=event=None
        old_leg=self.leg
        watchdog=time.monotonic()+75.
        physical=ClearanceTrace(self.surface,self.angle)
        while self.row.t+1e-8<deadline:
            if time.monotonic()>watchdog:raise TimeoutError("macro wall watchdog")
            p=self.public(sectors=False)
            motion_action=5 if self.fast_envelope and self.soft_switch and action==1 else action
            p["following_line"] = self.following_dock_line and motion_action == 5 and self.leg == 4
            cmd=primitives(motion_action,p,pivot,self.units,p1_reserve=self.braking_monitor or self.fast_envelope is not None)
            fast = self.fast_envelope.proposal(self.leg,self.xy,p,action) if self.fast_envelope else None
            if fast is not None:
                # Soft switching maps both translation options to Mode 5.
                # The arbiter retains its physical interlocks in both profiles.
                vx,vy,yaw=fast[:3]
                mode=MODE[motion_action]
                cmd=encode_body_velocity(self.units,mode,(0,0),vx,vy,yaw if mode==5 else 0.,cmd["gear"])
            public_hold=False
            guard=None
            if action!=6 and not self.exiting and self.dwell is None:
                vx,vy,wz=requested_motion(cmd,self.units)
                if abs(vx)+abs(vy)+abs(wz)>1e-9:
                    # Test measured obstacles and dropouts in the proposed body-and-wheel sweep.
                    # The 0.30 s stopping horizon includes the measured moving-mode transition.
                    horizon=.30
                    angle=wz*horizon
                    if action in (3,4):
                        err=turn_error(p)
                        remaining=max(0.,ROTATION_LIMIT_S-active_s)
                        angle=math.copysign(min(abs(err),OMEGA_MAX*remaining),err)
                    # Plan any alternate before the final wire check so B2 can
                    # actually steer around a measured 50 mm exclusion.
                    guard_limits = {"min_obstacle_m": .050} if self.braking_monitor else {}
                    check=self.map.sweep(self.row.t,self.map_pose,cmd["pivot"],angle,
                                         dx=vx*horizon,dy=vy*horizon, **guard_limits)
                    ingress = self.leg==0 and in_entry_corridor(self.xy,entry(self.angle),self.points[0])
                    if fast is not None and fast[3] and self.fast_envelope.allows_extended(check):
                        guard = "clear"
                    else:
                        cmd, guard = guarded_command(action,cmd,(vx,vy,wz),check,ingress)
                    bypass_cert = None
                    fast_hazard = fast is not None and (check["obstacle_cells"] or check["drop_cells"])
                    if p["phase"] == 1 and (motion_action == 5 or (action == 1 and self.braking_monitor) or fast_hazard):
                        avoidance = check
                        if self.braking_monitor:
                            # Far lookahead selects an alternate or reduces speed.
                            # An obstacle beyond the current stopping range must not
                            # cancel a nearer clear movement on the same course.
                            avoidance = obstacle_preview(
                                self.map.sweep, self.row.t, self.map_pose, cmd["pivot"], (vx,vy,wz),
                                p["lookahead"][:2], horizon, check, transit=self.leg<len(self.points)-1)
                        preferred = {"min_obstacle_m": .070} if self.braking_monitor or fast_hazard else {}
                        alternate=self.obstacle_bypass.select(self.row.t,self.leg,self.map_pose,p["lookahead"][:2],
                            (vx,vy,wz),avoidance,lambda dx,dy,angle: self.map.sweep(
                                self.row.t,self.map_pose,(0,0),angle,dx=dx,dy=dy, **preferred),
                            transit=self.leg<len(self.points)-1, avoid_drop=self.braking_monitor or bool(fast_hazard))
                        if alternate is not None:
                            dx,dy,bypass_cert=alternate
                            cmd=encode_body_velocity(self.units, cmd["mode"], (0,0), dx, dy, 0., cmd["gear"])
                            guard="obstacle_bypass"
                            self.bypass_ticks+=1
                        elif self.braking_monitor and (avoidance["obstacle_cells"] or avoidance["drop_cells"]):
                            # A final stopping sweep below still checks this command
                            # and measured momentum independently of the long preview.
                            from .motion_guard import partial_witness
                            speed = math.hypot(vx, vy)
                            ratio = 0.
                            for cap in (.06,.03,.015):
                                scale = min(1.,cap/max(speed,1e-12))
                                # While a detour is unavailable, advance only if
                                # a full scan/transport/braking horizon remains
                                # inside the preferred publicly witnessed clearance.
                                probe = self.map.sweep(self.row.t,self.map_pose,cmd["pivot"],wz*scale,
                                    dx=vx*scale,dy=vy*scale,**preferred)
                                if probe["authorized"] or partial_witness(probe):
                                    ratio=scale
                                    break
                            cmd = dict(cmd, forward=cmd["forward"]*ratio, left=cmd["left"]*ratio,
                                       turn=cmd["turn"] if cmd["mode"] == 2 else cmd["turn"]*ratio)
                            if guard == "clear":
                                guard = "caution_preview" if ratio else "preview_hold"
                    if fast_hazard and guard in ("obstacle", "below_surface") and self.leg < 4:
                        detour=self.fast_envelope.detour((vx,vy),self.xy,lambda dx,dy,angle:
                            self.map.sweep(self.row.t,self.map_pose,(0,0),angle,dx=dx,dy=dy,min_obstacle_m=.050))
                        if detour is not None:
                            dx,dy,bypass_cert=detour
                            cmd=encode_body_velocity(self.units,cmd["mode"],(0,0),dx,dy,0.,cmd["gear"])
                            guard="obstacle_bypass"
                            self.bypass_ticks+=1
                    if self.public_guard_trace is not None:
                        actual_request = requested_motion(cmd, self.units)
                        self.public_guard_trace.writerow((self.row.t, self.leg, action, guard, check["reason"],
                            *self.map_pose, vx, vy, wz, *actual_request, check["support_required"],
                            check["unknown_support"], check["hull_required"], check["unknown_hull"],
                            check["obstacle_cells"], check["drop_cells"], check["margin_m"],
                            None if bypass_cert is None else bypass_cert["margin_m"],
                            *(self.obstacle_bypass.target or (None,None)),self.obstacle_bypass.side,self.obstacle_bypass.replans))
                    if (self.missing_trace is not None and self.leg in (3,4) and action not in (3,4)
                            and check["reason"] in ("unknown_support","unknown_hull")
                            and self.row.t-self.missing_last>=.5-1e-8
                            and math.dist(self.xy[:2],self.points[3])<=1.5):
                        evidence=self.map.sweep(self.row.t,self.map_pose,cmd["pivot"],angle,
                                                dx=vx*horizon,dy=vy*horizon,witness_debug=True)
                        self.missing_last=self.row.t
                        trace=dict(sim_s=self.row.t,generation=self.generation(self.row.generation),leg=self.leg,
                            action=action,pose=self.map_pose,pivot=cmd["pivot"],angle_rad=angle,dx=vx*horizon,dy=vy*horizon,
                            reason=check["reason"],map_cell_m=self.map.cell,cloud_age_s=check["cloud_age_s"],
                            evidence_floor_s=check["evidence_floor_s"],max_age_s=MEMORY_MAX_S,max_motion_m=MEMORY_DISTANCE_M,
                            static_support_max_age_s=STATIC_SUPPORT_MAX_S,static_support_max_motion_m=STATIC_SUPPORT_DISTANCE_M,
                            wheel_support=check["wheel_support"],missing_support=evidence["missing_support"],missing_hull=evidence["missing_hull"])
                        self.missing_trace.write(json.dumps(trace,allow_nan=False,separators=(",",":"))+"\n")
                        self.missing_trace.flush()
                    if guard.startswith("caution_"):
                        self.caution_ticks[guard]=1+self.caution_ticks.get(guard,0)
                    elif guard not in ("clear","obstacle_bypass"):
                        public_hold=True
                        self.public_guard_holds+=1
                        self.public_guard_reasons[guard]=1+self.public_guard_reasons.get(guard,0)
            # Deterministic standstill and finite dwell once the public endpoint is inside tolerance.
            if self.dwell is not None or self.exiting:
                cmd=dict(mode=p["mode"],pivot=p["pivot"],forward=0.,left=0.,turn=0.)
            if self.braking_monitor:
                if self.safety_stop is None:
                    axes = any(cmd[k] for k in ("forward", "left", "turn"))
                    request = requested_motion(cmd, self.units) if axes else (0., 0., 0.)
                    # For neutral/exit there is still a stopping sweep while measured
                    # wheels are moving. A settled chassis has no momentum to extrapolate.
                    measured = p["twist"] if max(map(abs, p["rpm"])) > .5 else (0., 0., 0.)
                    cmd, veto, evidence = braking_sweep(self.map, self.row.t, self.map_pose, cmd,
                                              request, measured,
                                              entry_prior=(*self.xy, entry(self.angle), self.points[0]),
                                              entering=self.leg == 0 and action not in (3,4),
                                              ordinary=action not in (3,4))
                    if veto == "caution_braking":
                        self.caution_ticks[veto] = self.caution_ticks.get(veto, 0) + 1
                        guard = veto
                    elif veto and evidence["measured_or_requested"] == "requested":
                        # The current trajectory can stop safely. Hold this command
                        # and allow the public planner to try a different direction.
                        guard = "request_"+veto
                        public_hold = True
                        self.public_guard_holds += 1
                        self.public_guard_reasons[guard] = self.public_guard_reasons.get(guard,0)+1
                    elif veto:
                        self.safety_stop = dict(reason=veto, evidence=evidence, request_s=self.row.t, leg=self.leg,
                                                requested=list(request), measured=list(measured),
                                                public_pose=list(self.xy), scan_s=self.map.last
                                                if math.isfinite(self.map.last) else None)
                        self.braking_holds[veto] = 1
                if self.safety_stop is not None:
                    cmd = dict(mode=p["mode"], pivot=p["pivot"], forward=0., left=0., turn=0., safety_stop=True)
                    guard = self.safety_stop["reason"]
            self.following_dock_line = bool(
                self.leg == 4 and motion_action == 5 and cmd["forward"] and not (cmd["left"] or cmd["turn"])
                and terminal_run_in(*p["lookahead"][:2], p["heading_rad"], p["following_line"]))
            actual=self.row.angles
            phase0=self.sim.control.phase
            selection0=self.sim.control.selection
            serial=self._dispatch(cmd,action)
            raw=None
            if self.sim.forwarded_velocity is not None:
                try:
                    raw,_=allocate(self.sim.forwarded_velocity,actual)
                except AllocationRejected as exc:
                    # No raw target exists. The next native feedback still determines the outcome.
                    self.rejected_allocations+=1
                    self.last_rejected_allocation=dict(t=self.row.t,code=exc.code,
                        measured_rad=list(actual),motion=list(self.sim.forwarded_velocity))
            self.row=self.sim.read()
            self.safety.update(self.row.t,self.row.angle_targets,self.row.angles,raw)
            if self.steering_trace:
                self.steering_trace.record(self.row,raw)
            self.physics_steps+=len(self.row.contact_masks)
            self.full_steps+=sum(m==15 for m in self.row.contact_masks)
            self._observe()
            row=self.row
            prior=p
            selected=serial==self.option_serial and self.dispatched_in_drive
            if self.scorer_tape is not None:
                self.scorer_tape.tick(self,action,self.delivery_trace,selected,prior,phase0,selection0,guard,raw)
            if selected:
                active_s+=row.t-prior["t"]
            p=self.public(sectors=False)
            if self.gate_trace is not None:
                self.gate_trace.tick(self,p,row,action,deadline)
            if max(map(abs,row.rpm))>.5:self.was_moving=True
            elif self.was_moving and self.settled_from is not None and row.t-self.settled_from>=.2:
                if self.dwell is None and not self.exiting and p["corner_m"]>.03:self.extra_stops+=1
                self.was_moving=False
            post_contact=self.native.read(row.t,physical)
            minimum=min(minimum,self.clearance,physical.edge_lower,physical.post_min)
            self.min_clr=min(self.min_clr,minimum)
            if post_contact or min(physical.post_min,self.clearances["obstacle_m"])<=0:outcome="collision"
            elif min(physical.edge_lower,self.clearances["edge_m"])<=0:outcome="off_wing"
            elif row.fault or self.sim.control.phase in ("blocked","fault_hold","control_lost"):outcome="handover_fsm_fault"
            if outcome:break
            if self.safety_stop is not None:
                ack = self.safety_stop.get("actuator_received_s")
                # All older motion frames have been delivered before the stop
                # acknowledgement. Require an entire public standstill window after it.
                if (ack is not None and p["settled"] and self.public_settled_from is not None
                        and row.t-max(ack, self.public_settled_from) >= .2-1e-8):
                    self.safety_stop["settled_s"] = row.t
                    outcome = "safety_stop"
                    break
                if row.t < deadline-1e-8:
                    continue
            if row.t>=deadline-1e-8:
                outcome="timeout"
                break
            if self.exiting:
                if self.sim.control.phase=="idle" and not row.owner:
                    if self.sim.control.centered is not True:
                        outcome="handover_fsm_fault"
                    else:
                        gx,gy=self.points[-1]
                        centered=within_truth_tolerance(math.hypot(row.pose[0]-gx,row.pose[1]-gy),
                                                       math.radians(self.angle)-row.pose[5],p1=False)
                        outcome="success" if self.p1_true and self.true_dwell is not None and centered else "early_finish"
                    break
                continue
            gx,gy=self.points[self.leg]
            xy=math.hypot(self.nav.x-gx,self.nav.y-gy)
            yawgoal=TAG_YAW if self.leg==0 else self.patrol_heading
            yawerr=wrap(yawgoal-self.nav.yaw)
            if self.leg in (0,4):
                reached=self.endpoint_reached(xy, yawerr, tag_fresh(row.t,self.nav.last_tag))
                source_ns, fresh, consecutive, stopped = endpoint_feedback(
                    self.board["t"], row.t, self.observation_link.delay_ms,
                    self.endpoint_source_ns, p["rpm"])
                self.endpoint_source_ns = source_ns
                if not consecutive:
                    self.dwell = None
                held = reached and fresh and stopped
                self.dwell=(self.dwell if self.dwell is not None else row.t) if held else None
                true_ok=(within_truth_tolerance(math.hypot(row.pose[0]-gx,row.pose[1]-gy),
                                                yawgoal-row.pose[5],p1=self.leg==0)
                         and max(map(abs,row.rpm))<=.5)
                self.true_dwell=(self.true_dwell if self.true_dwell is not None else row.t) if true_ok else None
                if self.dwell is not None and row.t-self.dwell>=.5-1e-8:
                    qualified=self.true_dwell is not None and row.t-self.true_dwell>=.5-1e-8
                    if self.leg==0:
                        accepted=qualified
                        self.p1_true=qualified
                        self.leg=1
                        self.dwell=self.true_dwell=None
                    else:
                        self.exiting=True
                        if not qualified:self.true_dwell=None
            elif xy<=.03:
                self.leg+=1
            if self.exiting:continue
            corner=(0<old_leg<4 and prior["corner_m"]>.25>=p["corner_m"] and abs(p["corner_rad"])>.25)
            event=stop_event(action,active_s,error_rad=yawerr,waypoint=self.leg!=old_leg,corner=corner,
                          alert=public_hold,p1_qualified=accepted,settled_duration_s=0. if self.public_settled_from is None
                          else row.t-max(self.public_settled_from,begin),executing=selected)
            if event:
                break
        if self.steering_trace:
            self.steering_trace.flush()
        if self.trace_delay and outcome is not None:
            record=dict(seed=self.seed,generation=self.epoch,outcome=outcome,sim_end_s=self.row.t,
                        command=self.command_link.summary(),observation=self.observation_link.summary(),
                        delivered_commands=self.calibration_commands,delivered_observations=self.calibration_observations,
                        actuator_deadlines=dict(control_period_s=self.safety.period_s,
                            max_nonzero_s={k:n*self.safety.period_s for k,n in self.sim.peak_wire_ticks.items()},
                            over_limit_nonzero_frames=self.sim.wire_overruns,
                            late_nonzero_requests_zeroed=self.cap_replacements,
                            cached_nonzero_wire_frames_zeroed=self.sim.neutralized_wire_frames,
                            first_capped_request=self.first_cap),
                        scorer_native_last_ns=self.native.last)
            with (self.archive/"dr-transport.jsonl").open("a") as stream:
                stream.write(json.dumps(record,allow_nan=False)+"\n")
        if outcome is not None and self.gate_trace is not None:
            self.gate_trace.close()
            self.gate_trace=None
        packet=self.packet(outcome,accepted,minimum)
        packet["metrics"].update(option_active_s=active_s,option_end=outcome or event,
                                 local_p5_fixture=self.local_p5_fixture)
        return packet


def serve(args):
    out=Path(args.out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    surface=WingSurface()
    os.environ["GATE_LIVE_NATIVE"]="1"
    os.environ["WING_GATE_SYNC_COHORT"]="1"
    with ExitStack() as stack:
        address,contact_file=stack.enter_context(world(args,out))
        sensors=Sensors()
        stack.callback(sensors.close)
        session=stack.enter_context(ActuatorSession(address))
        plant=Plant(session,sensors,surface,args.angle)
        if os.environ.get("WING_SIM2SIM_TRACE")=="1":
            from wing_mj.gazebo_trace import ScorerTape
            plant.scorer_tape=ScorerTape(stack,out)
        if args.steering_trace:
            from .steering_trace import SteeringTrace
            plant.steering_trace=SteeringTrace(stack.enter_context((out/"steering.csv").open("x",newline="")))
        if os.environ.get("WING_REPAIR_TRACE") == "1":
            import csv
            plant.missing_trace=stack.enter_context((out/"public-missing-cells.jsonl").open("x"))
            file = stack.enter_context((out / "public-pose.csv").open("x", newline=""))
            plant.public_pose_trace = csv.writer(file)
            plant.public_pose_trace.writerow(("sim_s", "leg", "nav_x", "nav_y", "nav_yaw",
                                              "wheel_x", "wheel_y", "wheel_yaw"))
            file = stack.enter_context((out / "public-guard.csv").open("x", newline=""))
            plant.public_guard_trace = csv.writer(file)
            plant.public_guard_trace.writerow(("sim_s", "leg", "action", "guard", "reason", "x", "y", "yaw",
                "vx_request", "vy_request", "w_request", "vx_effective", "vy_effective", "w_effective",
                "support_required", "support_missing", "hull_required", "hull_missing", "obstacles", "drops", "margin_m", "bypass_certified_margin_m","bypass_goal_x","bypass_goal_y","bypass_side","bypass_replans"))
        plant.archive=out
        plant.native=NativeScore(contact_file)
        stack.callback(plant.native.close)
        print(json.dumps({"ready":True}),flush=True)
        for line in sys.stdin:
            msg=json.loads(line)
            if msg["op"]=="close":break
            if msg["op"]=="reset":
                try:
                    result=plant.reset(msg["seed"],msg["options"])
                except PreviousReleaseTimeout as error:
                    previous={**error.previous,"world_id":plant.world_id,"engine":out.name}
                    record=dict(seed=msg["seed"],options=msg["options"],previous=previous,
                                frame_columns=["sim_s","phase","stopped","plant_owner","bus_owner",
                                               "fl_rpm","fr_rpm","rl_rpm","rr_rpm"],frames=error.frames)
                    with (out/"reset-recovery.jsonl").open("a") as f:
                        f.write(json.dumps(record,allow_nan=False)+"\n")
                    # An active episode, a fault, or failure to prepare a new fixture is fatal.
                    # Only recycle a used world that could not complete its old stationary release.
                    if not plant.has_row or previous["fault"] or previous["phase"] not in ("release","idle"):
                        raise
                    print(json.dumps(dict(restart_required="previous_session_release_timeout",
                                          previous=previous),allow_nan=False),flush=True)
                    return
            elif msg["op"]=="step":result=plant.advance(msg["a"],msg["pivot"],msg["deadline"])
            else:raise ValueError("unsupported driver request")
            print(json.dumps(result,allow_nan=False,separators=(",",":")),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True)
    parser.add_argument("--domain",type=int,required=True)
    parser.add_argument("--angle",type=int,choices=(-30,-40),required=True)
    parser.add_argument("--steering-trace",action="store_true")
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
