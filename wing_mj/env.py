"""MuJoCo backend for the tournament Gym contract. Deployment consumes GateBEnv's public actor view."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .h16_bridge import LocalSession
from gate_a.mission import PreviousReleaseTimeout
from gate_b.env import GateBEnv
from gate_b.plant import Plant
from gate_b.transport_delay import DelayLink
from .physics import ChassisPhysics
from .env_manifest import runtime_manifest
from .sensors import BoardSensors
from .terrain import source_surface


class NativeScore:
    """The same private scorer reads all twenty measured poses from every native tick."""
    def __init__(self,session):
        self.session=session

    def begin(self,t):
        self.last = round(t*1e9)
        self.steps = self.full = 0
        self.post_contact_ticks = self.body_contact_ticks = 0

    def read(self,t,clearance):
        frame = self.session.socket.frame
        now=round(t*1e9)
        count=len(frame.contact_masks)
        if count!=20 or len(frame.poses)!=count or now-self.last!=count*1_000_000:
            raise RuntimeError("MuJoCo physics scoreboard missed a native step")
        for n,pose in enumerate(frame.poses,1):
            x,y,_,roll,pitch,yaw=pose
            clearance.sample(dict(x=x,y=y,roll=roll,pitch=pitch,yaw=yaw),self.steps+n,
                             self.last+n*1_000_000,True)
        self.post_contact_ticks+=int(frame.post_contact)
        self.body_contact_ticks+=int(frame.body_contact)
        self.steps+=count
        self.full+=int(sum(m==15 for m in frame.contact_masks))
        self.last=now
        return frame.post_contact


class MuJoCoPlant(Plant):
    requires_sweep_options=True

    def __init__(self,angle,mu,steer_rpm,delay_ms,archive):
        self.physics=ChassisPhysics(angle=angle,mu=mu,steer_rpm=steer_rpm)
        surface=source_surface()
        sensors=BoardSensors(angle,self.physics)
        session=LocalSession(self.physics,sensors,surface)
        self.runtime_manifest=runtime_manifest()
        super().__init__(session,sensors,surface,angle)
        self.last_outcome=None
        self.public_pose_file=None
        self.public_guard_file=None
        self.default_dr=(mu,steer_rpm,delay_ms)
        self.native=NativeScore(session)
        self.tmp=TemporaryDirectory(prefix="wing-mujoco-") if archive is None else None
        self.archive=Path(self.tmp.name if self.tmp else archive)
        self.archive.mkdir(parents=True,exist_ok=True)

    def _retire(self):
        self.sim.close()
        self.sensors=BoardSensors(self.angle,self.physics)
        self.sim=LocalSession(self.physics,self.sensors,self.surface)
        self.native=NativeScore(self.sim)
        self.world_id=uuid4().hex
        self.has_row=False

    def advance(self,action,pivot,deadline):
        packet=super().advance(action,pivot,deadline)
        packet["metrics"].update(post_contact_control_ticks=self.native.post_contact_ticks,
                                 body_contact_control_ticks=self.native.body_contact_ticks)
        self.last_outcome=packet["score"]["outcome"]
        return packet

    def reset(self,seed,options):
        mu,rpm,delay=self.default_dr
        mu=options.get("mu",mu)
        rpm=options.get("steer_rpm",rpm)
        delay=options.get("delay_ms",delay)
        if self.has_row and self.last_outcome and (self.row.fault or self.last_outcome=="handover_fsm_fault"):
            self._retire()
        self.sim.socket.next_domain=(mu,rpm)
        self.sim.events.clear()
        if delay not in (0,20,40,60,80):
            raise ValueError("one-way latency must be a whole control tick in [0,80] ms")
        self.command_link,self.observation_link=DelayLink(delay),DelayLink(delay)
        self.private_dr=(mu,rpm/50.,delay/1000.)
        try:
            packet=super().reset(seed,options)
        except PreviousReleaseTimeout as exc:
            previous=exc.previous
            if not self.last_outcome or previous["fault"] or previous["phase"] not in ("release","idle"):
                raise
            self._retire()
            self.sim.socket.next_domain=(mu,rpm)
            packet=super().reset(seed,options)
        self.last_outcome=None
        if options.get("independent_exam"):
            import csv
            self.public_pose_file=(self.archive/"public-pose.csv").open("x",newline="")
            self.public_pose_trace=csv.writer(self.public_pose_file)
            self.public_pose_trace.writerow(("sim_s","leg","nav_x","nav_y","nav_yaw","wheel_x","wheel_y","wheel_yaw"))
            self.public_guard_file=(self.archive/"public-guard.csv").open("x",newline="")
            self.public_guard_trace=csv.writer(self.public_guard_file)
            self.public_guard_trace.writerow(("sim_s","leg","action","guard","reason","x","y","yaw",
                "vx_request","vy_request","w_request","vx_effective","vy_effective","w_effective",
                "support_required","support_missing","hull_required","hull_missing","obstacles","drops",
                "margin_m","bypass_certified_margin_m","bypass_goal_x","bypass_goal_y","bypass_side","bypass_replans"))
        # Plant asks for sectors before and after each event on the same sensor sample.
        self.map.distances = lru_cache(maxsize=1)(self.map.distances)
        return packet

    def close(self):
        if self.public_pose_file:
            self.public_pose_file.close()
        if self.public_guard_file:
            self.public_guard_file.close()
        self.sim.close()
        if self.tmp: self.tmp.cleanup()


def make_env(angle=-30,training=True,mu=1.,steer_rpm=50.,delay_ms=0,*,archive=None,
             observe_steering=True,use_mask=True,fixed_action=None,limit_s=None,**options):
    return GateBEnv(MuJoCoPlant(angle,mu,steer_rpm,delay_ms,archive), training=training,
                    observe_steering=observe_steering,use_mask=use_mask,
                    fixed_action=fixed_action,limit_s=limit_s,**options)
