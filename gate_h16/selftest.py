"""Exercise the real H16 branches on the opt-in Gazebo actuator profile."""
import argparse
import json
import math
from pathlib import Path
import select
import sys
import time
import threading

from .session import Session

SPAWN = (-42.49,-94.54,4.255,0.4)


class CloudObserver:
    def __init__(self):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
        try:
            from run_benchmark import finite_points
        finally:
            sys.path.pop(0)
        self.context=Context()
        rclpy.init(args=[],context=self.context)
        self.node=rclpy.create_node("gate_a_cloud_load",context=self.context)
        self.executor=SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.frames=self.valid_frames=0
        self.min_valid=None
        def cloud(msg):
            valid=finite_points(msg)
            self.frames+=1
            if valid:
                self.valid_frames+=1
                self.min_valid=valid if self.min_valid is None else min(self.min_valid,valid)
        self.node.create_subscription(PointCloud2,"/robot1/velodyne_points",cloud,qos_profile_sensor_data)
        self.thread=threading.Thread(target=self.executor.spin,daemon=True)
        self.thread.start()

    def close(self):
        self.executor.shutdown(timeout_sec=2)
        self.thread.join(2)
        self.node.destroy_node()
        self.context.shutdown()


class Run:
    def __init__(self, sim, out, warm_hold_s=0.):
        self.warm_hold_s=warm_hold_s
        self.sim = sim
        self.trace = (out/"samples.jsonl").open("x", encoding="utf-8")
        self.group = "setup"
        self.stage = "setup"
        self.pacing = None

    def read(self):
        r = self.sim.read()
        if self.pacing:
            sim_start,wall_start,rate=self.pacing
            delay=wall_start+(r.t-sim_start)/rate-time.monotonic()
            if delay>0: time.sleep(delay)
        self.trace.write(json.dumps(dict(group=self.group, stage=self.stage, phase=self.sim.control.phase,
                                         **r), separators=(",",":"))+"\n")
        return r

    def advance(self, **kwargs):
        self.sim.tick(**kwargs)
        return self.read()

    def until(self, predicate, timeout=10., **action):
        start = self.sim.row.t
        while not predicate(self.sim.row):
            if self.sim.row.t-start > timeout:
                raise TimeoutError((self.stage,self.sim.control.phase,self.sim.control.status,
                                    self.sim.row,self.sim.events[-6:]))
            self.advance(**action)

    def precondition(self, rate, initial_deg=15.):
        s = self.sim
        self.stage = "fixture"
        self.pacing = None
        self.until(lambda r: r.stopped and r.owner==0,switch="stop")
        s.test_rate(0);self.read()
        initial = [math.radians(initial_deg)]*4
        s.reset_pose(*SPAWN, initial)
        gen = s.generation
        self.read()
        if s.generation == gen:
            raise RuntimeError("fixture reset did not advance generation")
        self.until(lambda r: r.stopped and not r.fault,switch="stop")
        self.advance(switch="stop")
        self.until(lambda _: s.control.phase=="drive")
        if max(abs(a-b) for a,b in zip(initial,s.row.angles)) > math.radians(2):
            raise RuntimeError(("initial physical angles outside fixture tolerance",initial_deg))
        return s.row

    def measure(self, rate, angle_deg):
        s = self.sim
        self.group = f"{rate}x_{angle_deg}deg"
        start = self.precondition(rate,angle_deg)
        event0 = len(s.events)
        wall0 = time.monotonic()
        t0 = start.t
        self.pacing=(t0,wall0,rate) if rate else None
        self.stage = "clock_hold"
        self.until(lambda row:row.t-t0>=self.warm_hold_s,timeout=self.warm_hold_s+2)
        self.stage = "fast"
        fast_t = s.row.t
        s.tick(mode=5)
        if s.control.phase!="drive" or s.control.selection!=(5,None):
            raise RuntimeError(("fast switch was not accepted",s.control.status))
        fast = s.clock.now-fast_t
        r = self.read()
        observed_fast = r.t-fast_t
        if any(x.get("command")=="halt" for x in s.events[event0:]):
            raise RuntimeError("fast branch improperly queued HALT")

        self.stage = "translate"
        self.until(lambda r: min(map(abs,r.rpm))>5, mode=5,
                   forward=.04*math.cos(math.radians(angle_deg)),left=.04*math.sin(math.radians(angle_deg)))
        moving_initial = dict(t=s.row.t,rpm=s.row.rpm,angles=s.row.angles)
        self.stage = "switch_while_moving"
        self.advance(mode=4,pivot=(1,1))
        self.until(lambda _: s.control.phase=="drive" and s.control.selection==(4,(1,1)), mode=4,pivot=(1,1))
        switch_s = s.row.t-moving_initial["t"]
        if not s.row.stopped:
            raise RuntimeError("motion switch completed before measured standstill")

        self.stage = "exit_center"
        exit_t = s.row.t
        exit_angles = s.row.angles
        previous = s.row
        peak_rate = peak_sampled_rate = 0.0
        first_z_active = None
        max_exit_wheel_rpm = 0.0
        while s.control.phase != "idle":
            if s.row.t-exit_t > 8:
                raise TimeoutError(("exit",s.control.status,s.events[-8:]))
            in_center = s.control.phase=="set_steering"
            r = self.advance(mode=4,pivot=(1,1),exiting=True)
            if r.z_active and first_z_active is None: first_z_active=r.t
            if in_center:
                max_exit_wheel_rpm=max(max_exit_wheel_rpm,max(map(abs,r.rpm)))
                diff = max(abs(a-b) for a,b in zip(previous.angles,r.angles))
                peak_rate = max(peak_rate,diff/(r.t-previous.t))
                peak_sampled_rate = max(peak_sampled_rate,max(map(abs,r.steer_rates)))
            previous = r
        if not s.control.centered or s.client.session or not s.row.stopped:
            wall_s = time.monotonic()-wall0
            return dict(pacing_rate=rate, native_update_rate=0, initial_deg=angle_deg, completed=False,
                        actual_rtf=(s.row.t-t0)/wall_s, fast_switch_s=fast,fast_next_feedback_s=observed_fast,
                        moving_switch_s=switch_s,exit_s=s.row.t-exit_t,reason=s.control.status,
                        exit_peak_wheel_rpm=max_exit_wheel_rpm,first_z_active=first_z_active,
                        events=s.events[event0:])
        if max(map(abs,s.row.angles))>math.radians(1):
            raise RuntimeError("released outside center band")
        events = s.events[event0:]
        z_start = next(x["t"] for x in events if x.get("command")=="set_steering")
        z_end = next(x["t"] for x in events if x.get("completed")=="Z")
        minimum = .2+max(0., max(map(abs,exit_angles))-math.radians(1))/.5+.2
        validated=(first_z_active is not None and first_z_active-z_start>=.2-1e-8
                   and z_end-first_z_active>=.2-1e-8 and z_end-z_start>=minimum-.04 and peak_rate<=.52)
        wall_s = time.monotonic()-wall0
        return dict(pacing_rate=rate, native_update_rate=0, initial_deg=angle_deg, completed=True,
                    validated=validated, precenter_wait_s=None if first_z_active is None else first_z_active-z_start,
                    exit_peak_wheel_rpm=max_exit_wheel_rpm, actual_rtf=(s.row.t-t0)/wall_s,
                    sim_s=s.row.t-t0,wall_s=wall_s,fast_switch_s=fast,fast_next_feedback_s=observed_fast,
                    moving_switch_s=switch_s,exit_s=s.row.t-exit_t,center_operation_s=z_end-z_start,
                    center_command_cap_radps=0.5,center_peak_20ms_difference_radps=peak_rate,
                    center_peak_sampled_joint_rate_radps=peak_sampled_rate,exit_initial_angles_rad=exit_angles,
                    moving_initial=moving_initial,exit_final_angles_rad=s.row.angles,events=events)

    def check_pivot(self):
        s = self.sim
        self.group = "pivot"
        self.precondition(0)
        self.advance(mode=4,pivot=(1,1))
        self.stage = "pivot"
        self.until(lambda r: min(abs(r.rpm[i]) for i in (1,2,3))>2,mode=4,pivot=(1,1),turn=1)
        a=s.row.t
        samples=[]
        targets=[]
        anchors=[]
        def pivot_xy(row):
            x,y,_,roll,pitch,yaw=row.pose
            px=.185*math.cos(pitch)+.130*math.sin(pitch)*math.sin(roll)
            py=.130*math.cos(roll)
            return (x+math.cos(yaw)*px-math.sin(yaw)*py,y+math.sin(yaw)*px+math.cos(yaw)*py)
        while s.row.t-a<.20:
            samples.append(s.row.rpm)
            targets.append(s.row.drive_targets)
            anchors.append(pivot_xy(s.row))
            self.advance(mode=4,pivot=(1,1),turn=1)
        return dict(wheel_order=["FL","FR","RL","RR"],pivot_wheel="FL",rpm=samples,targets_rpm=targets,
                    commanded_pivot_peak_rpm=max(abs(v[0]) for v in targets),
                    max_pivot_xy_displacement_m=max(math.dist(anchors[0],pt) for pt in anchors),
                    peak_abs_pivot_rpm=max(abs(v[0]) for v in samples),
                    min_other_rpm=min(abs(v[i]) for v in samples for i in (1,2,3)))

    def interruptions(self):
        """Invoke actual world services externally while servicing the model thread."""
        import rclpy
        from std_srvs.srv import Empty
        s = self.sim
        self.group = "interruptions"
        old_generation, old_seq = s.generation, s.row.seq
        rclpy.init(args=[])
        node = rclpy.create_node("gate_h16_interruptions")
        services = {key:node.create_client(Empty,"/"+key) for key in
                    ("pause_physics","unpause_physics","reset_simulation")}

        def request(key, allowed_running=True):
            client=services[key]
            if not client.wait_for_service(timeout_sec=2):
                raise TimeoutError(key+" unavailable")
            fut=client.call_async(Empty.Request())
            until=time.monotonic()+3
            while not fut.done():
                if time.monotonic()>until: raise TimeoutError(key)
                rclpy.spin_once(node,timeout_sec=.005)
                if allowed_running and s.pending:
                    s.tick(mode=4,pivot=(1,1),turn=.2)
                if not s.pending and select.select([s.socket],[],[],0)[0]:
                    self.read()
            fut.result()

        try:
            request("pause_physics")
            if s.pending: s.tick(switch="stop")
            # Drain a single already-in-flight physical frame before checking freeze.
            if select.select([s.socket],[],[],.08)[0]:
                self.read(); s.tick(switch="stop")
            frozen_t=s.clock.now
            wall=time.monotonic()
            if select.select([s.socket],[],[],.25)[0]:
                raise RuntimeError("physics progressed while paused")
            pause_wall=time.monotonic()-wall
            request("unpause_physics",False)
            if not s.pending:self.read()
            self.until(lambda r:r.generation!=old_generation,switch="stop")
            resumed_generation=s.generation
            self.until(lambda r:r.stopped,switch="stop")
            resume_peak=max(map(abs,s.row.rpm))
            if s.row.owner: raise RuntimeError("old session survived pause")
            self.advance(switch="stop")
            self.until(lambda _:s.control.phase=="drive")
            pre_reset=s.row.t
            request("reset_simulation")
            if not s.pending:self.read()
            self.until(lambda r:r.generation!=resumed_generation,switch="stop")
            rewound=s.row.t < pre_reset
            self.until(lambda r:r.stopped,switch="stop")
            self.advance(switch="stop");self.until(lambda _:s.control.phase=="drive")
            old_op=s.bus.op
            s.replay_stale_probe(old_generation, old_seq)
            result=self.read()
            rejected=(result.operation==old_op and result.stopped and max(map(abs,result.rpm))<=.5)
            if not rejected or not rewound: raise RuntimeError(("stale probe",rewound,rejected))
            return dict(pause_wall_s=pause_wall,clock_at_pause=frozen_t,pre_reset_t=pre_reset,
                        post_reset_t=s.row.t,rewound=rewound,resume_stationary_rpm=resume_peak,
                        generation_before=old_generation,generation_after_resume=resumed_generation,
                        generation_after_reset=s.generation,stale_packet_rejected=rejected)
        finally:
            node.destroy_node();rclpy.shutdown()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("socket");ap.add_argument("output",type=Path)
    ap.add_argument("--clock-repeat",action="store_true")
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cloud=CloudObserver()
    with Session(args.socket) as sim:
        run=Run(sim,args.output,warm_hold_s=4. if args.clock_repeat else 0.)
        results={}
        try:
            run.read()
            matrix=results["clock_matrix"]=[]
            rows=[]
            # Predeclared fallbacks. Keep all outcomes and measure every configured rate.
            for angle_deg in ((0.5,) if args.clock_repeat else (2.,-2.,1.5,-1.5,0.5,0.)):
                row_group=[]
                for rate in (.5,1.,0.):
                    trial=run.measure(rate,angle_deg)
                    matrix.append(trial); row_group.append(trial)
                    print(json.dumps({k:v for k,v in trial.items() if k!="events"},ensure_ascii=False),flush=True)
                if all(r["completed"] and r["validated"] for r in row_group):
                    rows=row_group
                    break
            results["rates"]=rows
            # Independent high-angle trials on the corrected physical operation order.
            results["stress"]=[run.measure(0.,angle) for angle in (15.,90.)]
            results["pivot"]=run.check_pivot()
            results["interruptions"]=run.interruptions()
            spreads={key:max(r[key] for r in rows)-min(r[key] for r in rows)
                     for key in ("fast_switch_s","moving_switch_s","exit_s","center_operation_s")} if rows else {}
            results["consistency_spread_sim_s"]=spreads
            regimes=bool(rows and rows[0]["actual_rtf"]<.7 and .8<rows[1]["actual_rtf"]<1.15 and rows[2]["actual_rtf"]>1)
            results["passed"]=bool(rows) and all(s<=.020001 for s in spreads.values()) and regimes and results["pivot"]["commanded_pivot_peak_rpm"]<1e-8 and results["pivot"]["min_other_rpm"]>2
            if not results["passed"]: raise RuntimeError(("consistency/pivot/rate",spreads,regimes,results["pivot"]))
        finally:
            cloud.close()
            results["cpu_ray"] = dict(frames=cloud.frames, valid_frames=cloud.valid_frames,
                                      min_valid_xyz=cloud.min_valid)
            run.trace.close()
            (args.output/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    if not cloud.valid_frames: raise RuntimeError("no valid lidar clouds")
    print("gate H16 checks passed",flush=True)
if __name__=="__main__":main()
