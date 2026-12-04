"""Recreate a Gate A world, run measured episodes and preserve scorer windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

from wing_mj.gazebo_archive import ARCHIVE
from gate_h16.session import Session
from gate_scene.geometry import WingSurface
from .isolation import Policy
from .mission import drive
from .ros_sensors import Sensors

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/"evidence/gate-a"
MISSION=EVIDENCE/"mission"


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


@contextmanager
def world(args,run_dir, *, chassis_launch=None, calibration_world=None):
    port=15400+args.domain
    with socket.socket() as check:
        if check.connect_ex(("127.0.0.1",port))==0:
            raise RuntimeError(f"Gazebo port {port} already in use")
    with tempfile.TemporaryDirectory(prefix="wing-gate-session-") as tmp:
        name=str(Path(tmp)/"mode-arbiter.sock")
        # The released service launch reads this original environment variable.
        contact_file=run_dir/"contacts.csv"
        os.environ.update(ROS_DOMAIN_ID=str(args.domain),GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}",
                          ROS_LOCALHOST_ONLY="1",GAZEBO_IP="127.0.0.1",WING_H16_SOCKET=name,
                          GATE_CONTACTS_FILE=str(contact_file),ROS_LOG_DIR=str(run_dir/"roslog"))
        world_file=ARCHIVE/f"build/gate-scene/gate-minus{abs(args.angle)}.world"
        if calibration_world is not None:
            world_file = calibration_world
        launch_env=None
        if os.environ.get("WING_GOLDEN_NATIVE_CLOCK"):
            import xml.etree.ElementTree as ET
            directory=Path(os.environ["WING_GOLDEN_NATIVE_CLOCK"])
            tree=ET.parse(world_file)
            world_node=tree.getroot().find("world")
            plug=ET.SubElement(world_node,"plugin",{"name":"physical_sensor_clock","filename":str(directory/"native-clock.so")})
            ET.SubElement(plug,"file").text=str(run_dir/"native-sensor-clock.csv")
            marker=run_dir/"physical-epoch.txt"
            ET.SubElement(plug,"phase_file").text=str(marker)
            os.environ["WING_GOLDEN_PHASE_FILE"]=str(marker)
            world_file=run_dir/"sensor-clock.world"
            stamp_plugin=ET.SubElement(world_node,"plugin",{"name":"observe_imu_source_clock","filename":str(directory/"actual-stamp.so")})
            ET.SubElement(stamp_plugin,"file").text=str(run_dir/"native-imu.bin")
            os.environ["WING_GOLDEN_IMU_DIR"]=str(run_dir)
            tree.write(world_file,encoding="unicode")
            launch_env={**os.environ,"LD_PRELOAD":str(directory/"owner.so"),"WING_GOLDEN_SINGLE_CLOCK":"1"}
        exam_so = None
        if "WING_EXAM_CONFIG" in os.environ:
            from wing_mj.v2_exam import exam_world
            world_file,exam_so=exam_world(world_file,run_dir)
        launch = [str(chassis_launch)] if chassis_launch else ["wing_nav_chassis_sim","chassis.launch.py"]
        cmd=["ros2","launch",*launch,"gui:=false",
             f"world:={world_file}","enable_lidar:=true",f"chassis_config:={ARCHIVE}/vendor/chassis_sdk/config/chassis.rk3588.yaml",
             "x:=-42.49","y:=-94.54","z:=4.255","yaw:=0.4"]
        if os.environ.get("WING_GOLDEN_NATIVE_CLOCK"):
            cmd.append("pause:=true")
        if "WING_V2_GAZEBO_SEED" in os.environ:
            cmd.append(f"seed:={int(os.environ['WING_V2_GAZEBO_SEED'])}")
        if os.environ.get("WING_V2_GAZEBO_LOCKSTEP") == "1":
            cmd.append("lockstep:=true")
        with (run_dir/"launch.log").open("x") as output:
            proc=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,start_new_session=True,env=launch_env)
            try:
                start=time.monotonic()
                while not Path(name).is_socket() or not contact_file.exists():
                    if proc.poll() is not None or time.monotonic()-start>65:
                        raise RuntimeError(f"failed to start opt-in simulator; see {run_dir}/launch.log")
                    time.sleep(.08)
                log=(run_dir/"launch.log").read_text(errors="replace")
                match=re.search(r"\[gzserver-\d+\]: process started with pid \[(\d+)\]",log)
                if not match: raise RuntimeError("missing server PID")
                libs=sorted({line.split()[-1] for line in Path("/proc",match[1],"maps").read_text().splitlines()
                            if any(v in line for v in ("libwing_nav","libgate_scene","libgazebo_ros_state","velodyne","/owner.so","/native-clock.so","/actual-stamp.so"))})
                if launch_env is not None:
                    clock_binaries = {str(directory / lib) for lib in ("owner.so","native-clock.so","actual-stamp.so")}
                    if not clock_binaries.issubset(libs):
                        raise RuntimeError(f"Gazebo is missing native clock adapters: {clock_binaries.difference(libs)}")
                if exam_so is not None and str(exam_so) not in libs:
                    raise RuntimeError("native exam plugin is missing from the actual Gazebo process")
                server_argv=Path("/proc",match[1],"cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
                if "pause:=true" in cmd and not any(v in ("-u","--pause") for v in server_argv):
                    raise RuntimeError(f"Gazebo ignored requested paused start: {server_argv}")
                if "lockstep:=true" in cmd and "--lockstep" not in server_argv:
                    raise RuntimeError("Gazebo did not enable sensor lockstep")
                dump(run_dir/"runtime.json",dict(launch=cmd,server_argv=server_argv,library_maps=libs,domain=args.domain,
                                                 port=port,world=str(world_file),server_pid=int(match[1])))
                if not any("gate-h16" in v and "libwing_nav" in v for v in libs):
                    raise RuntimeError("unexpected chassis plugin loaded")
                yield name,contact_file
            finally:
                for sig,delay in ((signal.SIGINT,10),(signal.SIGTERM,3),(signal.SIGKILL,3)):
                    if proc.poll() is not None: break
                    try: os.killpg(proc.pid,sig)
                    except ProcessLookupError: break
                    try: proc.wait(timeout=delay); break
                    except subprocess.TimeoutExpired: pass


def boundary(run_dir,domain):
    spec={"domain":domain,"master":os.environ["GAZEBO_MASTER_URI"],"scorer_path":str(run_dir/"runtime.json"),
          "seconds":4.}
    def positive():
        r=subprocess.run([sys.executable,"-B","-u","-m","gate_a.isolation_probe"],
                         input=json.dumps(spec)+"\n",text=True,capture_output=True,check=True,timeout=15)
        return json.loads(r.stdout.strip().splitlines()[-1])
    with Policy("probe") as probe,ThreadPoolExecutor(1) as executor:
        f=executor.submit(positive)
        neg=probe.request(spec)
        pos=f.result()
    required=("odom","dynamic_truth","world_odom","gazebo_transport","reset_service","entity_pose_read","scorer_path_visible")
    ok=(all(pos[k] and not neg[k] for k in required) and min(pos["self_echo"],neg["self_echo"])>0
        and pos["network_namespace"]!=neg["network_namespace"] and pos["ipc_namespace"]!=neg["ipc_namespace"])
    dump(run_dir/"truth-boundary.json",dict(passed=bool(ok),private_positive=pos,policy_negative=neg))
    return ok


def static_calibration(sim):
    result=[]
    for label,pose in (("historical-fr-zero",(-42.,-94.,4.25,0.)),
                       ("historical-four",(-42.49,-94.54,4.255,.4))):
        row=sim.read()
        for _ in range(300):
            if row.stopped and not row.owner and not sim.bus.owner:break
            sim.tick(switch="stop")
            row=sim.read()
        sim.reset_pose(*pose)
        row=sim.read()
        reset_t=row.t
        while row.t-reset_t<1.:
            sim.tick(switch="stop")
            row=sim.read()
        t0=row.t
        while row.t-t0<2.:
            sim.tick(switch="stop")
            row=sim.read()
        result.append(dict(id=label,start_t=t0,end_t=row.t,angle=-30,keep_pose=True))
        sim.tick(switch="stop")
    return result


def schedule(task,design):
    if task=="pilot":
        return [("dock","omni","parallel",71),("dock","turn_drive","diagonal",71),
                ("turn","pivot","parallel",71),("turn","center","diagonal",71)]
    if task=="route":
        return [("route","route","stopped",seed) for seed in design["route_seeds"]]
    if task=="rolling":
        return [("dock",m,c,s) for s in design["rolling_seeds"] for c in ("stopped","rolling")
                for m in (("omni","turn_drive") if s%2 else ("turn_drive","omni"))]
    return [(kind,m,c,s) for s in design["seeds"] for kind in ("dock","turn")
            for c in (("parallel","diagonal") if s%2 else ("diagonal","parallel"))
            for m in ([a["method"] for a in design["cases"][kind]["methods"]][::(1 if s%2 else -1)])]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task",choices=["pilot","route","pairs","rolling","boundary"])
    ap.add_argument("--label",required=True)
    ap.add_argument("--angle",type=int,choices=[-30,-40],default=-30)
    ap.add_argument("--domain",type=int,default=91)
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--count",type=int)
    ap.add_argument("--evidence-root",type=Path,default=EVIDENCE,help="new results directory; source design remains frozen")
    args=ap.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+",args.label):ap.error("invalid label")
    design=json.loads((MISSION/"design.json").read_text())
    bucket=args.evidence_root.resolve()/("qualification" if args.task=="pilot" else "mission")
    run_dir=bucket/"runs"/args.label
    run_dir.mkdir(parents=True,exist_ok=False)
    windows=[]
    surface=WingSurface()
    surface.clearance(-42.49,-94.54,-.52,args.angle)
    with world(args,run_dir) as (address,_):
        if args.task=="boundary":
            ok=boundary(run_dir,args.domain)
            with Session(address) as sim:
                windows.extend(static_calibration(sim))
            dump(run_dir/"windows.json",windows)
            print("boundary",ok,flush=True)
            return 0 if ok else 2
        # All initialization/discovery that can block wall time happens before the first command.
        sensors=Sensors()
        try:
            with Policy() as policy,Session(address) as sim:
                tasks=schedule(args.task,design)
                for kind,method,cond,seed in tasks[args.start:None if args.count is None else args.start+args.count]:
                    row=drive(sim,policy,sensors,surface,run_dir,design,kind,method,cond,seed,args.angle)
                    row["trace"]=str((run_dir/row["trace"]).relative_to(bucket))
                    row["run"]=args.label
                    window=dict(id=row["id"],start_t=row["start_t"],end_t=row["end_t"],angle=args.angle,
                                keep_pose=kind=="route" or seed==201,checkpoints=kind=="route")
                    windows.append(window)
                    if kind=="route":
                        for i,stage in enumerate(row["stages"]):
                            windows.append(dict(id=f'{row["id"]}-{i}-{stage["label"]}',start_t=stage["start_t"],
                                                end_t=stage["end_t"],angle=args.angle))
                    with (run_dir/"episodes.jsonl").open("a") as f:
                        f.write(json.dumps(row,allow_nan=False)+"\n")
                    dump(run_dir/"windows.json",windows)
                    print(row["id"],row["valid_start"],row["reason"],round(row["elapsed_s"],3),
                          round(row["min_clearance_m"],4),flush=True)
        finally:
            sensors.close()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
