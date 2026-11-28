"""Launch and reap just the Gate A H16 validation process group."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    profile=p.add_mutually_exclusive_group()
    profile.add_argument("--clock-repeat",action="store_true")
    profile.add_argument("--single-fr",action="store_true")
    p.add_argument("--world",type=Path,default=Path("evidence/gate-a/throughput/wing-original.world"))
    p.add_argument("--tournament-profile",action="store_true",help="use the attested rubber-tire world")
    args=p.parse_args()
    out=args.output.resolve();out.mkdir(exist_ok=False,parents=True)
    if args.tournament_profile:
        from gate_b.tournament_profile import profiled_world
        args.angle,args.domain=-30,90
        with profiled_world(args,out) as (address,_):
            module="gate_h16.layout_exit" if args.single_fr else "gate_h16.selftest"
            argv=[sys.executable,"-B","-m",module,str(address),str(out)]
            if args.clock_repeat:
                argv.append("--clock-repeat")
            with (out/"client.log").open("x") as log:
                return subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,timeout=240).returncode
    world=args.world.resolve(strict=True)
    root=Path.cwd()
    plugin=(root/"build/gate-h16/install/wing_nav_chassis_sim/lib/libwing_nav_chassis_sim.so").resolve(strict=True)
    port=15490
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1",port))
    with tempfile.TemporaryDirectory(prefix="wing-gate-h16-") as temp:
        sock=Path(temp)/"gate.sock"
        env=dict(os.environ,WING_H16_SOCKET=str(sock),ROS_DOMAIN_ID="90",ROS_LOCALHOST_ONLY="1",
                 GAZEBO_IP="127.0.0.1",GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}",
                 TMPDIR=temp, ROS_LOG_DIR=str(Path(temp)/"ros"),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        argv=["xvfb-run","-a","-s","-screen 0 800x600x24","ros2","launch","wing_nav_chassis_sim",
              "chassis.launch.py","gui:=false",f"world:={world}",
              f"chassis_config:={root}/vendor/chassis_sdk/config/chassis.rk3588.yaml",
              "x:=-42.49","y:=-94.54","z:=4.255","yaw:=0.4"]
        with (out/"gazebo.log").open("w") as log:
            proc=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                deadline=time.monotonic()+85
                while not sock.is_socket():
                    if proc.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError("Gate socket missing; inspect gazebo.log")
                    time.sleep(.1)
                paths=[]
                for d in Path("/proc").glob("[0-9]*"):
                    try:
                        if (d/"comm").read_text().strip()=="gzserver" and str(plugin) in (d/"maps").read_text():
                            paths.append(d.name)
                    except (OSError,PermissionError): pass
                if not paths: raise RuntimeError("private plugin absent from gzserver maps")
                (out/"run.json").write_text(json.dumps(dict(launch=argv,plugin=str(plugin),
                    plugin_sha256=hashlib.sha256(plugin.read_bytes()).hexdigest(),associated_pids=paths,
                    world_sha256=hashlib.sha256(world.read_bytes()).hexdigest(),
                    ros_domain_id=90,gazebo_port=port),indent=2)+"\n")
                with (out/"client.log").open("w") as client:
                    result=subprocess.run([sys.executable,"-B","-m","gate_h16.layout_exit" if args.single_fr else "gate_h16.selftest",str(sock),str(out),
                                           *(["--clock-repeat"] if args.clock_repeat else [])],
                                          env=env,stdout=client,stderr=subprocess.STDOUT,timeout=180)
                if result.returncode:
                    print((out/"client.log").read_text()[-3600:],file=sys.stderr)
                return result.returncode
            finally:
                if proc.poll() is None:
                    for sig,seconds in ((signal.SIGINT,8),(signal.SIGTERM,3),(signal.SIGKILL,2)):
                        try: os.killpg(proc.pid,sig)
                        except ProcessLookupError: break
                        try: proc.wait(timeout=seconds);break
                        except subprocess.TimeoutExpired: pass
                # xvfb-run may exit before grandchildren. Scope teardown by the private
                # socket path inherited by exactly this run, never by executable name.
                token=("WING_H16_SOCKET="+str(sock)).encode()
                for sig in (signal.SIGTERM,signal.SIGKILL):
                    remaining=[]
                    for item in Path("/proc").glob("[0-9]*"):
                        try:
                            if token in (item/"environ").read_bytes().split(b"\0"):
                                remaining.append(int(item.name))
                        except (FileNotFoundError,ProcessLookupError,PermissionError): pass
                    if not remaining: break
                    for pid in remaining:
                        try: os.kill(pid,sig)
                        except ProcessLookupError: pass
                    time.sleep(.25)


if __name__=="__main__":
    raise SystemExit(main())
