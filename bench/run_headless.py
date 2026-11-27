"""Launch a single isolated gzserver and retain the probes and benchmark output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def stop_group(proc):
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 12), (signal.SIGTERM, 5), (signal.SIGKILL, 3)):
        os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["flat-reference", "flat-unlimited", "wing-original", "wing-reduced"])
    parser.add_argument("label")
    parser.add_argument("--pose", nargs=4, type=float, metavar=("X", "Y", "Z", "YAW"), help="Documented alternative for static support verification")
    parser.add_argument("--worker", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--cohort", type=Path, help="synchronized multi-instance output directory")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--duration", type=float, default=10)
    parser.add_argument("--no-lidar", action="store_true")
    parser.add_argument("--drop-command", action="store_true")
    parser.add_argument("--check-wing-lidar", action="store_true", help="Validate stationary returns against the wing mesh before timing")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("use an alphanumeric run label with '-' or '_'")
    out = args.cohort / f"worker-{args.worker}" if args.cohort else ROOT / "evidence" / "runs" / args.label
    out.mkdir(parents=True, exist_ok=False)
    port = 15496 + args.worker
    os.environ.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID=str(96 + args.worker), GAZEBO_IP="127.0.0.1",
                      GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}", ROS_LOG_DIR=str(out / "roslog"),
                      GAZEBO_LOG_PATH=str(out / "gzlog"),
                      PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            raise RuntimeError(f"A Gazebo master already uses port {port}")
    except ConnectionRefusedError:
        pass
    wing = args.scene.startswith("wing-")
    spawn = ["-42", "-94", "4.25"] if wing else ["0", "0", "0.06"]
    yaw = "0"
    if args.pose:
        spawn = [str(v) for v in args.pose[:3]]
        yaw = str(args.pose[3])
    source_flat = ROOT / "src/wing_nav_chassis_sim/worlds/flat.world"
    world = source_flat if args.scene == "flat-reference" else ROOT / "evidence/scene" / (args.scene + ".world")
    if args.cohort and args.scene == "wing-original":
        world = ROOT / "evidence/gate-a/throughput/wing-original.world"
    config = os.getenv("WING_BARE_CONFIG", str(ROOT / "vendor/chassis_sdk/config/chassis.rk3588.yaml"))
    command = ["ros2", "launch", "wing_nav_chassis_sim", "chassis.launch.py", "gui:=false",
               f"world:={world}", f"enable_lidar:={str(not args.no_lidar).lower()}",
               f"chassis_config:={config}",
               *[f"{axis}:={v}" for axis, v in zip("xyz", spawn)], f"yaw:={yaw}"]
    log = out / "launch.log"
    start = time.monotonic()
    meta = {"scene": args.scene, "spawn": spawn, "yaw_rad": float(yaw), "argv": command, "display": os.getenv("DISPLAY")}
    result = 1
    with log.open("w") as output:
        launch = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while time.monotonic() - start < 100:
                content = log.read_text(errors="replace")
                if "Successfully spawned entity [robot1]" in content:
                    break
                if launch.poll() is not None or "Failed to spawn entity" in content or "process has died" in content:
                    raise RuntimeError("Gazebo launch failed; see launch.log")
                time.sleep(0.25)
            else:
                raise RuntimeError("Spawn did not complete within 100 seconds; see launch.log")
            meta["cold_start_wall_s"] = time.monotonic() - start
            server_pid = re.search(r"\[gzserver-\d+\]: process started with pid \[(\d+)\]", content)
            if not server_pid:
                raise RuntimeError("No gzserver PID in launch.log")
            pid = int(server_pid[1])
            meta.update(gzserver_pid=pid, worker=args.worker, ros_domain=os.environ["ROS_DOMAIN_ID"],
                        gazebo_master=os.environ["GAZEBO_MASTER_URI"], ros_log_dir=os.environ["ROS_LOG_DIR"])
            (out / "server.json").write_text(json.dumps({"launch_pid": launch.pid, "gzserver_pid": pid}))
            maps = Path("/proc") / server_pid[1] / "maps"
            expected = os.getenv("WING_EXPECT_BARE_LIBRARY")
            maps_deadline = time.monotonic() + 12
            while True:
                libs = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                               if any(name in line for name in ("libgazebo", "libwing_nav_chassis_sim", "libsdformat"))})
                if any(Path(lib).name == "libwing_nav_chassis_sim.so" for lib in libs):
                    break
                if time.monotonic() >= maps_deadline:
                    raise RuntimeError("Spawn returned before the chassis plugin became available")
                time.sleep(.05)
            if expected:
                target = Path(expected).resolve()
                if target not in (Path(lib).resolve() for lib in libs):
                    raise RuntimeError(f"gzserver did not load the verified bare plugin {target}")
                meta["bare_plugin_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            (out / "loaded-libraries.txt").write_text("\n".join(libs) + "\n")
            check = subprocess.run([ROOT / "build/physics_probe", "c919_inspection_aircraft" if wing else "ground"],
                                   capture_output=True, text=True, timeout=15)
            (out / "physics.txt").write_text(check.stdout + check.stderr)
            print(check.stdout.strip(), flush=True)
            simultaneous = re.search(r"four_same_sample=(\d+)", check.stdout)
            if (check.returncode or "step=0.001 " not in check.stdout
                    or simultaneous is None or int(simultaneous.group(1)) == 0):
                raise RuntimeError("Physics/contact verification failed; see physics.txt")
            if args.scene != "flat-reference" and "update_rate=0 " not in check.stdout:
                raise RuntimeError("Throughput world has a speed cap")
            tf = subprocess.run(["timeout", "--signal=INT", "5", "ros2", "run", "tf2_ros", "tf2_echo",
                                 "world", "robot1/velodyne_base_link" if not args.no_lidar else "robot1/base_link"],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (out / "tf.txt").write_text(tf.stdout)
            if "Translation:" not in tf.stdout:
                raise RuntimeError("No sampled world-to-sensor/base transform; see tf.txt")
            if args.check_wing_lidar:
                if not wing or args.no_lidar:
                    raise ValueError("The wing lidar probe needs a wing world with lidar enabled")
                lidar_check = subprocess.run([sys.executable, str(ROOT / "bench/scene/check_lidar.py"), "--timeout", "15"],
                                             capture_output=True, text=True, timeout=25)
                (out / "wing-lidar.txt").write_text(lidar_check.stdout + lidar_check.stderr)
                if lidar_check.returncode:
                    raise RuntimeError("Stationary wing lidar check failed; see wing-lidar.txt")
            bench = [sys.executable, str(ROOT / "bench/run_benchmark.py"), "--output", str(out / "episodes.jsonl"),
                     "--episodes", str(args.episodes), "--warmup", str(args.warmup),
                     "--duration", str(args.duration), "--spawn", *spawn,
                     "--seed", str(args.seed), "--gzserver-pid", str(pid)]
            if args.cohort:
                bench.extend(["--cohort", str(args.cohort), "--worker", str(args.worker)])
            if args.no_lidar:
                bench.append("--no-lidar")
            if args.drop_command:
                bench.append("--drop-command")
            meta["bench_argv"] = bench
            with (out / "client.log").open("w") as client_log:
                result = subprocess.run(bench, stdout=client_log, stderr=subprocess.STDOUT).returncode
            client_lines = (out / "client.log").read_text(errors="replace").splitlines()
            print(client_lines[-1] if client_lines else f"Benchmark returned {result}", flush=True)
            return result
        finally:
            stop_group(launch)
            meta["launch_exit"] = launch.returncode
            meta["client_exit"] = result
            (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
