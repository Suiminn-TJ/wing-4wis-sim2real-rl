"""Measure one running Gazebo Classic instance. Execute with the sourced ROS 2 Python."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

if __package__:
    from .summarize_benchmark import summarize
else:
    from summarize_benchmark import summarize


def motion(fraction, variant):
    gain, side = variant
    for end, phase, cmd in (
        (.19, "forward", (.09, 0., 0.)),
        (.34, "curve", (.045, 0., .16 * side)),
        (.45, "lateral", (0., .08 * side, 0.)),
        (.54, "return_lateral", (0., -.08 * side, 0.)),
        (.63, "reverse", (-.10, 0., 0.)),
        (.75, "return_curve", (-.08, 0., -.16 * side)),
        (float("inf"), "stop", (0., 0., 0.)),
    ):
        if fraction < end:
            return phase, tuple(v * gain for v in cmd)


def stamp(t):
    return t.sec + 1e-9 * t.nanosec


def finite_points(msg):
    import numpy as np
    formats = {7: "f4", 8: "f8"}
    values = []
    fields = {f.name: f for f in msg.fields}
    for key in ("x", "y", "z"):
        field = fields[key]
        fmt = (">" if msg.is_bigendian else "<") + formats[field.datatype]
        if field.count != 1 or field.offset + np.dtype(fmt).itemsize > msg.point_step:
            raise ValueError("invalid XYZ field " + key)
        values.append(np.ndarray((msg.height, msg.width), dtype=fmt, buffer=msg.data,
                                 offset=field.offset, strides=(msg.row_step, msg.point_step)))
    x, y, z = values
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & ((x != 0) | (y != 0) | (z != 0))
    return int(np.count_nonzero(valid))


def proc_values(path):
    try:
        return {k: int(v.split()[0]) for line in Path(path).read_text().splitlines()
                if ":" in line for k, v in [line.split(":", 1)] if v.endswith(" kB")}
    except (FileNotFoundError, ProcessLookupError):
        return {}


def gzserver_pids():
    result = []
    for item in Path("/proc").iterdir():
        if item.name.isdigit():
            try:
                if (item / "comm").read_text().strip() == "gzserver":
                    result.append(int(item.name))
            except (PermissionError, FileNotFoundError, ProcessLookupError):
                continue
    return result


def gz_cpu_seconds(pids):
    ticks = 0
    if not pids:
        return None
    for pid in pids:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            ticks += int(fields[11]) + int(fields[12])
        except (OSError, ValueError, IndexError):
            return None
    return ticks / os.sysconf("SC_CLK_TCK")


class Bench:
    def __init__(self, node, args):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu, JointState, PointCloud2
        from std_srvs.srv import Empty

        self.node, self.args, self.ros = node, args, rclpy
        self.empty, self.twist = Empty, Twist
        self.clock = None
        self.rewinds = 0
        self.epoch = False
        self.record = None
        self.floor = 0.
        self.latest = {}
        self.stamps = {}
        self.stop_since = None
        self.active = None
        self.bad = ""
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subs = [node.create_subscription(Clock, "/clock", self.on_clock, qos)]
        topics = [(JointState, "joint_states", self.joints), (Odometry, "odom", self.odom),
                  (Imu, "imu", self.imu)]
        if not args.no_lidar:
            topics.append((PointCloud2, "velodyne_points", self.cloud))
        for typ, name, callback in topics:
            self.subs.append(node.create_subscription(typ, "/robot1/" + name, callback, qos))
        cmd_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = node.create_publisher(Twist, "/robot1/cmd_vel", cmd_qos)
        self.reset = node.create_client(Empty, "/reset_simulation")

    def on_clock(self, msg):
        t = stamp(msg.clock)
        if self.clock is not None and t < self.clock - .001:
            self.rewinds += 1
        self.clock = t

    def command(self, values=(0., 0., 0.)):
        msg = self.twist()
        msg.linear.x, msg.linear.y, msg.angular.z = values
        self.pub.publish(msg)

    def accepted(self, name, msg):
        if not self.epoch:
            return None
        t = stamp(msg.header.stamp)
        if (self.clock is None or t < self.floor or t <= self.stamps.get(name, -1.)
                or t > self.clock + .4 or t < self.clock - .6):
            self.record["dropped_stamp"][name] = self.record["dropped_stamp"].get(name, 0) + 1
            return None
        return t

    def observe(self, name, t):
        self.stamps[name] = t
        if self.active is None or t < self.active:
            return
        stat = self.record["sensors"].setdefault(name, {"count": 0, "max_gap_s": 0.})
        prev = stat.get("last", self.active)
        stat.update(count=stat["count"] + 1, last=t, max_gap_s=max(stat["max_gap_s"], t - prev))

    def joints(self, msg):
        t = self.accepted("joints", msg)
        if t is None:
            return
        indices = {n: i for i, n in enumerate(msg.name)}
        try:
            angles = [msg.position[indices[w + "_steer_joint"]] for w in ("fl", "fr", "rl", "rr")]
            rms = [msg.velocity[indices[w + "_wheel_joint"]] * 60 / math.tau for w in ("fl", "fr", "rl", "rr")]
        except (IndexError, KeyError):
            self.bad = "incomplete four-wheel joint feedback"
            return
        if not all(math.isfinite(x) for x in angles + rms):
            self.bad = "non-finite joint feedback"
            return
        self.latest.update(wheel_rpm=rms, steer_rad=angles)
        self.observe("joints", t)

    def odom(self, msg):
        t = self.accepted("odom", msg)
        if t is None:
            return
        pose, twist = msg.pose.pose, msg.twist.twist
        p, v, w, q = pose.position, twist.linear, twist.angular, pose.orientation
        vals = (p.x, p.y, p.z, v.x, v.y, v.z, w.x, w.y, w.z, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(x) for x in vals):
            self.bad = "non-finite truth odometry"
            return
        self.latest.update(pos=(p.x, p.y, p.z), lin=(v.x, v.y, v.z), angular=(w.x, w.y, w.z))
        self.observe("odom", t)
        x0, y0, z0 = self.args.spawn
        if math.hypot(p.x - x0, p.y - y0) > self.args.radius or abs(p.z - z0) > .35:
            self.bad = f"workspace bound exceeded at {(p.x, p.y, p.z)}"
        if self.active is None or t < self.active:
            return
        phase, _ = motion((t - self.active) / self.args.duration, self.variant)
        peak = self.record["phase_peaks"].setdefault(phase, [0., 0., 0.])
        for i, value in enumerate((v.x, v.y, w.z)):
            if abs(value) > abs(peak[i]):
                peak[i] = value
        origin = self.record["start_pos"]
        dist = math.hypot(p.x - origin[0], p.y - origin[1])
        self.record["max_travel_m"] = max(self.record["max_travel_m"], dist)

    def imu(self, msg):
        t = self.accepted("imu", msg)
        if t is None:
            return
        v, w = msg.linear_acceleration, msg.angular_velocity
        if msg.header.frame_id != "robot1/imu_link1" or not all(math.isfinite(i) for i in
                                                               (v.x, v.y, v.z, w.x, w.y, w.z)):
            self.bad = "invalid IMU data or frame"
            return
        self.observe("imu", t)

    def cloud(self, msg):
        t = self.accepted("lidar", msg)
        if t is None:
            return
        try:
            count = finite_points(msg) if msg.width * msg.height else 0
        except (ValueError, TypeError, KeyError, BufferError) as exc:
            self.bad = f"malformed point cloud: {exc}"
            return
        if msg.header.frame_id != "robot1/velodyne_base_link" or count == 0:
            self.bad = f"invalid cloud frame={msg.header.frame_id} finite_nonzero_xyz={count}"
            return
        self.observe("lidar", t)
        if self.active is not None and t >= self.active:
            prev = self.record.get("cloud_min_finite_xyz", count)
            self.record["cloud_min_finite_xyz"] = min(prev, count)
            self.record["cloud_max_finite_xyz"] = max(self.record.get("cloud_max_finite_xyz", 0), count)

    def spin(self, deadline):
        if time.monotonic() >= deadline:
            raise RuntimeError("wall-clock timeout")
        self.ros.spin_once(self.node, timeout_sec=.05)
        if self.bad:
            raise RuntimeError(self.bad)

    def stationary(self):
        if not all(n in self.stamps and abs(self.clock - self.stamps[n]) <= .18 for n in ("odom", "joints")):
            return False
        return (max(abs(x) for x in self.latest["wheel_rpm"]) <= .5 and
                math.dist(self.latest["lin"], (0., 0., 0.)) <= .035 and
                math.dist(self.latest["angular"], (0., 0., 0.)) <= .09)

    def settled(self):
        if not self.stationary():
            self.stop_since = None
            return False
        sample = min(self.stamps["joints"], self.stamps["odom"])
        if self.stop_since is None or abs(self.latest["pos"][2] - self.stop_z) > .01:
            self.stop_since, self.stop_z = sample, self.latest["pos"][2]
        return sample - self.stop_since >= .20

    def new_epoch(self, deadline):
        self.epoch, self.active, self.bad = False, None, ""
        self.command()
        while self.clock is None or self.clock < 2. or not self.reset.service_is_ready():
            self.spin(deadline)
        while True:
            matched = self.pub.get_subscription_count()
            endpoints = self.node.get_subscriptions_info_by_topic("/robot1/cmd_vel")
            self.record["cmd_vel_matched_subscribers"] = matched
            self.record["cmd_vel_subscribers"] = [
                {"node": ep.node_namespace.rstrip("/") + "/" + ep.node_name,
                 "type": ep.topic_type, "reliability": ep.qos_profile.reliability.name}
                for ep in endpoints]
            if matched > 1 or len(endpoints) > 1:
                raise RuntimeError(f"expected one /robot1/cmd_vel subscriber, found {matched} matched, {len(endpoints)} discovered")
            if matched == len(endpoints) == 1:
                break
            self.spin(deadline)
        rewind = self.rewinds
        req = self.reset.call_async(self.empty.Request())
        while not req.done() or self.rewinds == rewind:
            self.spin(deadline)
        req.result()
        self.floor = self.clock
        self.latest, self.stamps, self.stop_since = {}, {}, None
        self.epoch = True
        minimum = ["odom", "joints", "imu"] + ([] if self.args.no_lidar else ["lidar"])
        while not (all(k in self.stamps for k in minimum) and self.settled()):
            self.spin(deadline)
            if self.clock - self.floor > 10.:
                raise RuntimeError("10 sim s elapsed without fresh sensors and stationary chassis: " + str(self.stamps))
        self.record.update(reset_sim_clock=self.floor, settled_clock=self.clock,
                           start_pos=self.latest["pos"], start_steer_rad=self.latest["steer_rad"],
                           start_wheel_rpm=self.latest["wheel_rpm"])

    def sample_resources(self):
        row = self.record
        sample_rss = sum(proc_values(f"/proc/{pid}/status").get("VmRSS", 0) for pid in self.gz_pids)
        row["gzserver_rss_kib"] = max(row["gzserver_rss_kib"], sample_rss)
        row["bench_rss_kib"] = max(row["bench_rss_kib"], proc_values("/proc/self/status").get("VmRSS", 0))
        mem = proc_values("/proc/meminfo")
        row["swap_used_kib"] = max(row["swap_used_kib"], mem.get("SwapTotal", 0) - mem.get("SwapFree", 0))

    def episode(self, number, warmup):
        seed = self.args.seed + number if not warmup else self.args.seed + 1000000 + number
        rng = random.Random(seed)
        self.variant = (rng.uniform(.95, 1.05), rng.choice((-1, 1)))
        t0 = time.monotonic()
        busy = cpu_start = None
        self.gz_pids = [self.args.gzserver_pid] if self.args.gzserver_pid else gzserver_pids()
        if len(self.gz_pids) != 1 or Path(f"/proc/{self.gz_pids[0]}/comm").read_text().strip() != "gzserver":
            raise RuntimeError("Cannot attribute resources to one live gzserver")
        self.record = r = dict(kind="episode", number=number, warmup=warmup, seed=seed, variant=self.variant,
                               ok=False, sim_s=0., active_wall_s=0., sensors={}, dropped_stamp={},
                               phase_peaks={}, max_travel_m=0., gzserver_rss_kib=0, bench_rss_kib=0,
                               swap_used_kib=0, gzserver_pids=self.gz_pids, command_count=0)
        try:
            self.new_epoch(t0 + self.args.reset_timeout)
            self.active, self.stop_since = self.clock, None
            cpu_start = gz_cpu_seconds(self.gz_pids)
            busy = time.monotonic()
            next_command, next_rss = self.active, busy
            rewind = self.rewinds
            while self.clock - self.active < self.args.duration:
                elapsed = self.clock - self.active
                phase, cmd = motion(elapsed / self.args.duration, self.variant)
                if self.clock >= next_command:
                    if phase != "stop" or not self.args.drop_command:
                        self.command(cmd)
                        r["command_count"] += 1
                        if any(cmd):
                            r["last_nonzero_elapsed_s"] = elapsed
                        elif "first_zero_tail_s" not in r:
                            r["first_zero_tail_s"] = elapsed
                    next_command = self.clock + .04
                if phase == "stop":
                    if self.settled() and "settled_tail_s" not in r:
                        r["settled_tail_s"] = elapsed
                if time.monotonic() >= next_rss:
                    self.sample_resources()
                    next_rss = time.monotonic() + .5
                self.spin(busy + self.args.wall_timeout)
                if self.rewinds != rewind:
                    raise RuntimeError("unexpected clock reset during rollout")
            r["sim_s"] = self.clock - self.active
            r["end_pos"] = self.latest["pos"]
            r["end_steer_rad"], r["end_wheel_rpm"] = self.latest["steer_rad"], self.latest["wheel_rpm"]
            if not self.settled():
                raise RuntimeError("end-of-episode four-wheel and body stop unconfirmed")
            if "settled_tail_s" not in r:
                r["settled_tail_s"] = r["sim_s"]
            r["settled_after_last_nonzero_s"] = r["settled_tail_s"] - r.get("last_nonzero_elapsed_s", 0.)
            for name, min_hz in [("joints", 5), ("odom", 5), ("imu", 5)] + ([] if self.args.no_lidar else [("lidar", 6)]):
                stat = r["sensors"].get(name, {})
                if not stat:
                    raise RuntimeError("no active observations: " + name)
                stat["hz"] = stat["count"] / r["sim_s"]
                stat["max_gap_s"] = max(stat["max_gap_s"], self.clock - stat["last"])
                if stat["hz"] < min_hz or stat["max_gap_s"] > 1.:
                    raise RuntimeError(f"{name} insufficient temporal coverage: {stat}")
            peaks = r["phase_peaks"]
            if (r["max_travel_m"] < .035 or peaks.get("forward", [0.])[0] < .025
                    or abs(peaks.get("curve", [0.]*3)[2]) < .025
                    or peaks.get("lateral", [0.]*3)[1] * self.variant[1] < .014
                    or peaks.get("return_curve", [0.])[0] > -.018):
                raise RuntimeError("measured translation/turn/lateral movement missing: " + str(peaks))
            r["ok"] = True
        except (RuntimeError, TimeoutError) as exc:
            r["error"] = str(exc)
        finally:
            now = time.monotonic()
            if busy is not None:
                cpu_end = gz_cpu_seconds(self.gz_pids)
                if cpu_start is not None and cpu_end is not None:
                    r["gzserver_active_cpu_s"] = cpu_end - cpu_start
                r["active_wall_s"] = now - busy
                r["sim_s"] = max(0., self.clock - self.active)
            self.command()
            self.epoch, self.active = False, None
            self.sample_resources()
            r["wall_start_monotonic"] = t0
            r["wall_end_monotonic"] = time.monotonic()
            r["total_wall_s"] = r["wall_end_monotonic"] - t0
        return r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new JSONL evidence file")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--duration", type=float, default=30., help="simulated seconds, minimum 8")
    p.add_argument("--spawn", type=float, nargs=3, default=(-42., -94., 4.25), metavar=("X", "Y", "Z"))
    p.add_argument("--radius", type=float, default=1., help="maximum allowed XY distance from spawn in m")
    p.add_argument("--gzserver-pid", type=int)
    p.add_argument("--cohort", type=Path)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--reset-timeout", type=float, default=40., help="wall s per reset/readiness")
    p.add_argument("--wall-timeout", type=float, default=180., help="wall s per rollout")
    p.add_argument("--no-lidar", action="store_true", help="world must have its lidar disabled")
    p.add_argument("--drop-command", action="store_true", help="withhold the final commands to test watchdog")
    args = p.parse_args()
    if (args.duration < 8 or args.episodes < 1 or args.warmup < 0 or args.radius <= 0
            or not all(math.isfinite(i) for i in [args.radius, args.duration, *args.spawn])
            or min(args.reset_timeout, args.wall_timeout) <= 0):
        p.error("invalid episode settings or non-finite geometry")
    import rclpy
    from rclpy.node import Node
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        def emit(row):
            line = json.dumps(row, allow_nan=False, default=str)
            file.write(line + "\n")
            file.flush()
            print(line, flush=True)
        meta = {"kind": "run", **vars(args), "ros_domain": os.environ.get("ROS_DOMAIN_ID", ""),
                "gazebo_master": os.environ.get("GAZEBO_MASTER_URI", "")}
        records = [meta]
        emit(meta)
        rclpy.init(args=[])
        node = Node("wing_benchmark")
        bench = Bench(node, args)
        try:
            consecutive_failures = 0
            if args.cohort:
                if __package__:
                    from .cohort_sync import isolate, formal_barrier
                else:
                    from cohort_sync import isolate, formal_barrier
                isolate(bench, args.cohort, args.worker)
            for warmup, count in [(True, args.warmup), (False, args.episodes)]:
                if args.cohort and not warmup:
                    formal_barrier(bench, args.cohort, args.worker)
                for i in range(count):
                    row = bench.episode(i, warmup)
                    records.append(row)
                    emit(row)
                    consecutive_failures = 0 if row["ok"] else consecutive_failures + 1
                    if not row["ok"] and (warmup or consecutive_failures >= 3
                                          or row["error"].startswith("workspace bound exceeded")):
                        return 2
        finally:
            bench.command()
            node.destroy_node()
            rclpy.shutdown()
            emit(summarize(records))
    return 0 if all(row.get("ok", True) for row in records) else 2


if __name__ == "__main__":
    raise SystemExit(main())
