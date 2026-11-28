#!/usr/bin/env python3
"""Persistent, explicitly claimed SDK session; commands are never retried."""
import argparse
import math
import shlex
import threading
import time
import uuid


class LatchedFault(RuntimeError):
    """SDK 已锁存故障并撤销运动。"""


# 将终端命令转为具名参数；这里不依赖 ROS，便于直接阅读和检查输入。
def parse_command(line, prepared_id=0):
    words = shlex.split(line)
    if not words:
        raise ValueError("Empty command")
    name, args = words[0], words[1:]
    if name == "velocity":
        name = "set_velocity"
    fields = {"command": name}
    if name in ("start", "cancel"):
        if len(args) > 1:
            raise ValueError("Expected at most one operation ID")
        operation = 0
        if args:
            operation = int(args[0])
        elif name == "start":
            operation = prepared_id
        if not 0 < operation < 2**64:
            raise ValueError("A valid operation ID is required")
        fields["operation_id"] = operation
    elif name == "begin_calibration":
        if args != ["--clear-path"]:
            raise ValueError("Use begin_calibration --clear-path after confirming the steering path")
        fields["path_clear"] = True
    elif name == "capture_zero":
        if args != ["--forward"]:
            raise ValueError("Use capture_zero --forward after manually confirming forward alignment")
        fields["forward_aligned"] = True
    elif name == "bench_drive":
        if not args or args[0] != "--lifted" or len(args) < 2:
            raise ValueError("Use bench_drive --lifted controller:channel:rpm ...")
        fields["wheels_lifted"] = True
        fields["controllers"] = []
        fields["channels"] = []
        fields["drive_rpms"] = []
        for item in args[1:]:
            controller, channel, rpm = map(int, item.split(":"))
            if not 0 <= controller < 2**32 or channel not in (0, 1) or not -5 <= rpm <= 5:
                raise ValueError("Invalid bench mapping or rpm")
            fields["controllers"].append(controller)
            fields["channels"].append(channel)
            fields["drive_rpms"].append(rpm)
    else:
        counts = {"open_calibration": 0, "open": 0, "close": 0, "stop": 0, "halt": 0, "park": 0, "disable": 0,
                  "reset_fault": 0, "disable_steering": 0, "prepare": 5, "set_velocity": 5,
                  "set_steering": 4, "reference_angles": 4, "reference_pose": 1,
                  "enable_steering": 1, "steering_speed": 1, "motor_position": 2, "jog": 2}
        if name not in counts:
            raise ValueError("Unknown command")
        values = [float(value) for value in args]
        if name in ("prepare", "set_velocity") and len(values) == 3:
            values += [0.0, 0.0]
        if len(values) != counts[name] or not all(math.isfinite(value) for value in values):
            raise ValueError("Wrong number of arguments or non-finite value")
        if name in ("prepare", "set_velocity"):
            fields.update(vx_mps=values[0], vy_mps=values[1], yaw_rate_radps=values[2],
                          reference_x_m=values[3], reference_y_m=values[4])
        elif name == "set_steering":
            fields["steering_angles_rad"] = values
        elif name == "reference_angles":
            fields["reference_angles_deg"] = values
        elif name == "reference_pose":
            if not values[0].is_integer() or not 0 <= values[0] <= 6:
                raise ValueError("Pose must be an integer from 0 to 6")
            fields["pose"] = int(values[0])
        elif name in ("enable_steering", "steering_speed"):
            fields["motor_rpm"] = values[0]
        elif name in ("motor_position", "jog"):
            if not values[0].is_integer() or not 1 <= values[0] <= 4:
                raise ValueError("Select motor ID 1..4")
            fields["motor_id"] = int(values[0])
            if name == "motor_position":
                fields["absolute_deg"] = values[1]
            else:
                fields["delta_deg"] = values[1]
    return fields


def execute_line(client, line, prepared_id=0):
    if line == "calibrate --clear-path":
        for command in ("open_calibration", "begin_calibration --clear-path", "enable_steering 20"):
            operation = client.execute(parse_command(command))
        return operation
    return client.execute(parse_command(line, prepared_id))


def feedback_age_limit(snapshot, since=0.0):
    """按接收和发布时间取较保守的轮样本年龄上限。"""
    state, received = snapshot
    if state is None:
        return -1.0
    now = time.monotonic()
    elapsed = now - received
    stamp = state.published_at.sec + state.published_at.nanosec / 1e9
    published_age = time.time() - stamp
    if elapsed < 0 or published_age < -0.1 or received < since:
        return -1.0
    return min(0.5, now - since) - max(elapsed, published_age)


def make_client(args, node_prefix="chassis_client"):
    from rclpy.node import Node
    from chassis_ros.srv import Command, GetOperation
    from chassis_ros.msg import State

    # 终端仍使用文字命令；发送时统一转换为 srv 定义的命令常量。
    commands = {
        "claim": Command.Request.CLAIM,
        "claim_boot": Command.Request.CLAIM_BOOT,
        "release": Command.Request.RELEASE,
        "heartbeat": Command.Request.HEARTBEAT,
        "control_lost": Command.Request.CONTROL_LOST,
        "open": Command.Request.OPEN,
        "open_driving": Command.Request.OPEN_DRIVING,
        "open_calibration": Command.Request.OPEN_CALIBRATION,
        "close": Command.Request.CLOSE,
        "stop": Command.Request.STOP,
        "halt": Command.Request.HALT,
        "park": Command.Request.PARK,
        "disable": Command.Request.DISABLE,
        "reset_fault": Command.Request.RESET_FAULT,
        "prepare": Command.Request.PREPARE,
        "start": Command.Request.START,
        "cancel": Command.Request.CANCEL,
        "set_velocity": Command.Request.SET_VELOCITY,
        "set_steering": Command.Request.SET_STEERING,
        "reference_angles": Command.Request.REFERENCE_ANGLES,
        "reference_pose": Command.Request.REFERENCE_POSE,
        "begin_calibration": Command.Request.BEGIN_CALIBRATION,
        "enable_steering": Command.Request.ENABLE_STEERING,
        "disable_steering": Command.Request.DISABLE_STEERING,
        "steering_speed": Command.Request.STEERING_SPEED,
        "motor_position": Command.Request.MOTOR_POSITION,
        "jog": Command.Request.JOG,
        "capture_zero": Command.Request.CAPTURE_ZERO,
        "bench_drive": Command.Request.BENCH_DRIVE,
    }

    class Client(Node):
        def __init__(self):
            super().__init__(node_prefix + "_" + uuid.uuid4().hex[:8])
            self.control = self.create_client(Command, "/chassis/command")
            self.query = self.create_client(GetOperation, "/chassis/operation")
            self.owner = args.owner or uuid.uuid4().hex
            self.session = 0
            self.sequence = 0
            self.lock = threading.Lock()
            self.active = False
            self.lost = False
            self.timer = None
            self.pending = None
            self.heartbeat_fault = False
            self.pending_since = 0.0
            self.release_request = None
            self.lease = 1.0
            self.state = None
            self.received = self.fault_changed_at = 0.0
            self.claim_expires_ns = 0
            self.subscription = self.create_subscription(State, "/chassis/state", self.feedback, 10)

        def feedback(self, state):
            with self.lock:
                now = time.monotonic()
                if state.fault and (self.state is None or not self.state.fault or
                                    self.state.fault_message != state.fault_message or
                                    any(w.fault for w in state.drive_channels) or
                                    any(w.fault for w in state.steering_by_id)):
                    self.fault_changed_at = now
                self.state, self.received = state, now

        def snapshot(self):
            with self.lock:
                return self.state, self.received

        def fresh_state(self, snapshot=None):
            snapshot = self.snapshot() if snapshot is None else snapshot
            if feedback_age_limit(snapshot) < 0:
                raise TimeoutError("SDK state publication is stale or clocks differ")
            return snapshot[0]

        def checked_state(self, allow_fault=False, *, snapshot=None):
            state = self.fresh_state(snapshot)
            if state.owner != self.owner or state.session_id != self.session:
                raise RuntimeError("Control ownership lost")
            if state.fault and not allow_fault:
                raise RuntimeError(state.fault_message)
            return state

        def wait_state(self, seconds=2.0):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                state, received = self.snapshot()
                if state and received >= self.claimed_at and state.owner == self.owner and state.session_id == self.session:
                    try:
                        return self.checked_state(allow_fault=True, snapshot=(state, received))
                    except TimeoutError:
                        pass
                time.sleep(0.02)
            self.lose("No fresh state for this session")
            raise TimeoutError("No fresh state for this session")

        def query_operation(self, operation):
            request = GetOperation.Request()
            request.operation_id = operation
            return self.query.call_async(request)

        # 填写 ROS 请求。参数名与 srv 一致；未知参数名会被 Python 拒绝。
        def send(self, command, *, operation_id=0, revoke_session=None,
                 vx_mps=0.0, vy_mps=0.0, yaw_rate_radps=0.0,
                 reference_x_m=0.0, reference_y_m=0.0,
                 steering_angles_rad=(0.0, 0.0, 0.0, 0.0),
                 reference_angles_deg=(0.0, 0.0, 0.0, 0.0), pose=0,
                 motor_id=0, motor_rpm=0.0, absolute_deg=0.0, delta_deg=0.0,
                 path_clear=False, forward_aligned=False,
                 controllers=(), channels=(), drive_rpms=(), wheels_lifted=False):
            if revoke_session is not None and (command != "release" or not revoke_session):
                raise ValueError("迟到授权只能按原会话交权")
            with self.lock:
                self.sequence += 1
                request = Command.Request()
                request.owner = self.owner
                request.session_id = self.session if revoke_session is None else revoke_session
                request.request_id = self.sequence
                stamp = time.time_ns()
                request.issued_at.sec, request.issued_at.nanosec = divmod(stamp, 10**9)
                request.ttl_ms = 1000
                if command in ("claim", "claim_boot"):
                    self.claim_expires_ns = stamp + request.ttl_ms * 1_000_000
                request.command = commands[command]
                request.operation_id = operation_id
                request.vx_mps = vx_mps
                request.vy_mps = vy_mps
                request.yaw_rate_radps = yaw_rate_radps
                request.reference_x_m = reference_x_m
                request.reference_y_m = reference_y_m
                request.steering_angles_rad = list(steering_angles_rad)
                request.reference_angles_deg = list(reference_angles_deg)
                request.pose = pose
                request.motor_id = motor_id
                request.motor_rpm = motor_rpm
                request.absolute_deg = absolute_deg
                request.delta_deg = delta_deg
                request.path_clear = path_clear
                request.forward_aligned = forward_aligned
                request.controllers = list(controllers)
                request.channels = list(channels)
                request.drive_rpms = list(drive_rpms)
                request.wheels_lifted = wheels_lifted
                future = self.control.call_async(request)
                if revoke_session is None and command in ("stop", "release", "control_lost"):
                    self.release_request = command, future
                return future

        def lose(self, reason, report=True):
            was_lost = self.lost
            self.lost = True
            self.active = False
            if self.timer:
                self.timer.cancel()
            if report and not was_lost:
                self.get_logger().error(reason + "; control_lost requested, no automatic reconnect")
            if self.session and self.release_request is None:
                self.send("control_lost")

        def wait(self, future, seconds=3.0):
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            if not done.wait(seconds):
                self.lose("Service timeout; outcome unknown")
                raise TimeoutError("Request was not retried")
            return future.result()

        # 取得控制权后定时续约；续约失败结束本次会话，不自动重新接管。
        def heartbeat(self):
            if not self.active:
                return
            if self.pending is not None and not self.pending.done():
                if time.monotonic() - self.pending_since > self.lease / 2:
                    self.lose("Heartbeat response timeout")
                return
            if self.pending is not None:
                try:
                    response = self.pending.result()
                    if not response.accepted or response.session_id != self.session:
                        self.lose("Heartbeat rejected or session changed: " + response.message)
                        return
                    if response.fault_latched:
                        self.heartbeat_fault = True
                except Exception as error:
                    self.lose(str(error))
                    return
            self.pending = self.send("heartbeat")
            self.pending_since = time.monotonic()

        def claim(self):
            self.accept_claim(self.wait(self.send("claim")))

        def accept_claim(self, response):
            if not response.accepted:
                raise RuntimeError(response.message)
            with self.lock:
                self.release_request = None
                self.session = response.session_id
            self.pending = None
            self.heartbeat_fault = False
            self.claimed_at = time.monotonic()
            self.active = True
            self.set_lease(response.lease_ms)

        def set_lease(self, milliseconds):
            lease = milliseconds / 1000.0
            if lease <= 0:
                raise RuntimeError("Invalid server lease")
            self.lease = lease
            if self.timer:
                self.destroy_timer(self.timer)
            self.timer = self.create_timer(max(0.001, min(0.2, lease / 4)), self.heartbeat)

        # 所有操作端共用受理检查；撤销会话后仍可只读查询停止结果。
        def accept_command(self, command, response):
            releasing = command in ("stop", "release", "control_lost")
            if releasing:
                self.active = False
                if self.timer:
                    self.timer.cancel()
            if not response.accepted:
                with self.lock:
                    if command == "stop" and self.release_request and self.release_request[0] == "stop":
                        self.release_request = None
                raise RuntimeError(response.message)
            if command != "stop" and self.session and response.session_id != self.session:
                raise RuntimeError("Command receipt belongs to another session")
            operation = int(response.operation_id)
            if not operation and command not in ("release", "control_lost"):
                raise RuntimeError("Command accepted without operation ID")
            if releasing:
                self.session = 0
                if not operation and response.fault_latched:
                    raise RuntimeError("会话已交还，SDK 未连接，没有车轮反馈可确认停稳")
            elif response.lease_ms / 1000.0 != self.lease:
                self.set_lease(response.lease_ms)
            if not args.quiet:
                print(f"accepted: operation={operation}", flush=True)
            return operation

        def execute(self, fields, on_update=None):
            if self.lost or not self.active:
                raise RuntimeError("Session ended; restart client and explicitly claim a new session")
            response = self.wait(self.send(**fields))
            operation = self.accept_command(fields["command"], response)
            return self.wait_operation(operation, on_update, stopping=fields["command"] == "stop")

        # 停止确认只观察反馈，不续约、不重新接管，也不对新控制者发送全局停止。
        def wait_operation(self, operation, on_update=None, *, stopping=False):
            if not operation:
                return operation
            deadline = time.monotonic() + args.timeout
            completed_at = None
            while time.monotonic() < deadline:
                if self.lost and not stopping:
                    raise RuntimeError("Control session lost")
                if completed_at is None:
                    result = self.wait(self.query_operation(operation),
                                       seconds=min(3.0, deadline - time.monotonic()))
                    if result.progress in (0, 4, 5, 6):
                        raise RuntimeError(f"operation={operation} progress={result.progress}: {result.message}")
                    if result.progress == 3:
                        completed_at = time.monotonic()
                if on_update:
                    on_update()
                if self.lost and not stopping:
                    raise RuntimeError("Control session lost")
                if completed_at is not None and (not stopping or self.stopped_feedback(completed_at)):
                    if not args.quiet:
                        print(f"completed: operation={operation}", flush=True)
                    return operation
                time.sleep(0.05)
            if not stopping:
                self.lose("Operation deadline exceeded")
            raise TimeoutError("Operation did not complete; inspect actual stopped feedback")

        def stopped_feedback(self, since, snapshot=None):
            snapshot = self.snapshot() if snapshot is None else snapshot
            state = snapshot[0]
            max_age = feedback_age_limit(snapshot, since)
            return state is not None and state.stopped and bool(state.drive_channels) and all(
                wheel.valid and 0 <= wheel.age_s <= max_age and
                math.isfinite(wheel.motor_rpm) and abs(wheel.motor_rpm) <= 0.5
                for wheel in state.drive_channels)

        def release(self):
            self.active = False
            if self.timer:
                self.timer.cancel()
            if not self.session and self.release_request is None:
                return None
            # 复用失联时已发出的撤销请求，避免重发到已结束的会话。
            if self.release_request is None:
                self.send("control_lost" if self.lost else "release")
            command, future = self.release_request
            response = self.wait(future)
            operation = self.accept_command(command, response)
            self.wait_operation(operation, stopping=True)
            return response

    return Client()


def run(args):
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    client = make_client(args)
    def spin():
        from rclpy.executors import ExternalShutdownException
        try:
            rclpy.spin(client)
        except ExternalShutdownException:
            pass

    spin_thread = threading.Thread(target=spin, daemon=True)
    spin_thread.start()
    try:
        if not client.control.wait_for_service(timeout_sec=3) or not client.query.wait_for_service(timeout_sec=3):
            raise RuntimeError("SDK services not available")
        if args.stop:
            client.active = True
            client.execute(parse_command("stop"))
            return
        client.claim()
        print("Session claimed. Devices remain closed until you enter open.", flush=True)
        print("Commands: open, prepare/velocity vx vy wz [refx refy], start [id], park, stop, close, quit", flush=True)
        print("Quick calibration: calibrate --clear-path; then jog ID DEG; close when finished.", flush=True)
        print("Calibration: begin_calibration --clear-path, enable_steering 20, jog ID DEG, "
              "motor_position ID ABS_DEG, capture_zero --forward, disable_steering", flush=True)
        prepared_id = 0
        while client.active and not client.lost:
            line = input("chassis> ").strip()
            if line in ("quit", "exit"):
                break
            if not line:
                continue
            try:
                fields = {"command": "calibrate"} if line == "calibrate --clear-path" else parse_command(line, prepared_id)
                operation = execute_line(client, line, prepared_id)
                if fields["command"] == "prepare":
                    prepared_id = operation
                elif fields["command"] not in ("start",):
                    prepared_id = 0
            except (ValueError, RuntimeError) as error:
                print(error, flush=True)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        try:
            response = client.release()
            if response:
                message = "Stop confirmed" if response.operation_id else "SDK already closed"
                print(f"{message}; control session released.", flush=True)
        except Exception as error:
            print(f"exit stop unconfirmed: {error}", flush=True)
        rclpy.try_shutdown()
        spin_thread.join(timeout=2)
        client.destroy_node()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(quiet=False)
    parser.add_argument("--owner", default="", help="display/control owner token; defaults to a fresh UUID")
    parser.add_argument("--stop", action="store_true", help="priority stop without claiming control, then wait for its operation")
    parser.add_argument("--timeout", type=float, default=30.0, help="operation wait deadline in seconds")
    arguments = parser.parse_args()
    if not math.isfinite(arguments.timeout) or arguments.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    run(arguments)
