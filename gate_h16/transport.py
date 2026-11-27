"""Simulation service boundary for the frozen SDK client. All ages are sim seconds."""
import builtins
from concurrent.futures import Future
from importlib import import_module, util
from pathlib import Path
import math
import sys
from types import FunctionType, SimpleNamespace as NS
from uuid import uuid4
from builtin_interfaces.msg import Time
from chassis_ros.msg import DriveFeedback, State, SteeringFeedback
from chassis_ros.srv import Command, GetOperation

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "vendor/h16"
KINDS = {"set_velocity": "V", "halt": "H", "set_steering": "Z", "release": "R", "control_lost": "R"}


class SimClock:
    now = 0.0
    def monotonic(self):
        return self.now

    def time_ns(self):
        return 1_700_000_000_000_000_000 + round(self.now * 1e9)

    def time(self):
        return self.time_ns() / 1e9


class Timer:
    def __init__(self, seconds, callback, now):
        self.period, self.callback, self.next = seconds, callback, now + seconds
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def advance(self, now):
        if not self.cancelled and now + 1e-9 >= self.next:
            self.next = now + self.period
            self.callback()


COMMANDS = {value: name.lower() for name in dir(Command.Request)
            if name.isupper() and isinstance((value := getattr(Command.Request, name)), int)}


def resolved(value):
    future = Future()
    future.set_result(value)
    return future


def frozen_modules(clock):
    name = "_wing_h16_" + uuid4().hex
    folder = FROZEN / "chassis_tools"
    spec = util.spec_from_file_location(name, folder / "__init__.py", submodule_search_locations=[str(folder)])
    mod = util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    client, stream, control, inputs = (import_module(name + suffix) for suffix in
                                        (".client", ".stream", ".h16.control", ".h16.input"))
    for module in (client, stream, control):
        module.time = clock
    return name, client, control.H16Control, inputs.H16Controls


def transport_client(module, bus):
    """Bind only make_client's ROS imports to this instance's transport."""
    class Node:
        def __init__(self, _name):
            pass

        def create_client(self, _type, name):
            call = bus.command if name == "/chassis/command" else bus.query
            return NS(call_async=lambda r: resolved(call(r)))

        def create_subscription(self, _type, _name, callback, _depth):
            bus.feedback = callback

        def create_timer(self, seconds, callback):
            return Timer(seconds, callback, bus.clock.now)

        def destroy_timer(self, timer):
            timer.cancel()

        def get_logger(self):
            return NS(error=lambda message: bus.events.append(dict(t=bus.clock.now, error=message)))

    imports = {"rclpy.node": NS(Node=Node)}
    def scoped_import(name, *args, **kwargs):
        if name in imports:
            return imports[name]
        return builtins.__import__(name, *args, **kwargs)
    local_builtins = dict(vars(builtins), __import__=scoped_import)
    context = dict(vars(module), __builtins__=local_builtins)
    factory = FunctionType(module.make_client.__code__, context, "make_client", module.make_client.__defaults__)
    client = factory(NS(owner=bus.name, quiet=True))
    client.events = bus.events
    return client


class Bus:
    def __init__(self, clock, generation, events):
        self.clock, self.generation, self.events = clock, generation, events
        self.name = f"wing-gate-{generation}-{uuid4().hex}"
        self.owner = self.counter = self.sequence = self.op = 0
        self.kind, self.args = "I", ()
        self.results = {}
        self.row = None
        self.feedback = None
        self.confirmed_from = None
        self.last_lease = self.last_command = clock.now
        self.releasing = False

    def identifier(self):
        self.counter += 1
        return self.generation << 32 | self.counter

    def query(self, request):
        progress, message = self.results.get(request.operation_id, (0, "unknown operation or prior generation"))
        return GetOperation.Response(progress=progress, message=message, fault_latched=self.row.fault)

    def command(self, r):
        name = COMMANDS.get(r.command)
        reply = Command.Response(accepted=False, message="invalid session, sequence or TTL", operation_id=0,
                   fault_latched=self.row.fault, lease_ms=1000, session_id=self.owner)
        age_ns = self.clock.time_ns() - (r.issued_at.sec * 10**9 + r.issued_at.nanosec)
        if (r.owner != self.name or not 0 <= age_ns <= r.ttl_ms * 10**6
                or not 1 <= r.ttl_ms <= 2000 or r.request_id <= self.sequence):
            return reply
        if name in ("claim", "claim_boot") and not self.owner and not r.session_id and self.row.stopped:
            self.owner = self.identifier()
            self.kind, self.op, self.args = "C", 0, ()
            self.last_lease = self.clock.now
        elif self.owner and r.session_id == self.owner and not self.releasing:
            if name == "heartbeat":
                self.last_lease = self.clock.now
            elif name in KINDS:
                if name == "set_steering" and (list(r.steering_angles_rad) != [0.0]*4 or not self.row.stopped):
                    reply.message = "only stopped zero-angle operation is available"
                    return reply
                if name == "set_velocity":
                    args = (r.vx_mps,r.vy_mps,r.yaw_rate_radps,r.reference_x_m,r.reference_y_m)
                    if not all(map(math.isfinite, args)):
                        return reply
                else:
                    args = ()
                if self.op and self.results[self.op][0] in (1,2):
                    self.results[self.op] = (4, "superseded")
                self.kind, self.op, self.args = KINDS[name], self.identifier(), args
                self.results[self.op] = (1, "accepted")
                self.releasing = self.kind == "R"
                self.confirmed_from = None
                self.last_command = self.clock.now
                reply.operation_id = self.op
            else:
                return reply
        else:
            return reply
        self.sequence = r.request_id
        reply.accepted, reply.message, reply.session_id = True, "accepted", self.owner
        if name not in ("set_velocity", "heartbeat"):
            self.events.append(dict(t=self.clock.now, command=name, op=self.op, session=self.owner))
        return reply

    def observe(self, row):
        self.row = row
        if self.owner and not self.releasing and self.clock.now-self.last_lease > 1.0:
            self.kind, self.args, self.releasing = "R", (), True
            self.op = self.identifier()
            self.results[self.op] = (1, "lease expired; releasing")
        if self.kind == "V" and self.clock.now-self.last_command > 1.0:
            self.kind, self.args = "H", ()
        if self.kind == "C" and row.owner == self.owner:
            self.kind = "I"
        if self.op and self.results.get(self.op, (0,))[0] in (1,2):
            if row.fault:
                self.results[self.op] = (5, "driver fault")
            elif self.releasing and row.owner == 0 and row.stopped:
                self.finish()
                self.releasing = False
                self.owner = 0
                self.kind, self.args = "I", ()
            elif row.operation == self.op:
                self.results[self.op] = (2, "executing")
                if self.kind == "Z":
                    reached = row.get("z_active") is not False and row.stopped and all(abs(a) <= math.radians(1) for a in row.angles)
                    if not reached:
                        self.confirmed_from = None
                    elif self.confirmed_from is None:
                        self.confirmed_from = row.t
                    elif row.t-self.confirmed_from >= 0.2-1e-9:
                        self.finish()
                elif self.kind == "V" or (self.kind == "H" and row.stopped):
                    self.finish()
        stamp = divmod(self.clock.time_ns(), 10**9)
        # Frozen YAML: steering ID order FR, FL, RL, RR, signs are all negative.
        steer = [SteeringFeedback(id=i+1, absolute_deg=-math.degrees(row.angles[p]),
                    angle_rad=-row.angles[p], valid=True, calibrated=True,
                    fault=int(row.fault), enabled=True, age_s=0.0) for i,p in enumerate((1,0,2,3))]
        # Controller/channel order RL, RR, FR, FL; motor signs are applied exactly once.
        drive = [DriveFeedback(controller=i//2, channel=i%2, motor_rpm=row.rpm[p]*sign,
                    fault=int(row.fault), enabled=True, valid=True, age_s=0.0)
                 for i,(p,sign) in enumerate(((2,-1),(3,1),(1,1),(0,-1)))]
        pending = self.results.get(self.op,(0,))[0] in (1,2)
        phase = 6 if row.fault else (2 if self.kind=="Z" and pending else
                 1 if self.kind in ("H","R") and pending else 4 if not row.stopped else 3)
        self.feedback(State(published_at=Time(sec=stamp[0],nanosec=stamp[1]), phase=phase, mode=1,
                         owner=self.name if row.owner else "", session_id=row.owner, velocity_stream=True,
                         steering_by_id=steer, drive_channels=drive, stopped=row.stopped,
                         fault=row.fault, fault_message="physics actuator fault" if row.fault else ""))

    def finish(self):
        self.results[self.op] = (3, "completed")
        if self.kind != "V":
            self.events.append(dict(t=self.clock.now, completed=self.kind, op=self.op, session=self.owner))
