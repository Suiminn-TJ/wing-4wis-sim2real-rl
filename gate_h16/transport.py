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
KINDS = {"set_velocity": "V", "halt": "H", "set_steering": "Z", "release": "R", "control_lost": "L", "reset_fault": "X"}


class SimClock:
    def __init__(self):
        self.now = 0.0
        self.origin_ns = 1_700_000_000_000_000_000

    def next_generation(self, start):
        # A rewind must not resurrect valid pre-reset timestamps on the new service.
        self.origin_ns = self.time_ns() + 2_100_000_001 - round(start*1e9)
        self.now = start

    def at_ns(self, sim_s):
        return self.origin_ns + round(sim_s*1e9)

    def monotonic(self):
        return self.now

    def time_ns(self):
        return self.at_ns(self.now)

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


class Service:
    """One service handle belongs to one world. Delayed responses use the physics clock."""
    def __init__(self, bus, call):
        self.bus = bus
        self.call = call
        self.response_delay_s = 0.  # Controlled offline fault injection; no delay by default.

    def call_async(self, request):
        response = self.call(request)
        if not self.response_delay_s or not self.bus.active:
            return resolved(response)
        future = Future()
        self.bus.pending[future] = (self.bus.clock.now+self.response_delay_s, response)
        return future

    def remove_pending_request(self, future):
        # A removed ROS pending call can no longer deliver a reply. It cannot undo
        # an already executed service request; the session/TTL protocol handles that.
        self.bus.pending.pop(future, None)


def transport_client(module, bus, owner=None):
    """Bind only make_client's ROS imports to this instance's transport."""
    class Node:
        def __init__(self, _name):
            pass

        def create_client(self, _type, name):
            call = bus.command if name == "/chassis/command" else bus.query
            return Service(bus, call)

        def create_subscription(self, _type, _name, callback, _depth):
            bus.subscribers.append(callback)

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
    client = factory(NS(owner=owner or bus.name, quiet=True))
    client.events = bus.events
    return client


class Bus:
    def __init__(self, clock, generation, events):
        self.clock, self.generation, self.events = clock, generation, events
        self.name = f"wing-gate-{generation}-{uuid4().hex}"
        self.owner = self.sequence = self.op = self.revoked = 0
        self.owner_name = ""
        self.counter = 0
        self.kind, self.args = "I", ()
        self.results = {}
        self.pending = {}
        self.active = self.boot_claim_available = True
        self.row = self.confirmed_from = None
        self.subscribers = []
        self.last_feedback_seq = -1
        self.quiet_from = None
        self.last_lease = self.last_command = clock.now
        self.releasing = False
        self.fault_reason = ""

    def retire(self):
        self.active = False
        for future in self.pending:
            if not future.done():
                future.set_exception(ConnectionError("service epoch retired"))
        self.pending.clear()
        self.subscribers.clear()

    @property
    def wire_owner(self):
        return self.revoked if self.releasing else self.owner

    def identifier(self):
        self.counter += 1
        return self.generation << 32 | self.counter

    def query(self, request):
        progress, message = self.results.get(request.operation_id, (0, "unknown operation or prior generation"))
        if not self.active:
            progress, message = 0, "service epoch retired"
        return GetOperation.Response(progress=progress, message=message,
                                     fault_latched=bool(self.row and self.row.fault))

    def start_operation(self, kind, args=()):
        if self.op and self.results.get(self.op,(0,))[0] in (1,2):
            self.results[self.op] = (4, "superseded")
        self.kind, self.op, self.args = kind, self.identifier(), args
        self.results[self.op] = (1, "accepted")
        self.last_command = self.clock.now
        self.confirmed_from = self.quiet_from = None

    def revoke(self, kind):
        old = self.owner
        self.start_operation(kind)
        self.releasing = True
        self.revoked = 0 if kind=="S" else old
        self.owner = self.sequence = 0
        self.owner_name = ""
        if kind=="L":
            self.fault_reason = "Control lost; explicit reset and new command required"
        return old

    def command(self, r):
        name = COMMANDS.get(r.command)
        reply = Command.Response(accepted=False, message="invalid service epoch, session, sequence or TTL",
                                 operation_id=0, fault_latched=bool(self.row and self.row.fault),
                                 lease_ms=1000, session_id=0)
        issued = r.issued_at.sec*10**9+r.issued_at.nanosec
        age = self.clock.time_ns()-issued
        if (not self.active or self.row is None or not r.owner or len(r.owner)>128 or not r.request_id
                or issued<=0 or r.issued_at.nanosec>=10**9 or not 1<=r.ttl_ms<=2000
                or not -100_000_000<=age<=r.ttl_ms*10**6):
            return reply
        self.expire_lease()
        session = self.owner
        if name=="stop":
            self.boot_claim_available = False
            self.revoke("S")
            reply.operation_id = self.op
        elif name in ("claim","claim_boot"):
            if self.owner or r.session_id:
                return reply
            if name=="claim_boot" and (not self.boot_claim_available or self.row.fault or not self.row.stopped):
                return reply
            self.owner_name, self.owner = r.owner, self.identifier()
            self.sequence = r.request_id
            self.boot_claim_available = False
            if not self.releasing:
                self.kind, self.op, self.args = "C", 0, ()
            reply.session_id = self.owner
        else:
            if not self.owner or r.session_id!=self.owner or r.owner!=self.owner_name or r.request_id<=self.sequence:
                return reply
            self.sequence = r.request_id
            reply.session_id = self.owner
            if name in ("release","control_lost"):
                # A new generic maintenance claim is allowed while the old STOP
                # operation is settling. Releasing that as-yet-unapplied claim must
                # not cancel the former owner's physical stop.
                if self.releasing:
                    self.owner = self.sequence = 0
                    self.owner_name = ""
                else:
                    self.revoke(KINDS[name])
                reply.operation_id = self.op
            elif name=="heartbeat":
                pass
            elif name in KINDS and not self.releasing:
                if self.row.fault and name not in ("reset_fault","halt"):
                    reply.message = "fault latched; motion prohibited"
                    return reply
                if name=="reset_fault":
                    if self.row.owner!=self.owner or not self.row.stopped or self.row.get("wheel_fault_mask",0):
                        reply.message = "maintenance reset requires healthy stationary wheels in the active session"
                        return reply
                    # RESET is exposed only to the explicit H16 maintenance path.
                    if not self.row.fault:
                        reply.message = "no latched fault to reset"
                        return reply
                if name=="set_steering" and (list(r.steering_angles_rad)!=[0.0]*4 or not self.row.stopped):
                    reply.message = "only stopped zero-angle operation is available"
                    return reply
                if name in ("set_velocity","set_steering") and self.row.owner!=self.owner:
                    reply.message = "physical claim has not latched"
                    return reply
                args = ()
                if name=="set_velocity":
                    args = (r.vx_mps,r.vy_mps,r.yaw_rate_radps,r.reference_x_m,r.reference_y_m)
                    if not all(map(math.isfinite,args)):
                        return reply
                self.start_operation(KINDS[name],args)
                reply.operation_id = self.op
            else:
                return reply
        self.last_lease = self.clock.now
        reply.accepted = True
        reply.message = "session revoked; physical stop pending" if name=="stop" else "accepted"
        if name not in ("set_velocity","heartbeat"):
            self.events.append(dict(t=self.clock.now,command=name,op=reply.operation_id,
                                    session=reply.session_id,prior_session=session,issuer=r.owner))
        return reply

    def expire_lease(self):
        if self.owner and self.clock.now-self.last_lease>=1.0:
            old = self.revoke("L")
            self.events.append(dict(t=self.clock.now,command="lease_expired",op=self.op,session=old))

    def observe(self, row):
        if not self.active:
            raise ValueError("retired feedback epoch")
        if (row.get("generation",self.generation)!=self.generation or
                "seq" in row and row.seq<=self.last_feedback_seq):
            raise ValueError("duplicate or old-world physical feedback")
        self.row = row
        self.last_feedback_seq = row.get("seq",self.last_feedback_seq)
        self.expire_lease()
        if self.kind=="V" and self.clock.now-self.last_command>1.0:
            self.start_operation("H")
        if self.kind=="C" and row.owner==self.owner:
            self.kind = "I"
        healthy_drive = not (row.get("wheel_fault_mask",0)&0xf0)
        sampled = row.get("wheel_sample_t",row.t)
        age = self.clock.now-sampled
        valid = math.isfinite(age) and age>=0.
        slow = healthy_drive and valid and age<=.5 and all(math.isfinite(v) and abs(v)<=.5 for v in row.rpm)
        still = slow and row.stopped
        if self.kind in ("S","R","L","X") and row.operation==self.op and slow and sampled>=self.last_command:
            if self.quiet_from is None:
                self.quiet_from = sampled
        else:
            self.quiet_from = None
        stop_proven = still and self.quiet_from is not None and sampled-self.quiet_from>=.2-1e-9
        if self.op and self.results.get(self.op,(0,))[0] in (1,2):
            if row.fault and self.kind not in ("R","S","L","X","H"):
                self.results[self.op] = (5, "driver fault")
            elif row.operation==self.op:
                self.results[self.op] = (2, "executing")
                if self.releasing and row.owner==0 and stop_proven:
                    self.finish()
                    self.releasing = False
                    self.revoked = 0
                    self.kind, self.args = ("C" if self.owner else "I"), ()
                elif self.kind=="X" and not row.fault and stop_proven and not row.get("wheel_fault_mask",0):
                    self.finish()
                    self.fault_reason = ""
                    # The native ticket has completed; do not submit another RESET.
                    self.kind, self.args = "I", ()
                elif self.kind=="Z":
                    reached = row.get("z_active") is not False and still and all(abs(a)<=math.radians(1) for a in row.angles)
                    if not reached:
                        self.confirmed_from = None
                    elif self.confirmed_from is None:
                        self.confirmed_from = row.t
                    elif row.t-self.confirmed_from>=.2-1e-9:
                        self.finish()
                elif self.kind=="V" or self.kind=="H" and still:
                    self.finish()
        # Publish actual sample ages and device bits. A global control-lost latch is
        # not an alarm on eight devices. A freshly republished old sample stays old.
        fault_bits = row.get("wheel_fault_mask",0)
        stamp = divmod(self.clock.at_ns(row.t),10**9)
        steer = [SteeringFeedback(id=i+1,absolute_deg=-math.degrees(row.angles[p]),angle_rad=-row.angles[p],
                        valid=valid,calibrated=True,fault=int(bool(fault_bits&(1<<p))),
                        enabled=True,age_s=max(0.,age)) for i,p in enumerate((1,0,2,3))]
        drive = [DriveFeedback(controller=i//2,channel=i%2,motor_rpm=row.rpm[p]*sign,
                        fault=int(bool(fault_bits&(1<<(p+4)))),enabled=True,valid=valid,age_s=max(0.,age))
                 for i,(p,sign) in enumerate(((2,-1),(3,1),(1,1),(0,-1)))]
        pending = self.results.get(self.op,(0,))[0] in (1,2)
        phase = 6 if row.fault else (2 if self.kind=="Z" and pending else
                         1 if self.kind in ("H","R","L","S","X") and pending else 4 if not row.stopped else 3)
        fault_message = (self.fault_reason or "physics actuator fault") if row.fault else ""
        state = State(published_at=Time(sec=stamp[0],nanosec=stamp[1]),phase=phase,mode=1,
                            owner=self.owner_name,session_id=self.owner,velocity_stream=True,
                            steering_by_id=steer,drive_channels=drive,stopped=row.stopped,
                            fault=row.fault,fault_message=fault_message)
        for subscriber in self.subscribers:
            subscriber(state)
        for future,(deadline,response) in list(self.pending.items()):
            if self.clock.now>=deadline:
                self.pending.pop(future)
                if not future.done():
                    future.set_result(response)

    def finish(self):
        self.results[self.op] = (3, "completed")
        if self.kind!="V":
            self.events.append(dict(t=self.clock.now,completed=self.kind,op=self.op,session=self.wire_owner))
