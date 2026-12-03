"""Trusted lockstep service endpoint driving MuJoCo through the released SDK stream and H16."""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path

import yaml

from .h16_messages import ROOT, install
install()
from gate_scene.geometry import entry, TAG_YAW
from gate_b.plant import ActuatorSession
from gate_h16.transport import SimClock, frozen_modules

Four = ct.c_double * 4
Five = ct.c_double * 5
ZERO4 = (0.,) * 4
ZERO5 = (0.,) * 5


@lru_cache(maxsize=1)
def stream_library():
    import fcntl
    import hashlib
    import os
    import subprocess
    from shutil import which
    compiler = which("c++") or str(Path.home()/".local/wing-sim/bin/x86_64-conda-linux-gnu-c++")
    sdk = ROOT / "vendor/chassis_sdk"
    sim = ROOT / "src/wing_nav_chassis_sim/src"
    src = [Path(__file__).with_name("h16_stream.cpp"), sdk / "src/kinematics.cpp", sdk / "src/stream.cpp"]
    deps = [sim / "chassis_sim_control.hpp", *src, *(sdk / "include/chassis_sdk").glob("*.hpp")]
    identity = hashlib.sha256(subprocess.check_output([compiler, "--version"]))
    for dep in sorted(deps):
        identity.update(str(dep.relative_to(ROOT)).encode()+b"\0"+dep.read_bytes())
    folder = ROOT / "build/wing-mj/v2" / identity.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    so = folder / "h16-stream.so"
    with (folder / "h16-stream.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.exists():
            temp = so.with_suffix(f".{os.getpid()}.so")
            try:
                subprocess.run([compiler,"-std=c++17","-O2","-fPIC","-shared","-I",str(sdk/"include"),
                                "-I",str(sim),*map(str,src),"-o",str(temp)],check=True)
                temp.replace(so)
            finally:
                temp.unlink(missing_ok=True)
    lib = ct.CDLL(str(so))
    arr = ct.POINTER(ct.c_double)
    for name, args, ret in (("create", [arr],ct.c_void_p), ("destroy",[ct.c_void_p],None),
                            ("reset",[ct.c_void_p,arr,arr,ct.c_int],None),
                            ("step",[ct.c_void_p,arr,arr,arr,ct.c_double,arr,arr],ct.c_int)):
        fn = getattr(lib, "wing_stream_" + name)
        fn.argtypes, fn.restype = args, ret
    return lib


class LocalWire:
    """Mirrors GateProfile's ticket checks, stop confirmation and physical references."""
    def __init__(self, physics, sensors, surface, cfg):
        self.physics, self.sensors, self.surface = physics, sensors, surface
        self.cfg = cfg
        stream, operator = cfg["stream"], cfg["operator"]
        params = [stream["steering_rate_rpm"], stream["drive_acceleration_rpmps"],
                  stream["drive_deceleration_rpmps"],stream["tracking_error_limit_rad"],
                  cfg["drive"]["max_motor_rpm"],operator["max_linear_mps"],
                  operator["max_yaw_radps"], cfg["steering"]["tracking_timeout_ms"]]
        for key in ("FL","FR","RL","RR"):
            w = cfg["wheels"][key]
            params.extend([w["x_m"],w["y_m"],w["radius_m"],w["motor_per_wheel_ratio"],
                           w["steering_range"]["minimum_rad"],w["steering_range"]["maximum_rad"]])
        self.lib = stream_library()
        self.handle = self.lib.wing_stream_create((ct.c_double*len(params))(*params))
        self.generation, self.now = 0, .02
        self.next_domain = None
        x,y = entry(physics.angle)
        self.frame = physics.reset(x,y,TAG_YAW)
        self.invalidate()

    def invalidate(self):
        self.generation += 1
        self.seq = self.owner = self.op = self.stop_ticket = 0
        self.discrete = self.fault = self.braking = False
        self.stationary_since = self.last_receipt = None
        self.confirmed = False
        self.wheel_fault_mask = 0
        self.angle_ref, self.drive_ref = tuple(self.frame.angles), ZERO4
        self.lib.wing_stream_reset(self.handle, Four(*self.frame.angles), Four(*self.frame.rpm), 0)

    def fresh_ticket(self, ticket):
        return ticket >> 32 == self.generation and ticket & 0xffffffff and ticket > self.stop_ticket

    def recv(self, _size):
        f = self.frame
        self.seq += 1
        # Bits 0..3 identify the steering devices, 4..7 the drive devices,
        # matching Gazebo GateProfile's per-wheel feedback contract.
        self.wheel_fault_mask = 0
        for i, (angle, rpm) in enumerate(zip(f.angles, f.rpm, strict=True)):
            if not math.isfinite(angle) or abs(angle) > 1.7453292521 + 1e-6:
                self.wheel_fault_mask |= 1 << i
            if not math.isfinite(rpm):
                self.wheel_fault_mask |= 1 << (4+i)
        still = all(math.isfinite(rpm) and abs(rpm) <= .5 for rpm in f.rpm)
        quiet = still and not self.wheel_fault_mask and (not self.braking or not any(self.drive_ref))
        valid_time = math.isfinite(self.now) and self.now >= 0 and (
            self.last_receipt is None or self.now >= self.last_receipt)
        if not (quiet and valid_time):
            self.stationary_since = None
        elif (self.stationary_since is None or self.last_receipt is None
              or self.now - self.last_receipt > .020 + 1e-9):
            self.stationary_since = self.now
        if valid_time:
            self.last_receipt = self.now
        self.confirmed = (self.stationary_since is not None and
                          self.now - self.stationary_since >= .2 - 1e-9)
        if self.braking == "X" and self.confirmed:
            self.fault = self.braking = False
            self.lib.wing_stream_reset(self.handle, Four(*f.angles), Four(*f.rpm), 0)
        self.sensors.capture(f,self.now,self.generation)
        masks = "".join(format(v,"x") for v in f.contact_masks) or "-"
        values = (self.generation,self.seq,self.now,int(self.fault),int(self.confirmed),
                  self.owner,self.op,masks,*f.angles,*f.rpm,*f.pose,*f.steer_rates,
                  int(self.discrete),*self.drive_ref,*self.angle_ref,self.wheel_fault_mask)
        return " ".join(map(str, values)).encode("ascii")

    def sendall(self, data):
        gen, seq, owner, ticket, kind, *values = data.decode("ascii").split()
        gen, seq, owner, ticket = map(int,(gen,seq,owner,ticket))
        args = tuple(map(float,values))
        f = self.frame
        goal = ZERO5
        if (gen,seq) != (self.generation,self.seq):
            self.discrete = False
        elif kind == "B" and not self.owner and self.confirmed and not self.fault:
            x,y,z,yaw,*angles = args
            if self.next_domain is not None:
                self.physics.set_domain(*self.next_domain)
                self.next_domain = None
            self.frame = self.physics.reset(x,y,yaw,angles,seat_above_skin_m=z-self.surface.height(x,y))
            self.invalidate()
            self.now = round(self.now+.02,9)
            return
        elif kind in ("S","L","R"):
            owner_ok = kind != "R" or owner >> 32 == self.generation and owner and self.owner in (0,owner)
            if owner_ok and self.fresh_ticket(ticket):
                self.stop_ticket = self.op = ticket
                self.owner, self.discrete, self.braking = 0, False, kind
                self.stationary_since, self.confirmed = None, False
                self.fault |= kind == "L"
                self.lib.wing_stream_reset(self.handle,Four(*f.angles),Four(*f.rpm),int(not self.fault))
        elif kind == "C":
            if not self.owner and not self.wheel_fault_mask and self.fresh_ticket(owner) and (not self.braking or self.confirmed) and (not self.fault or self.confirmed) and all(math.isfinite(v) and abs(v)<=.5 for v in f.rpm):
                self.owner, self.braking = owner, False
        elif kind == "X" and self.fault and owner and owner == self.owner and self.confirmed and not self.wheel_fault_mask and self.fresh_ticket(ticket):
            self.braking, self.stop_ticket, self.op = kind, ticket, ticket
            self.stationary_since, self.confirmed = None, False
            self.lib.wing_stream_reset(self.handle,Four(*f.angles),Four(*f.rpm),0)
        elif not self.braking and self.owner and owner == self.owner and not self.fault:
            if kind in ("V","H","Z") and self.fresh_ticket(ticket) and ticket >= self.op:
                if kind == "Z" and self.op == ticket:
                    self.discrete = self.discrete or self.confirmed
                elif kind in ("H","Z") and self.op != ticket:
                    self.stationary_since, self.confirmed, self.discrete = None, False, False
                    self.lib.wing_stream_reset(self.handle,Four(*f.angles),Four(*f.rpm),1)
                elif kind == "V":
                    if self.discrete:
                        self.lib.wing_stream_reset(self.handle,Four(*f.angles),Four(*f.rpm),0)
                    self.discrete, goal = False, args
                self.op = ticket
            else:
                self.discrete = False
        if self.discrete:
            self.angle_ref = self.drive_ref = ZERO4
        elif self.fault:
            self.drive_ref = ZERO4
            self.angle_ref = tuple(f.angles)
        else:
            angle, drive = Four(), Four()
            rc = self.lib.wing_stream_step(self.handle, Five(*goal), Four(*f.angles),
                                           Four(*f.rpm), self.now,angle,drive)
            self.fault = bool(rc)
            self.angle_ref, self.drive_ref = tuple(angle), tuple(drive) if not rc else ZERO4
        self.frame = self.physics.step(self.angle_ref,self.drive_ref,centering=self.discrete, faulted=self.fault)
        self.now = round(self.now + .020,9)

    def close(self):
        if self.handle:
            self.lib.wing_stream_destroy(self.handle)
            self.handle = None


class LocalSession(ActuatorSession):
    def __init__(self, physics, sensors, surface):
        cfg = yaml.safe_load((ROOT/"vendor/chassis_sdk/config/chassis.rk3588.yaml").read_text())
        self.clock = SimClock()
        self.namespace,self.module,self.controller_type,self.sticks_type = frozen_modules(self.clock)
        self.socket = LocalWire(physics,sensors,surface,cfg)
        self.generation = self.last_switch = self.row = self.bus = self.client = self.control = None
        self.pending = False
        self.events = []
        self.tuning = (cfg["operator"]["max_linear_mps"],cfg["operator"]["max_yaw_radps"],
                       cfg["wheels"]["FL"]["x_m"],cfg["wheels"]["FL"]["y_m"])
