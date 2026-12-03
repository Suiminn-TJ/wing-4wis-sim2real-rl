"""Trusted simulator endpoint. Do not expose this private scorer/fixture socket to policies."""
import math
import socket
import sys
import yaml

from .transport import Bus, ROOT, SimClock, frozen_modules, transport_client


class Sample(dict):
    __getattr__ = dict.__getitem__


class Session:
    def __init__(self, path, timeout=12):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.socket.settimeout(timeout)
        self.socket.connect(str(path))
        import os
        if os.environ.get("WING_GOLDEN_NATIVE_CLOCK"):
            import select
            import subprocess
            import time
            # gz world publishes a one-way transport command. A zero exit status
            # does not prove that the paused world received it. The first actual
            # H16 frame is the acknowledgement; leave it queued for read().
            deadline = time.monotonic() + timeout
            while not select.select([self.socket], [], [], 0)[0]:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("paused Gazebo never produced its first real H16 sample")
                subprocess.run(["gz", "world", "-p", "0"], check=True, timeout=min(8, remaining))
                if select.select([self.socket], [], [], min(.25, remaining))[0]:
                    break
        self.clock = SimClock()
        self.namespace, self.module, self.controller_type, self.sticks_type = frozen_modules(self.clock)
        self.generation = None
        self.last_switch = None
        self.row = self.bus = self.client = self.control = None
        self.pending = False
        self.events = []
        cfg = yaml.safe_load((ROOT / "vendor/chassis_sdk/config/chassis.rk3588.yaml").read_text())
        self.tuning = (cfg["operator"]["max_linear_mps"], cfg["operator"]["max_yaw_radps"],
                       cfg["wheels"]["FL"]["x_m"], cfg["wheels"]["FL"]["y_m"])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.bus is not None:
            self.bus.retire()
        self.socket.close()
        for key in tuple(sys.modules):
            if key == self.namespace or key.startswith(self.namespace + "."):
                del sys.modules[key]

    def read(self):
        if self.pending:
            raise RuntimeError("reply to the previous physics sample first")
        data = self.socket.recv(8192)
        if not data:
            raise ConnectionError("Gazebo disconnected")
        fields = data.decode("ascii").split()
        if len(fields) not in (26,35,36):
            raise ValueError(f"unexpected gate feedback: {len(fields)} fields")
        generation,seq = map(int, fields[:2])
        now = float(fields[2])
        masks = [int(c,16) for c in fields[7]] if fields[7] != "-" else []
        mask = masks[-1] if masks else 0
        row = Sample(generation=generation, seq=seq, t=now, fault=bool(int(fields[3])),
                     stopped=bool(int(fields[4])), owner=int(fields[5]), operation=int(fields[6]),
                     contact_masks=masks, contacts=[int(bool(mask & (1<<i))) for i in range(4)],
                     angles=list(map(float,fields[8:12])), rpm=list(map(float,fields[12:16])),
                     pose=list(map(float,fields[16:22])), steer_rates=list(map(float,fields[22:26])))
        if len(fields)>=35:
            row.update(z_active=bool(int(fields[26])),drive_targets=list(map(float,fields[27:31])),
                       angle_targets=list(map(float,fields[31:35])))
        else:
            row.update(z_active=None,drive_targets=None,angle_targets=None)
        row["wheel_fault_mask"] = int(fields[35]) if len(fields)==36 else 0
        if not 0 <= row.wheel_fault_mask <= 255:
            raise ValueError("invalid per-device fault mask")
        if not all(math.isfinite(v) for v in (now,*row.angles,*row.rpm,*row.pose,*row.steer_rates)):
            raise ValueError("nonfinite physical feedback")
        if generation != self.generation:
            if self.generation is not None:
                if generation < self.generation:
                    raise RuntimeError("received retired physics generation")
                self.bus.retire()
                self.clock.next_generation(now)
            self.last_switch = None
            self.generation = generation
            self.clock.now = now
            self.bus = Bus(self.clock, generation, self.events)
            self.client = transport_client(self.module, self.bus)
            self.control = self.controller_type(self.client,*self.tuning)
            self.events.append(dict(t=now, generation=generation))
        elif self.row is not None and (now <= self.row.t or seq != self.row.seq+1):
            raise RuntimeError("out-of-order or missing control sample")
        self.clock.now = now
        self.bus.observe(row)
        self.row, self.pending = row, True
        return row

    def _send(self, kind, args=(), generation=None, seq=None):
        if not self.pending:
            raise RuntimeError("read one fresh feedback before issuing a frame")
        row = self.row
        packet = (row.generation if generation is None else generation,
                  row.seq if seq is None else seq, self.bus.wire_owner, self.bus.op, kind, *args)
        self.socket.sendall(" ".join(str(v) for v in packet).encode("ascii"))
        self.pending = False

    def tick(self, mode=1, forward=0., left=0., turn=0., gear=2, pivot=(0,0),
             switch="control", exiting=False, stop_edge=None):
        return self._tick(mode,forward,left,turn,gear,pivot,switch,exiting,stop_edge,None)

    def maintenance_tick(self, reset_switches, *, reset_batch_ok=True):
        """Trusted diagnostic input for the frozen physical maintenance gesture."""
        if len(reset_switches)!=2 or any(v not in (-1,0,1,None) for v in reset_switches):
            raise ValueError("invalid physical maintenance switches")
        return self._tick(1,0.,0.,0.,0,(0,0),"stop",False,None,
                          (tuple(reset_switches),bool(reset_batch_ok)))

    def _tick(self,mode,forward,left,turn,gear,pivot,switch,exiting,stop_edge,maintenance):
        if not self.pending:
            raise RuntimeError("tick needs a fresh feedback sample")
        axes = (forward,left,turn)
        if (mode not in range(1,7) or gear not in range(3) or switch not in ("stop","control","park")
                or len(pivot)!=2 or any(v not in (-1,0,1) for v in pivot)
                or any(not math.isfinite(v) or abs(v)>1 for v in axes)):
            raise ValueError("invalid H16 input")
        timer = self.client.timer
        if timer:
            timer.advance(self.clock.now)
        before = self.control.phase
        sample = self.sticks_type(switch,mode,gear,tuple(pivot),*axes)
        previous = self.last_switch
        self.last_switch = (switch,self.clock.now)
        transition = (switch=="stop" and previous is not None and previous[0]!="stop"
                      and self.clock.now-previous[1]<.2)
        sample = sample._replace(stop_edge=transition if stop_edge is None else bool(stop_edge))
        if maintenance is not None:
            sample = sample._replace(reset_switches=maintenance[0],reset_batch_ok=maintenance[1])
        self.control.tick(sample,self.clock.now,exiting=exiting,frame_received=self.clock.now)
        if before != self.control.phase:
            self.events.append(dict(t=self.clock.now, old=before, phase=self.control.phase,
                                    status=self.control.status, selection=self.control.selection))
        self._send(self.bus.kind,self.bus.args)
        return self.control.phase

    def test_rate(self, factor):
        self._fixture_guard((0.,)*4)
        if not math.isfinite(factor) or not 0 <= factor <= 3:
            raise ValueError("rate cap must be in [0,3], zero means uncapped")
        self._send("T",(factor,))

    def fixture_angles(self, angles):
        self._fixture_guard(angles)
        self._send("F", angles)

    def reset_pose(self, x,y,z,yaw, angles=(0.,0.,0.,0.)):
        self._fixture_guard(angles)
        if not all(math.isfinite(v) for v in (x,y,z,yaw)):
            raise ValueError("finite reset pose required")
        self._send("B",(x,y,z,yaw,*angles))

    def _fixture_guard(self, angles):
        if not self.pending or self.row.owner or self.bus.owner or self.bus.releasing or not self.row.stopped:
            raise RuntimeError("fixture requires an unclaimed stationary physics sample")
        if len(angles) != 4 or any(not math.isfinite(a) or abs(a)>math.radians(100) for a in angles):
            raise ValueError("invalid FL/FR/RL/RR angles")

    def replay_stale_probe(self, old_generation, old_seq):
        if old_generation == self.generation:
            raise ValueError("stale probe requires an earlier generation")
        self._send("V",(0.1,0,0,0,0),generation=old_generation,seq=old_seq)
