"""Tracking safety in real, unwrapped steering-joint coordinates (FL, FR, RL, RR)."""
import math
import numpy as np


class SteeringSafety:
    def __init__(self, period_s=.020):
        self.period_s=period_s
        self.previous=None
        self.steps=0
        self.elapsed=0.
        self.any_excess=0.
        self.per_wheel=np.zeros(4)
        self.max_command=0.
        self.max_actual=0.
        self.raw_intervals=0
        self.max_raw=0.

    def update(self,t,command_rad,actual_rad,raw_rad=None):
        cmd=np.asarray(command_rad,dtype=float)
        actual=np.asarray(actual_rad,dtype=float)
        if (cmd.shape!=(4,) or actual.shape!=(4,) or not math.isfinite(t)
                or not np.isfinite(cmd).all() or not np.isfinite(actual).all()):
            raise ValueError("need four finite setpoints and four finite measured angles")
        raw=None if raw_rad is None else np.asarray(raw_rad,dtype=float)
        if raw is not None and (raw.shape!=(4,) or not np.isfinite(raw).all()):
            raise ValueError("invalid raw SDK steering request")
        if self.previous is not None:
            old_t,old_cmd,old_actual,old_raw=self.previous
            dt=t-old_t
            if abs(dt-self.period_s)>1e-5:
                raise ValueError(f"missing or duplicate control tick, dt={dt}")
            if raw is not None and old_raw is not None:
                self.raw_intervals+=1
                self.max_raw=max(self.max_raw,float(np.abs(raw-old_raw).max()))
            # GateProfile::tick publishes the active reference BEFORE updating the controller
            # with the new action at this timestamp. cmd is the reference held over (old_t,t].
            exceeds=np.abs(actual-cmd)>.15
            self.any_excess+=dt*bool(exceeds.any())
            self.per_wheel+=dt*exceeds
            self.max_command=max(self.max_command,float(np.abs(cmd-old_cmd).max()))
            self.max_actual=max(self.max_actual,float(np.abs(actual-old_actual).max()))
            self.steps+=1
            self.elapsed+=dt
        self.previous=(t,cmd.copy(),actual.copy(),None if raw is None else raw.copy())

    def summary(self):
        return {"control_intervals":self.steps,"measured_s":self.elapsed,
                "tracking_excess_s":self.any_excess,"tracking_excess_s_wheel":self.per_wheel.tolist(),
                "max_command_jump_deg":math.degrees(self.max_command),
                "max_reference_jump_deg":math.degrees(self.max_command),
                "max_actual_jump_deg":math.degrees(self.max_actual),
                "raw_comparable_intervals":self.raw_intervals,
                "max_raw_request_jump_deg":math.degrees(self.max_raw) if self.raw_intervals else None}
