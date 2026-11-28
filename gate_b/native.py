"""Read-only SDK allocation; isolated build contains no CAN or other hardware code."""
import ctypes
from functools import lru_cache
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[1]
D4=ctypes.c_double*4
D5=ctypes.c_double*5


@lru_cache(maxsize=1)
def allocator():
    lib=ctypes.CDLL(str(ROOT/"build/gate-b/libgate_allocator.so"))
    call=lib.gate_allocate
    call.argtypes=[ctypes.POINTER(ctypes.c_double)]*5
    call.restype=ctypes.c_int
    cfg=yaml.safe_load((ROOT/"vendor/chassis_sdk/config/chassis.rk3588.yaml").read_text())
    params=[]
    for name in ("FL","FR","RL","RR"):
        w=cfg["wheels"][name]
        params.extend([w["x_m"],w["y_m"],w["radius_m"],w["motor_per_wheel_ratio"],
                       w["steering_range"]["minimum_rad"],w["steering_range"]["maximum_rad"],w["drive_sign"]])
    params.extend([cfg["operator"]["max_linear_mps"],cfg["drive"]["max_motor_rpm"]])
    return call,(ctypes.c_double*30)(*params)


class AllocationRejected(ValueError):
    """The frozen allocator returned an SDK error, so no raw target exists for this sample."""

    def __init__(self, code):
        super().__init__(f"frozen wheel allocator rejected motion ({code})")
        self.code=code


def allocate(motion, actual):
    call,params=allocator()
    angles,rpm=D4(),D4()
    rc=call(params,D5(*motion),D4(*actual),angles,rpm)
    if rc:raise AllocationRejected(rc)
    return tuple(angles),tuple(rpm)
