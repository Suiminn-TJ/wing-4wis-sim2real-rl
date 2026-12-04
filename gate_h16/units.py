"""Encode physical inspection commands at the H16 stick boundary and decode the actual H16 reference."""
import math
import sys


MAX_INSPECTION_YAW_RAD_S = .30
HIGH_GEAR = 2


class ModeArbiterUnits:
    def __init__(self,tuning,input_module):
        self.tuning=tuple(tuning)
        if len(self.tuning)!=4 or not all(math.isfinite(v) and v>0 for v in self.tuning):
            raise ValueError("expected positive operator linear/yaw maxima and front wheel offsets")
        self.inputs=input_module
        self.gains=tuple(input_module.GEAR_GAINS)

    @classmethod
    def from_config(cls,cfg,input_module):
        operator=cfg["operator"]
        front=cfg["wheels"]["FL"]
        return cls((operator["max_linear_mps"],operator["max_yaw_radps"],front["x_m"],front["y_m"]),input_module)

    @classmethod
    def from_session(cls,sim):
        return cls(sim.tuning,sys.modules[sim.sticks_type.__module__])

    def encode(self,mode,pivot=(0,0),*,forward_mps=0.,left_mps=0.,yaw_radps=0.,bearing_rad=0.,gear=HIGH_GEAR):
        """Mode 2 uses signed along-bearing speed and a separate direction stick."""
        if mode not in (1,2,3,4,5) or gear not in range(len(self.gains)):
            raise ValueError("invalid H16 motion mode or gear")
        if not all(math.isfinite(v) for v in (forward_mps,left_mps,yaw_radps,bearing_rad)):
            raise ValueError("nonfinite physical input")
        if (mode!=5 and left_mps!=0. or mode in (3,4) and forward_mps!=0. or
                mode==2 and yaw_radps!=0. or mode!=2 and bearing_rad!=0. or abs(bearing_rad)>math.pi/2):
            raise ValueError("input not representable in the requested motion mode")
        gain=self.gains[gear]
        max_speed=self.tuning[0]*gain
        max_yaw=self.tuning[1]*gain
        scale=max(max_speed,math.hypot(forward_mps,left_mps))
        cap=min(MAX_INSPECTION_YAW_RAD_S,max_yaw)
        turn=(bearing_rad/(math.pi/2) if mode==2 else max(-cap,min(cap,yaw_radps))/max_yaw)
        return dict(mode=mode,pivot=tuple(pivot),gear=gear,forward=forward_mps/scale,left=left_mps/scale,turn=turn)

    def reference(self,command):
        # The released SDK still takes the original stick-frame symbol here.
        frame=self.inputs.H16Controls("control",command["mode"],command["gear"],tuple(command["pivot"]),
                                      command["forward"],command["left"],command["turn"])
        return self.inputs.velocity(frame,*self.tuning)
