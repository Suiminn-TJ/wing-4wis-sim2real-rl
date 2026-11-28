"""Public-only industrial mode selector with entry/exit hysteresis."""
import math
import numpy as np


def inputs(public, mask):
    x = np.asarray(public, dtype=np.float32)
    m = np.asarray(mask)
    if (x.shape != (100,) or not np.isfinite(x).all() or np.max(np.abs(x)) > 1.000001
            or m.dtype != np.bool_ or m.shape != (7,) or not m.any()):
        raise ValueError("expected fixed-scale public[100] and nonempty bool[7]")
    return x, m


def goal(x):
    if x[27] < .5:
        return float(x[28])*6, float(x[29])*6, math.atan2(x[30], x[31])
    return float(x[34])*8, float(x[35])*8, math.atan2(x[38], x[39])


class Hysteresis:
    def reset(self):
        self.last = None

    def __init__(self):
        self.reset()

    def act(self, public, mask):
        x, m = inputs(public, mask)
        dx, dy, yaw = goal(x)
        d = math.hypot(dx, dy)
        yaw_abs = abs(yaw)
        bearing = abs(math.atan2(dy, dx))
        # A rotating state leaves its turn band below 5°, enters above 12°.
        turning = yaw_abs > math.radians(5 if self.last in (2,3,4) else 12)
        near = min(float(x[43])*5, float(x[44])*5, float(x[50])*5)
        if turning and (d < .12 or (x[27] > .5 and x[40]*8 < .3)):
            options = (3,4,2,5) if .0 < near < .30 else (2,3,4,5)
        elif d < (.16 if self.last == 5 else .10) or yaw_abs > math.radians(9):
            options = (5,0,1)
        elif bearing > (.28 if self.last == 1 else .48):
            options = (1,5,0)
        else:
            options = (0,5,1)
        chosen = next((a for a in options if m[a]), int(np.flatnonzero(m)[0]))
        # A non-neutral velocity stream requires a verified HALT before a switch.
        if (self.last is not None and self.last != 6 and self.last != chosen
                and m[6] and x[19]<.5 and x[20]>.5):
            chosen = 6
        self.last = chosen
        return chosen
