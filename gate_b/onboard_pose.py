"""Pose interpolation and mission headings from the public route and onboard odometry."""
import math

# The public five-point template's last segment is (+0.09,-4.87) - (+2.14,-0.15).
# Its final inspection yaw is zero before rigid registration of the route.
ROUTE_FINAL_TURN_RAD = -math.atan2(-4.72, -2.05)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def terminal_fraction(distance_m, turn_rad):
    """Fraction of the final heading change scheduled at this remaining distance."""
    speed, yaw_cap, yaw_gain = .22, .30, 1.6
    tolerance = math.radians(3)
    # Leave distance for proportional heading error to settle before the P5 disk.
    settle = .03 + speed / yaw_gain * math.log(yaw_cap / (yaw_gain * tolerance))
    # The maximum slope of u²(3−2u) is 1.5. Bound requested yaw rate at cruise.
    span = 1.5 * abs(turn_rad) * speed / yaw_cap
    if span <= 1e-12:
        return 1.
    u = min(1., max(0., (settle + span - distance_m) / span))
    return u*u*(3.-2.*u)


def captured_pose(history, stamp):
    """Interpolate odometry in its continuous frame at the acquisition stamp."""
    if stamp is None or not history or stamp < history[0][0]-1e-8 or stamp > history[-1][0]+1e-8:
        return None
    left=history[0]
    for right in history:
        if right[0]>=stamp-1e-9:
            width=right[0]-left[0]
            f=0. if width<=0 else min(1.,max(0.,(stamp-left[0])/width))
            return (left[1]+f*(right[1]-left[1]),left[2]+f*(right[2]-left[2]),
                    wrap(left[3]+f*wrap(right[3]-left[3])))
        left=right
    return tuple(left[1:])


def patrol_reference(points,leg,xy,terminal_yaw):
    if leg==0:
        return math.radians(-30)
    start,goal=points[leg-1],points[leg]
    tangent=math.atan2(goal[1]-start[1],goal[0]-start[0])
    if leg!=len(points)-1:
        return tangent
    # Leave P4 along the outgoing leg; blend into inspection heading on approach to P5.
    turn = wrap(terminal_yaw-tangent)
    return wrap(tangent+terminal_fraction(math.dist(xy,goal),turn)*turn)


class RelativeHeading:
    """Integrate published angular rates on their acquisition clock within one reset epoch."""

    def __init__(self, max_age=.10):
        self.max_age = max_age
        self.samples = {}
        self.last_t = None
        self.anchor = None
        self.previous_area = None

    def rate(self, now, observed):
        """Mean yaw rate since last control tick, or None for wheel fallback.

        Recent out-of-order samples revise the provisional integral. Moving the
        common anchor commits only data older than the sensor freshness window.
        """
        if self.last_t is not None and now < self.last_t:
            raise ValueError("reset heading integrator before a simulation time rewind")
        if self.last_t == now:
            return None
        last_t, self.last_t = self.last_t, now
        for stamp, rate in observed:
            if stamp <= now + 1e-9 and (self.anchor is None or stamp >= self.anchor):
                self.samples[stamp] = rate
        points = sorted(self.samples.items())
        if not points or now - points[-1][0] > self.max_age + 1e-9:
            self.samples.clear()
            self.previous_area = None
            self.anchor = now
            return None

        # A newly received observation after an outage establishes a new origin.
        # Wheel integration already covered the break; never repay it with IMU.
        for i in range(len(points) - 1, 0, -1):
            if points[i][0] - points[i-1][0] > self.max_age + 1e-9:
                points = points[i:]
                self.previous_area = None
                break
        area = committed_area = 0.
        keep = 0
        for i in range(1, len(points)):
            a, b = points[i-1], points[i]
            area += .5 * (a[1] + b[1]) * (b[0] - a[0])
            if b[0] <= now - self.max_age:
                committed_area, keep = area, i
        stamp, rate = points[-1]
        area += rate * max(0., now - stamp)
        mean = None if self.previous_area is None else (area - self.previous_area) / (now - last_t)
        self.samples = dict(points[keep:])
        self.anchor = points[keep][0]
        self.previous_area = area - committed_area
        return mean
