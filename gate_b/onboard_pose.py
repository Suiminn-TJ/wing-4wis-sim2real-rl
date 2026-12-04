"""Pose interpolation and mission headings from the public route and onboard odometry."""
import math

CAPTURE_M=.030
P5_CONTROL_M=.008
MODE1_TRANSLATION_DEADBAND_M=.023
DOCK_RADIUS_M=.22      # one second at the public patrol speed cap
RUN_IN_M=2*CAPTURE_M
LINE_LATERAL_M=P5_CONTROL_M/2
LINE_YAW=math.radians(1)


def wrap(angle):
    return math.atan2(math.sin(angle),math.cos(angle))


def capture_geometry(distance, yaw, ingress, tag_valid=True):
    return (distance<=(CAPTURE_M if ingress else P5_CONTROL_M) and abs(yaw)<=math.radians(1.5 if ingress else 3.)
            and (not ingress or tag_valid))


def marker_in_capture_band(distance, tag_fresh):
    # The marker-relative business gate is 30 mm. Reserve its outer 7 mm
    # for estimation error without asking the fixed Ackermann primitive to
    # translate inside its 23 mm deadband.
    return tag_fresh and distance <= MODE1_TRANSLATION_DEADBAND_M


def endpoint_captured(distance, yaw_error, ingress, tag_fresh):
    valid = marker_in_capture_band(distance, tag_fresh) if ingress else True
    return capture_geometry(distance, yaw_error, ingress, valid)


def exit_wheels_straight(angles):
    return max(map(abs,angles)) <= math.radians(2.)


def endpoint_feedback(source_s, now_s, delay_ms, previous_ns, rpm):
    """Public wheel samples keep their source clock across the configured transport delay."""
    source_ns = round(source_s * 1_000_000_000)
    fresh = source_ns == round(now_s * 1_000_000_000) - delay_ms * 1_000_000
    consecutive = previous_ns is not None and source_ns - previous_ns == 20_000_000
    stopped = len(rpm) == 4 and all(abs(value) <= .5 for value in rpm)
    return source_ns, fresh, consecutive, stopped


def terminal_run_in(dx, dy, yaw_error, following=False):
    if math.hypot(dx, dy) > DOCK_RADIUS_M:
        return False
    if abs(dy) <= LINE_LATERAL_M and abs(yaw_error) <= LINE_YAW:
        return True
    # Keep the acquired straight approach only while the remaining lateral
    # displacement, including correction toward the requested heading, fits
    # the unchanged capture disk. Recheck on every public control sample.
    lateral_budget = abs(dy) + abs(dx) * abs(math.sin(yaw_error))
    return following and abs(yaw_error) <= math.radians(3.) and lateral_budget <= P5_CONTROL_M


def primitive_velocity(a,phase,dx,dy,err,last,tag_valid,align_angles=None,*,following_line=False):
    """Body twist at the selected reference point; consumes published geometry only."""
    d=math.hypot(dx,dy)
    if (last or not phase) and capture_geometry(d,err,not phase,tag_valid):
        return 0.,0.,0.
    speed=min(.22 if phase else .16,.85*d)
    yaw=max(-.30,min(.30,1.6*err))
    if a==6:
        return 0.,0.,0.
    if a in (2,3,4):
        return 0.,0.,yaw
    if a==0:
        bearing=math.atan2(dy,dx)
        if d<MODE1_TRANSLATION_DEADBAND_M:
            return 0.,0.,yaw
        if abs(bearing)>.48:
            return 0.,0.,max(-.30,min(.30,1.6*bearing))
        curvature=2*math.sin(bearing)/max(.12,d)
        vx=min(speed,.30/max(.001,abs(curvature)))
        return vx,0.,max(-.30,min(.30,vx*curvature))
    if a not in (1,5):
        raise ValueError("unknown motion primitive")
    if last and d<=DOCK_RADIUS_M:
        # Hold a longitudinal reserve until the final run can be straight. The
        # reserve is contained in the docking disk even on side-on arrivals.
        if terminal_run_in(dx, dy, err, following_line):
            return max(-.22,min(.22,.85*dx)),0.,0.
        reserve=min(RUN_IN_M,math.sqrt(max(0.,DOCK_RADIUS_M**2-dy*dy)))
        dx-=math.copysign(reserve,dx)
        d=math.hypot(dx,dy)
        speed=min(.22,.85*d)
    elif a==5 and d<(.014 if not phase else .017):
        return 0.,0.,0. if abs(err)<=math.radians(1.5) else yaw
    factor=speed/d if d else 0.
    return dx*factor,dy*factor,yaw if a==5 else 0.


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
    # A scanner faces the registered inspection direction while the chassis
    # translates along every patrol segment, including the reversal at P4.
    return math.radians(-30) if leg==0 else wrap(terminal_yaw)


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
