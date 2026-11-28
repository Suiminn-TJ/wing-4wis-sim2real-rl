"""Pose interpolation and mission headings from the public route and onboard odometry."""
import math

from gate_a.policy import wrap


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
    fraction=min(1.,max(0.,(.20-math.dist(xy,goal))/(.20-.03)))
    blend=fraction*fraction*(3.-2.*fraction)
    return wrap(tangent+blend*wrap(terminal_yaw-tangent))
