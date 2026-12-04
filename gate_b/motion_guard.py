"""Common measured-hazard protection for ordinary modes and evidence-based pivots."""
import math

UNKNOWN_SPEED_M_S = .08
UNKNOWN_YAW_RAD_S = .12
ENTRY_HALF_WIDTH_M = .20
ENTRY_END_MARGIN_M = .03


def in_entry_corridor(xy, entry, marker):
    dx, dy = marker[0]-entry[0], marker[1]-entry[1]
    length = math.hypot(dx, dy)
    if not length:
        return False
    x, y = xy[0]-entry[0], xy[1]-entry[1]
    along, cross = (x*dx+y*dy)/length, (y*dx-x*dy)/length
    return (-ENTRY_END_MARGIN_M <= along <= length+ENTRY_END_MARGIN_M
            and abs(cross) <= ENTRY_HALF_WIDTH_M)


def guarded_command(action, cmd, motion, check, entry_corridor):
    """Return effective stick request and a log label. Never change the map or its sectors."""
    reason = check["reason"]
    if check["obstacle_cells"]:
        reason = "obstacle"
    elif check["drop_cells"]:
        reason = "below_surface"
    elif check["authorized"] or reason=="hold_no_sweep":
        return cmd, "clear"
    elif action not in (3, 4) and reason in ("unknown_hull", "unknown_support", "unresolved_sweep"):
        if entry_corridor or check["hull_known"] or check["support_known"]:
            vx, vy, wz = motion
            ratio = min(1., UNKNOWN_SPEED_M_S/max(math.hypot(vx,vy),1e-12),
                        UNKNOWN_YAW_RAD_S/max(abs(wz),1e-12))
            effective = {**cmd, "forward":cmd["forward"]*ratio, "left":cmd["left"]*ratio}
            if cmd["mode"] != 2:
                effective["turn"] *= ratio
            return effective, "caution_entry" if entry_corridor else "caution_partial_observation"
        reason = "unobserved_direction"
    return {**cmd, "forward":0., "left":0., "turn":0.}, reason



def partial_witness(check):
    """Registered ordinary action may probe a fresh, partially observed direction."""
    partial = check["reason"] in ("unknown_hull", "unknown_support", "unresolved_sweep")
    if not partial:
        return False
    witnessed = (check["hull_known"] > 0 or
                 check["support_known"] > check.get("new_support_from_entry", 0))
    return (witnessed and check["obstacle_cells"] == check["drop_cells"] ==
            check["occluded_cells"] == 0)


def braking_sweep(grid, now, pose, cmd, requested, measured, *, entry_prior, entering, ordinary=True):
    """Verify the received momentum first, then choose a certified command speed."""
    from .scan import NOISE_PAD

    def assess(twist, pivot, *, momentum=False):
        vx, vy, yaw_rate = twist
        if max(abs(vx), abs(vy), abs(yaw_rate)) < 1e-9:
            return None
        # Scan age already includes observation transport. Charge the worst
        # outbound delay once, plus one control tick and the Mode-Switch & Handover FSM handover.
        # For an issued command, reserve time to acquire the next 10 Hz scan
        # in addition to the measured momentum needed to stop right now.
        radius = math.hypot(.25 + abs(pivot[0]) * .185, .20 + abs(pivot[1]) * .130)
        rim_speed = math.hypot(vx, vy) + radius * abs(yaw_rate)
        age = max(0., min(.25, now-grid.last))
        horizon = age + .080 + .020 + .300 + rim_speed/(2*.50)
        if not momentum:
            horizon += .1
        check = grid.sweep(now, pose, pivot, yaw_rate*horizon,
                           dx=vx*horizon, dy=vy*horizon, uncertainty_m=NOISE_PAD,
                           min_obstacle_m=.050, surveyed_entry=entry_prior)
        if check["authorized"] and check["observable"]:
            return None
        partial = check["reason"] in ("unknown_hull", "unknown_support", "unresolved_sweep")
        capped = (math.hypot(vx, vy) <= UNKNOWN_SPEED_M_S+1e-9
                  and abs(yaw_rate) <= UNKNOWN_YAW_RAD_S+1e-9)
        if ordinary and partial:
            # Existing registered ordinary-motion protocol permits *capped*
            # exploration with fresh partial sensor evidence. Surveyed cells do
            # not count as sensor hits. The enlarged shell/stopping sweep still
            # vetoes every measured obstacle, drop and occlusion.
            if partial_witness(check) and (momentum or capped):
                return None
        if entering and partial and capped:
            # With only the entry survey, both measured momentum and the
            # requested motion must be capped and stop inside the corridor.
            x, y, heading, start, end = entry_prior
            dx, dy = rotate(vx*horizon, vy*horizon, heading)
            if (math.hypot(*requested[:2]) <= UNKNOWN_SPEED_M_S+1e-9 and
                    abs(requested[2]) <= UNKNOWN_YAW_RAD_S+1e-9 and
                    in_entry_corridor((x, y), start, end) and
                    in_entry_corridor((x+dx, y+dy), start, end) and
                    check["obstacle_cells"] == check["drop_cells"] == check["occluded_cells"] == 0):
                return None
        return dict(check, sweep_dx_m=vx*horizon, sweep_dy_m=vy*horizon,
                    sweep_yaw_rad=yaw_rate*horizon, coast_time_s=horizon)

    blocked = assess(measured, (0,0), momentum=True)
    if blocked is None:
        for scale in (1., .5, .25, .125):
            blocked = assess(tuple(value*scale for value in requested), cmd["pivot"])
            if blocked is None:
                if scale == 1:
                    return cmd, None, None
                limited = dict(cmd, forward=cmd["forward"]*scale, left=cmd["left"]*scale)
                if cmd["mode"] != 2:
                    limited["turn"] *= scale
                return limited, "caution_braking", None
        blocked["measured_or_requested"] = "requested"
    else:
        blocked["measured_or_requested"] = "measured"
    return {**cmd, "forward":0., "left":0., "turn":0.}, "braking_"+blocked["reason"], blocked


def rotate(x, y, yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return c*x-s*y,s*x+c*y


def obstacle_preview(sweep, now, pose, pivot, motion, goal, horizon, stopping, *, transit):
    """Use the stopping sweep when it visibly reaches a transit gate at preferred clearance."""
    vx, vy, wz = motion

    def preferred(seconds):
        return sweep(now, pose, pivot, wz*seconds, dx=vx*seconds, dy=vy*seconds, min_obstacle_m=.070)

    if transit and stopping["authorized"] and stopping["observable"]:
        remaining = math.hypot(goal[0]-vx*horizon, goal[1]-vy*horizon)
        if remaining <= .028:
            near = preferred(horizon)
            if near["authorized"] and near["observable"]:
                return near
    return preferred(1.50)


class ObstacleBypass:
    """Follow a latched waypoint in wheel odometry while rechecking the real stopping sweep."""
    def __init__(self):
        self.leg = None
        self.last = -math.inf
        self.target = None
        self.side = 0
        self.rejected = []
        self.retry_at = -math.inf
        self.replans = 0
        self.axis = None
        self.best_range = math.inf
        self.last_gain = -math.inf

    def _reject(self, now):
        # A failed destination cannot be immediately reselected from a new bearing.
        if self.target is not None:
            self.rejected.append((self.target,now))
        self.rejected=[(p,t) for p,t in self.rejected[-12:] if now-t<6.]
        self.target=None
        self.replans+=1

    def select(self, now, leg, pose, goal, motion, check, sweep, *, transit, avoid_drop=False):
        vx,vy,wz=motion
        if self.leg!=leg or now<self.last or now-self.last>1.5:
            self.__init__()
        self.leg,self.last=leg,now
        if ((check["drop_cells"] and not avoid_drop) or check["reason"] in
                ("stale_cloud","unregistered_pose","occluded_sweep")):
            self.target=None
            return None
        distance=math.hypot(*goal)
        speed=math.hypot(vx,vy)
        if speed<.005 or distance<.008:
            return None
        # Do not avoid an obstacle beyond the transit waypoint when the already
        # certified stopping sweep enters the existing arrival disk. Check on
        # every control tick; neither stale evidence nor an obstacle gets a pass.
        if (transit and check["authorized"] and check["observable"]
                and math.hypot(goal[0]-.30*vx,goal[1]-.30*vy)<=.028):
            self.target=None
            return None
        # Candidate sites are expressed in the current body axes, then latched once
        # in continuous public odometry. No nearest-obstacle coordinates are needed.
        def world(dx,dy):
            x,y=rotate(dx,dy,pose[2])
            return pose[0]+x,pose[1]+y

        def follow():
            dx,dy=rotate(self.target[0]-pose[0],self.target[1]-pose[1],-pose[2])
            remaining=math.hypot(dx,dy)
            threshold=.0005
            if avoid_drop:
                # The scan has 8 mm range noise. Do not wait for a 0.5 mm
                # odometric arrival at an *intermediate* detour target.
                # Preserve any smaller margin needed to enter the real gate disk.
                gate_distance=math.dist(self.target,world(*goal))
                threshold=min(.008,max(.0005,.030-gate_distance)) if transit and gate_distance<.030 else .008
            if remaining<=threshold:
                self._reject(now)
                return None
            # Require net reduction, including the waypoint's distance to the
            # mission gate, instead of accepting wheel travel as progress.
            if now-self.progress_at>=.70:
                progress=self.last_range-remaining
                toward_goal=self.last_goal-distance
                if progress < .004 or (toward_goal < -.012 and progress < .012):
                    self._reject(now)
                    return None
                self.last_range,self.last_goal,self.progress_at=remaining,distance,now
            speed_cmd=min(.10,max(.035,1.4*remaining),remaining/.30)
            sx,sy=speed_cmd*dx/remaining,speed_cmd*dy/remaining
            # Certify enough of the chosen detour to brake before its target.
            # A 0.30 s sample alone can turn into an unrecoverable public stop
            # after delayed wheel tracking closes the remaining distance.
            horizon=min(1.5,remaining/speed_cmd) if avoid_drop else .30
            cert=sweep(horizon*sx,horizon*sy,0.)
            if cert["authorized"] and cert["observable"]:
                return sx,sy,cert
            if avoid_drop and partial_witness(cert):
                scale = min(1., UNKNOWN_SPEED_M_S/max(speed_cmd, 1e-12))
                return sx*scale, sy*scale, cert
            self._reject(now)
            return None

        if distance<self.best_range-.006:
            self.best_range,self.last_gain=distance,now
        stalled=now-self.last_gain>1.5
        if self.target is not None and stalled and now-self.progress_at>=.28:
            self._reject(now)
        if self.target is not None:
            command=follow()
            if command is not None:
                return command
        margin=check["min_obstacle_m"]
        hazard = check["obstacle_cells"] or (avoid_drop and check["drop_cells"])
        if not hazard and (margin is None or margin>.15):
            self.side=0
            self.axis=None
            self.best_range,self.last_gain=distance,now
            return None
        forward=math.atan2(vy,vx)
        preview=min(.16,max(.01,distance-(.024 if transit else .006)))
        if not hazard:
            direct=sweep(math.cos(forward)*preview,math.sin(forward)*preview,wz*min(.7,preview/speed))
            if direct["drop_cells"]:
                if not avoid_drop:
                    return None
            elif not direct["obstacle_cells"]:
                return None
        if now<self.retry_at:
            return None
        self.retry_at=now+.10
        if self.axis is None:
            self.axis=pose[2]+math.atan2(goal[1],goal[0])
        aim=world(*goal)
        def side_of(dx,dy):
            wx,wy=world(dx,dy)
            cross=(wy-aim[1])*math.cos(self.axis)-(wx-aim[0])*math.sin(self.axis)
            return 0 if abs(cross)<.003 else (1 if cross>0 else -1)

        def eligible(dx,dy):
            point=world(dx,dy)
            return not any(now-t<6. and math.dist(point,p)<.014 for p,t in self.rejected)

        def choose(candidates):
            choices=[]
            for dx,dy,side in candidates:
                if not eligible(dx,dy):
                    continue
                cert=sweep(dx,dy,0.)
                if cert["authorized"] and cert["observable"] or avoid_drop and partial_witness(cert):
                    length=math.hypot(dx,dy)
                    left=math.hypot(goal[0]-dx,goal[1]-dy)
                    # Give clearance up to 40 mm credit without preferring distant detours.
                    if avoid_drop:
                        # Every point inside the registered transit arrival disk
                        # reaches the gate. Prefer a surveyed approach with 70 mm
                        # clearance without a path-length incentive to chase its center.
                        remaining=max(0.,left-.0285) if transit else left
                        margins=[v for v in (cert["min_obstacle_m"],cert.get("min_drop_m")) if v is not None]
                        clearance_cost=max(0.,.1-min(margins)) if margins else 0.
                        cost=length+1.7*remaining+2.*clearance_cost
                    else:
                        cost=length+1.7*left-.5*min(.04,cert["margin_m"])
                    # The turn side lives in the incident path frame, not in the
                    # changing bearing to a waypoint as we drive past its centerline.
                    choices.append((bool(self.side and side and self.side!=side),cost,dx,dy,side))
            if not choices:
                return None
            _,_,dx,dy,side=min(choices)
            self.target=world(dx,dy)
            if side:
                self.side=side
            self.last_range,self.last_goal,self.progress_at=math.hypot(dx,dy),distance,now
            return follow()

        # For transit points the existing arrival disk admits multiple approaches.
        # First try a fully certified straight segment into its interior. P5 never
        # uses this transit tolerance. Its final stop remains the controller's job.
        if transit and distance<=.32:
            yaw=math.atan2(goal[1],goal[0])
            disks=[(*goal,0)]
            for radius in (.022,.0285):
                for k in range(16):
                    a=yaw+math.pi+k*math.tau/16
                    dx,dy=goal[0]+radius*math.cos(a),goal[1]+radius*math.sin(a)
                    disks.append((dx,dy,side_of(dx,dy)))
            cmd=choose(disks)
            if cmd is not None:
                return cmd
        # When the disk has no direct certified path, keep the same side as long
        # as it offers an untried safe subgoal. Opposite side requires replanning.
        step=min(.13,max(.035,.7*distance))
        def elbows():
            for sign in (1,-1):
                for deg in ((30,55,80,100,135,160,180) if avoid_drop else (30,55,80,100)):
                    a=forward+math.radians(sign*deg)
                    dx,dy=step*math.cos(a),step*math.sin(a)
                    if stalled and math.hypot(goal[0]-dx,goal[1]-dy)>=distance-.003:
                        continue
                    yield dx,dy,side_of(dx,dy)
        return choose(elbows())
