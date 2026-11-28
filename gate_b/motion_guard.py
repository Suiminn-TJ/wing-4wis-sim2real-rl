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



def rotate(x, y, yaw):
    c,s=math.cos(yaw),math.sin(yaw)
    return c*x-s*y,s*x+c*y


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

    def select(self, now, leg, pose, goal, motion, check, sweep, *, transit):
        vx,vy,wz=motion
        if self.leg!=leg or now<self.last or now-self.last>1.5:
            self.__init__()
        self.leg,self.last=leg,now
        if (check["drop_cells"] or check["reason"] in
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
            if remaining<=.0005:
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
            cert=sweep(.30*sx,.30*sy,0.)
            if not cert["authorized"] or not cert["observable"]:
                self._reject(now)
                return None
            return sx,sy,cert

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
        if not check["obstacle_cells"] and (margin is None or margin>.15):
            self.side=0
            self.axis=None
            self.best_range,self.last_gain=distance,now
            return None
        forward=math.atan2(vy,vx)
        preview=min(.16,max(.01,distance-(.024 if transit else .006)))
        if not check["obstacle_cells"]:
            direct=sweep(math.cos(forward)*preview,math.sin(forward)*preview,wz*min(.7,preview/speed))
            if direct["drop_cells"] or not direct["obstacle_cells"]:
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
                if cert["authorized"] and cert["observable"]:
                    length=math.hypot(dx,dy)
                    left=math.hypot(goal[0]-dx,goal[1]-dy)
                    # Give clearance up to 40 mm credit without preferring distant detours.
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
                for deg in (30,55,80,100):
                    a=forward+math.radians(sign*deg)
                    dx,dy=step*math.cos(a),step*math.sin(a)
                    if stalled and math.hypot(goal[0]-dx,goal[1]-dy)>=distance-.003:
                        continue
                    yield dx,dy,side_of(dx,dy)
        return choose(elbows())
