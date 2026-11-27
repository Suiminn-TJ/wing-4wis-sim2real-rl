"""Unprivileged observation-only controller used by every Gate A rollout."""
from collections import deque
import json
import math
import sys

TAU = 2 * math.pi
CORNERS = ((.185,.130),(.185,-.130),(-.185,.130),(-.185,-.130))
MAX_LINEAR = 2.52
MAX_ANGULAR = .30


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def limit(value, maximum):
    return max(-maximum, min(maximum, value))


def turn2(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return c*x - s*y, s*x + c*y


class Navigation:
    def __init__(self, spec):
        self.kind = spec["kind"]
        self.method = spec["method"]
        self.points = spec["points"]
        self.goal_yaw = spec["goal_yaw"]
        self.yaw = spec["prior"][2]
        self.x, self.y = spec["prior"][:2]
        self.tag = spec["tag"]
        self.tag_yaw = math.radians(-30)
        self.pivot = spec.get("pivot", [1,1])
        self.start_yaw = self.yaw
        self.aim_yaw = math.atan2(self.points[0][1]-self.y, self.points[0][0]-self.x)
        self.phase = "align" if self.method=="turn_drive" else "move"
        if self.kind=="turn":
            self.phase="corner"
        if self.kind=="route":
            self.phase="dock"
        self.index=0
        self.last_t=None
        self.history=deque(maxlen=64)
        self.last_tag=-1e9
        self.settled_since=None
        self.last_mode=5
        self.last_pivot=(0,0)

    def estimate(self, row):
        t = row["t"]
        # Body velocity from the actual wheel encoders. Symmetric module offsets sum to zero.
        velocities = [(rpm * .0535 * TAU / 60 * math.cos(a),
                       rpm * .0535 * TAU / 60 * math.sin(a))
                      for a,rpm in zip(row["angles"],row["rpm"])]
        vx=sum(v[0] for v in velocities)/4
        vy=sum(v[1] for v in velocities)/4
        wz=sum(-y*v[0]+x*v[1] for (x,y),v in zip(CORNERS,velocities))/sum(x*x+y*y for x,y in CORNERS)
        if row.get("gyro") is not None:
            wz=row["gyro"]
        dt=0 if self.last_t is None else t-self.last_t
        if not 0<=dt<=.25:
            raise ValueError("estimator requires increasing simulation stamps within one epoch")
        self.last_t=t
        dx,dy=turn2(vx,vy,self.yaw+.5*wz*dt)
        self.x+=dx*dt
        self.y+=dy*dt
        self.yaw=wrap(self.yaw+wz*dt)
        self.history.append((t,self.x,self.y,self.yaw))
        for tag in row["tag_samples"]:
            if not tag["valid"] or t-tag["sample_t"]>.3:
                continue
            sample=tag["sample_t"]
            _,px,py,pyaw=min(self.history,key=lambda h:abs(h[0]-sample))
            yaw=wrap(self.tag_yaw-tag["yaw_rad"])
            tx,ty=turn2(tag["x_m"],tag["y_m"],yaw)
            ex=.30*(self.tag[0]-tx-px)
            ey=.30*(self.tag[1]-ty-py)
            ea=.30*wrap(yaw-pyaw)
            self.x+=ex
            self.y+=ey
            self.yaw=wrap(self.yaw+ea)
            self.history=deque(((a,b+ex,c+ey,wrap(d+ea)) for a,b,c,d in self.history),maxlen=64)
            self.last_tag=sample

    def step(self,row):
        self.estimate(row)
        t=row["t"]
        dest=self.points[self.index]
        gx,gy=dest[0]-self.x,dest[1]-self.y
        bx,by=turn2(gx,gy,-self.yaw)
        dist=math.hypot(bx,by)
        desired_yaw=self.tag_yaw if self.kind=="route" and self.index==0 else self.goal_yaw
        err=wrap(desired_yaw-self.yaw)
        stopped=max(map(abs,row["rpm"]))<=.5
        mode=self.last_mode
        f=l=w=0.
        pivot=self.last_pivot
        if self.phase=="align":
            mode=1
            w=limit(1.6*wrap(self.aim_yaw-self.yaw),.27)
            if abs(wrap(self.aim_yaw-self.yaw))<.022:
                self.phase="straight"
        elif self.phase=="straight":
            mode=1
            bearing=math.atan2(gy,gx)
            w=limit(1.8*wrap(bearing-self.yaw),.27)
            f=limit(.85*bx,.16)
            if dist<.018:
                self.phase="restore"
        elif self.phase=="restore":
            mode=1
            w=limit(1.5*err,.27)
            if abs(err)<.018:
                self.phase="finish"
        elif self.phase=="corner":
            mode=4 if self.method=="pivot" else 3
            if mode==4:
                pivot=self.pivot
            w=limit(1.5*err,.27)
            if abs(err)<.020:
                self.phase="move"
        elif self.phase!="finish":
            mode=5
            speed=min(.22 if self.kind=="route" and self.index else .16,.85*dist)
            if dist>0:
                f,l=bx*speed/dist,by*speed/dist
            w=limit(1.6*err,.27)
            if self.kind=="route" and self.index>0 and self.index<len(self.points)-1:
                if dist<.028:
                    self.index+=1
            elif dist<.012 and abs(err)<.018:
                self.phase="finish"
        elif dist>.024 or abs(err)>.043:
            # Closed-loop drift correction after the previous option finishes its turn.
            if self.method=="turn_drive":
                if dist>.024:
                    self.aim_yaw=math.atan2(gy,gx)
                    self.phase="align"
                else:
                    self.phase="restore"
            else:
                self.phase="move" if self.kind!="route" or self.index else "dock"
        at_goal=(dist<=.03 and abs(err)<=math.radians(3) and stopped)
        dock=self.kind=="dock" or (self.kind=="route" and self.index==0)
        if dock:
            at_goal=at_goal and t-self.last_tag<=.22
        if not at_goal or self.phase!="finish":
            self.settled_since=None
        elif self.settled_since is None:
            self.settled_since=t
        qualified=self.settled_since is not None and t-self.settled_since>=.50-1e-8
        dock_event=False
        if qualified and self.kind=="route" and self.index==0:
            self.index=1
            self.phase="move"
            self.settled_since=None
            qualified=False
            dock_event=True
        self.last_mode,self.last_pivot=mode,pivot
        return {"mode":mode,"forward":f/MAX_LINEAR,"left":l/MAX_LINEAR,"turn":w/MAX_ANGULAR,
                "pivot":pivot,"done":qualified,"dock_event":dock_event,"phase":self.phase,
                "waypoint":self.index,"estimate":[self.x,self.y,self.yaw],"last_tag":self.last_tag}


def main():
    print(json.dumps({"ready":True,"observations":["t","angles","rpm","gyro","tag_samples"]}),flush=True)
    policy=None
    for line in sys.stdin:
        message=json.loads(line)
        if "init" in message:
            policy=Navigation(message["init"])
            ans={"initialized":True}
        else:
            if set(message)!={"t","angles","rpm","gyro","tag_samples"} or policy is None:
                raise ValueError("unrecognized observation")
            ans=policy.step(message)
        print(json.dumps(ans,allow_nan=False,separators=(",",":")),flush=True)

if __name__=="__main__":
    main()
