"""A route-specific speed profile evaluated from published pose and wheel feedback."""
from functools import lru_cache
import math

import numpy as np

from gate_scene.geometry import WHEELS, WingSurface, obstacle, route
from .onboard_pose import DOCK_RADIUS_M, MODE1_TRANSLATION_DEADBAND_M, RUN_IN_M, terminal_run_in

ACQUIRE_M = .24
MAX_SPEED = .62
BRAKE = .38
ACCEL = .43
FRICTION_FLOOR = .30
LATENCY_S = .18


@lru_cache(maxsize=2)
def track(angle):
    points = np.asarray(route(angle))
    post = np.asarray(obstacle(angle)[:2])
    # The P4 approach enters the same 30 mm waypoint disk on its interior side.
    away = points[3]-post
    points[3] += .022*away/np.linalg.norm(away)
    yaw = math.radians(angle)
    direction = np.array((math.cos(yaw),math.sin(yaw)))
    terminal = points[-1]+.16*direction*np.sign((points[3]-points[-1])@direction)
    points = np.concatenate((points[:-1],[terminal,points[-1]]))
    xy = [points[0]]
    gate = {}
    for i in range(1,len(points)-1):
        a,b,c = points[i-1:i+2]
        incoming,outgoing = b-a,c-b
        trim = .007 if i==3 else .022 if i<3 else .065
        enter=b-trim*incoming/np.linalg.norm(incoming)
        leave=b+trim*outgoing/np.linalg.norm(outgoing)
        count=max(2,math.ceil(np.linalg.norm(enter-xy[-1])/.018))
        xy.extend(np.linspace(xy[-1],enter,count+1)[1:])
        t=np.linspace(0.,1.,13)[1:,None]
        gate[i]=len(xy)+5
        xy.extend((1-t)**2*enter+2*(1-t)*t*b+t*t*leave)
    xy.extend(np.linspace(xy[-1],points[-1],10)[1:])
    xy=np.array(xy)
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    dx,dy=np.gradient(xy,s,axis=0).T
    tangent=np.unwrap(np.arctan2(dy,dx))
    curve=np.abs(np.gradient(tangent,s))
    # Clearance is precomputed from the surveyed CAD surface, including the
    # occupied reference geometry. Runtime projects public pose onto the path.
    surface=WingSurface()

    def margin(point):
        normal=surface.normal(*point)
        pitch=math.atan2(normal[0]*direction[0]+normal[1]*direction[1],normal[2])
        roll=math.atan2(normal[0]*direction[1]-normal[1]*direction[0],normal[2])
        return surface.clearance(*point,yaw,angle,roll,pitch)["min_m"]

    clearance=np.array([margin(p) for p in xy])
    # Curvature limits lateral force and the wheel-angle rate. The registered
    # 25 RPM slow actuator is the minimum supported envelope.
    prescribed=np.minimum(MAX_SPEED,np.sqrt(.60*FRICTION_FLOOR*9.81/np.maximum(curve,1.e-6)))
    prescribed=np.minimum(prescribed,(25*math.tau/60)/np.maximum(curve,1.e-6))
    prescribed=np.minimum(prescribed,np.clip(2.8*(clearance-.055),.06,MAX_SPEED))
    prescribed[0]=prescribed[-1]=0.
    speed=prescribed.copy()
    for i in range(1,len(s)):
        speed[i]=min(speed[i],math.sqrt(speed[i-1]**2+2*ACCEL*(s[i]-s[i-1])))
    for i in range(len(s)-2,-1,-1):
        speed[i]=min(speed[i],math.sqrt(speed[i+1]**2+2*BRAKE*(s[i+1]-s[i])))
    return xy,s,speed,clearance,gate


class FastEnvelope:
    def __init__(self, angle):
        self.xy,self.s,self.speed,self.clearance,self.gates=track(angle)
        self.cursor=0
        self.sample_time=None
        self.friction=FRICTION_FLOOR
        self.minimum_friction=FRICTION_FLOOR
        dx,dy=np.gradient(self.xy,self.s,axis=0).T
        self.curve=np.abs(np.gradient(np.unwrap(np.arctan2(dy,dx)),self.s))

    def update_traction(self, public):
        # The gyroscope and encoders can detect a rolling/yaw mismatch during
        # an excited turn. Without excitation retain the surveyed floor.
        t=public["t"]
        if self.sample_time==t:
            return
        self.sample_time=t
        lateral=math.hypot(*public["twist"][:2])
        wheels=.0535*math.tau/60
        yaw_rate=sum(wheels*rpm*(x*math.sin(steer)-y*math.cos(steer))
                     for rpm,steer,(x,y) in zip(public["rpm"],public["angles"],WHEELS,strict=True))
        yaw_rate/=sum(x*x+y*y for x,y in WHEELS)
        estimate=FRICTION_FLOOR
        if lateral>=.08 and abs(yaw_rate)>=.12:
            mismatch=max(0.,abs(yaw_rate-public["twist"][2])-.04)
            estimate*=max(.6,1.-mismatch/(abs(yaw_rate)+.04))
        alpha=.18 if estimate<self.friction else .025
        self.friction+=alpha*(estimate-self.friction)
        self.minimum_friction=min(self.friction,self.minimum_friction)

    def proposal(self, leg, pose, public, action):
        if action not in (1,5):
            return None
        self.update_traction(public)
        if leg==0:
            f,l,yaw,visible,_=public["p1"]
            distance=math.hypot(f,l)
            if visible and distance>MODE1_TRANSLATION_DEADBAND_M and f>0 and abs(l)<.10 and abs(yaw)<.07:
                speed=min(.22,math.sqrt(2*BRAKE*(distance-MODE1_TRANSLATION_DEADBAND_M)),2.3*distance)
                return f*speed/distance,l*speed/distance,1.6*yaw,True
            return None
        f,l=public["lookahead"][:2]
        if leg==4 and math.hypot(f,l)<=ACQUIRE_M:
            distance=math.hypot(f,l)
            err=public["heading_rad"]
            if distance<=.008 and abs(err)<=math.radians(3):
                return None
            straight=terminal_run_in(f,l,err,public.get("following_line",False))
            if straight:
                return max(-.18,min(.18,2.6*f)),0.,0.,False
            reserve=min(RUN_IN_M,math.sqrt(max(0.,DOCK_RADIUS_M**2-l*l)))
            vx=max(-.14,min(.14,2.2*(f-math.copysign(reserve,f))))
            vy=max(-.07,min(.07,2.2*l))
            return vx,vy,max(-.16,min(.16,2.1*err)),False
        if abs(public["heading_rad"])>math.radians(4):
            return None
        lo=max(0,self.cursor-2)
        hi=min(self.gates[leg]+1 if leg<4 else len(self.xy),self.cursor+65)
        if hi<=lo:
            return None
        i=lo+int(np.argmin(np.sum((self.xy[lo:hi]-pose[:2])**2,axis=1)))
        self.cursor=max(self.cursor,i)
        high=min(len(self.xy)-1,self.gates.get(leg,len(self.xy)-1)+2)
        measured=math.hypot(*public["twist"][:2])
        horizon=min(.40,.15+.30*measured)
        j=min(high,max(i+1,int(np.searchsorted(self.s,self.s[i]+horizon))))
        c,s=math.cos(pose[2]),math.sin(pose[2])
        dx,dy=self.xy[j]-pose[:2]
        x,y=c*dx+s*dy,c*dy-s*dx
        dist=math.hypot(x,y)
        if dist<.006:
            return None
        # Slow at delayed poses before the nominal braking envelope.
        preview=min(high,max(i+1,int(np.searchsorted(self.s,self.s[i]+LATENCY_S*measured))))
        limit=max(.045,float(min(self.speed[i+1:preview+1],default=self.speed[i])))
        curve=float(self.curve[i:preview+1].max())
        lateral_limit=math.sqrt(.60*self.friction*9.81/max(curve,1.e-6))
        speed=min(limit,lateral_limit,max(.045,dist*3.2))
        corridor_error=float(np.linalg.norm(self.xy[i]-pose[:2]))
        end=min(len(self.xy)-1,int(np.searchsorted(self.s,self.s[i]+speed*LATENCY_S+speed*speed/(2*BRAKE))))
        static=float(self.clearance[i:end+1].min()) if end>=i else 0.
        supported=static-corridor_error>=.095
        yaw_rate=max(-.10,min(.10,1.6*public["heading_rad"]))
        return x*speed/dist,y*speed/dist,yaw_rate,supported

    def detour(self, motion, pose, sweep):
        speed=math.hypot(*motion[:2])
        if speed<.015:
            return None
        bearing=math.atan2(motion[1],motion[0])
        current=self.xy[self.cursor]
        if np.linalg.norm(pose[:2]-current)>.18:
            return None
        for offset in (25,-25,45,-45,65,-65):
            direction=bearing+math.radians(offset)
            vx,vy=.14*math.cos(direction),.14*math.sin(direction)
            check=sweep(.38*vx,.38*vy,0.)
            if not (check["drop_cells"] or check["obstacle_cells"] or check["occluded_cells"]) and (
                    check["authorized"] or self.allows_extended(check)):
                return vx,vy,check
        return None

    @staticmethod
    def allows_extended(check):
        return (check["reason"] in ("unknown_hull","unknown_support","unresolved_sweep")
                and not (check["obstacle_cells"] or check["drop_cells"] or check["occluded_cells"])
                and (check["hull_known"] or check["support_known"]))
