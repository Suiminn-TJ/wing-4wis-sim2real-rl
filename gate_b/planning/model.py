"""Public short-horizon approximation of the H16 primitives, with the native SDK allocator."""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import numpy as np
import yaml

from ..actions import MODE, _sweep, pivot_candidates
from ..native import ROOT, allocate
from ..onboard_pose import ROUTE_FINAL_TURN_RAD, terminal_fraction
from ..observations import ANGLE_LIMIT
from .fsm import goal

DT = .02
GAMMA = .99
FULL_S = 135.
FEATURES = ("command_period", "active_motion", "fast_mode_change", "moving_mode_wait",
            "measured_braking", "steer_travel", "terminal_hold", "exit_center")
PRIORS = np.ones(len(FEATURES))


@lru_cache(maxsize=1)
def tuning():
    cfg=yaml.safe_load((ROOT/"vendor/chassis_sdk/config/chassis.rk3588.yaml").read_text())
    return (cfg["stream"]["steering_rate_rpm"]*math.tau/60, cfg["stream"]["drive_deceleration_rpmps"],
            cfg["wheels"]["FL"]["x_m"],cfg["wheels"]["FL"]["y_m"])


def wrap(yaw):
    return math.atan2(math.sin(yaw), math.cos(yaw))


def rotate(x, y, angle):
    c,s=math.cos(angle),math.sin(angle)
    return c*x-s*y,s*x+c*y


def servo_time(error, tolerance, cap, gain):
    """Time to tolerance under the public speed-capped proportional controller."""
    if error<=tolerance:
        return 0.
    knee=cap/gain
    return max(0.,error-max(tolerance,knee))/cap + math.log(max(1.,min(error,knee)/tolerance))/gain


def turned(error, active_s, cap):
    """Integrate the same yaw command used on every physical 20 ms frame."""
    if not cap or active_s<=0.:
        return 0.
    error_abs=abs(error)
    cruise=min(active_s,max(0.,error_abs-cap/1.6)/cap)
    left=(error_abs-cruise*cap)*math.exp(-1.6*(active_s-cruise))
    return math.copysign(error_abs-left,error)


def pursuit(dx,dy,d,speed,target_yaw_rate):
    bearing=math.atan2(dy,dx)
    if d<.023:
        return 0.,0.,target_yaw_rate
    if abs(bearing)>.48:
        return 0.,0.,max(-.30,min(.30,1.6*bearing))
    curvature=2*math.sin(bearing)/max(.12,d)
    vx=min(speed,.30/max(.001,abs(curvature)))
    return vx,0.,max(-.30,min(.30,vx*curvature))


def reference(x, a, pivot):
    dx,dy,e=goal(x)
    d=math.hypot(dx,dy)
    speed=min(.16 if x[27]<.5 else .22,.85*d)
    yaw=max(-.30,min(.30,1.6*e))
    vx=vy=w=0.
    if a==0:
        vx,vy,w=pursuit(dx,dy,d,speed,yaw)
    elif a==1:
        if d:
            vx,vy=dx*speed/d,dy*speed/d
    elif a in (2,3,4):
        w=yaw
    elif a==5:
        if d:
            vx,vy=dx*speed/d,dy*speed/d
        w=yaw
        if d<(.014 if x[27]<.5 else .017):
            vx=vy=0.
            if abs(e)<=math.radians(1.5):
                w=0.
    _,_,hx,hy=tuning()
    return vx,vy,w,hx*pivot[0],hy*pivot[1]


@dataclass
class Option:
    action: int
    mode: int
    pivot: tuple
    motion: tuple
    targets: np.ndarray
    rpm: np.ndarray
    physical: np.ndarray
    remaining: float
    terminal_exit: bool
    rotation_setup_s: float


def ordinary_scale(x, vx, vy, w):
    """Forecast the broker's 0.30 s ordinary-motion shield from its eight public sectors.

    A scalar sector is sufficient for this model only if it covers growth of
    the *whole* body in that direction. Absence of a certificate predicts the
    existing caution cap; only the live guard can distinguish caution from hold.
    """
    if not (vx or vy or w):
        return 1.
    horizon=.30
    speed=math.hypot(vx,vy)
    factor=min(1.,.08/max(speed,1.e-12),.12/max(abs(w),1.e-12))
    if factor==1. or not np.any(x[43:51]>0):
        return factor
    # Include the swept body rotation and the largest centre displacement
    # toward any bearing in each 45-degree sector during the curved motion.
    theta=w*horizon
    degrees=int(math.copysign(math.ceil(abs(math.degrees(theta))),theta))
    growth=_sweep((0,0),degrees).copy()
    if speed:
        bearing=math.atan2(vy,vx)
        headings=np.arange(8)*(math.pi/4)-bearing
        gaps=np.abs(np.arctan2(np.sin(headings),np.cos(headings)))
        closest=np.maximum(0.,gaps-math.pi/8-abs(theta))
        growth+=speed*horizon*np.maximum(0.,np.cos(closest))
    needs=growth>1.e-7
    return 1. if np.all(x[43:51][needs]*5>=growth[needs]) else factor


def one_option(x,a,pivot):
    dgoal=goal(x)
    dx,dy,e=dgoal
    d=math.hypot(dx,dy)
    spin,brake_rate,_,_=tuning()
    actual=x[:4].astype(float)*ANGLE_LIMIT
    old_mode=int(np.argmax(x[12:17]))+1
    mode=MODE[a] or old_mode
    changed=mode!=old_mode or mode==4 and tuple(x[17:19])!=tuple(pivot)
    fast=changed and x[19]>.5 and x[20]<.5
    slow=changed and not fast
    brake=max(abs(x[8:12]))*450/brake_rate if slow or a==6 else 0.
    movement=reference(x,a,pivot)
    vx,vy,w,px,py=movement
    # Sector distance zero means unknown. Only predict the capped ordinary command
    # there; receding-horizon execution still obeys the actual broker's map shield.
    if a in (0,1,2,5):
        factor=ordinary_scale(x,vx,vy,w)
        vx,vy,w=vx*factor,vy*factor,w*factor
    motion=(vx,vy,w,px,py)
    targets,rpm=allocate(motion,actual)
    targets,rpm=np.array(targets),np.array(rpm)
    steer=max(abs(targets-actual))/spin
    last=x[27]>.5 and np.max(abs(x[34:36]-x[36:38]))<.001
    capture=.030 if x[27]>.5 and not last else .023
    rotation_setup=0.
    if a in (2,3,4):
        # Native drive time starts at mode selection and includes steering at zero
        # traction. At the 3 s cap a large initial wheel move shortens the yaw arc.
        # Fit macro time once; the same setup is never added again as steer_travel.
        if abs(e)>math.radians(3):
            if changed or x[19]>.5:
                rotation_setup=steer
            active=min(3.,rotation_setup+servo_time(abs(e),math.radians(3),abs(w),1.6))
        else:
            active=0.
        steer=0.
    elif a==6:
        active=0.
    elif last or x[27]<.5:
        # XY proximity is never a termination event at P1/P5 without the
        # qualified stop. An unresolved terminal translation runs for 1.5 s.
        active=1.5
    else:
        active=min(1.5,servo_time(d,capture,max(.001,math.hypot(vx,vy)),.85)) if vx or vy else 1.5
    at_stop=d<.03 and abs(e)<=math.radians(1.5 if x[27]<.5 else 3.)
    docking=at_stop and (last or x[27]<.5 and x[32]>.5)
    if docking:
        active=0.
        brake=max(brake,max(abs(x[8:12]))*450/brake_rate)
        # A certified stationary dwell implies that traction has stopped. P1
        # leaves the applied steering alone; P5 then runs the actual centre path.
        motion=(0.,0.,0.,0.,0.)
        targets=np.zeros(4) if last else actual.copy()
        rpm=np.zeros(4);steer=0.
    exit_cost=.4+max(0.,max(abs(actual))-math.radians(1))/.5 if docking and last else 0.
    f=np.asarray((DT,active,DT*fast,.2*slow,brake,steer,.5*docking+.2*(a==6),exit_cost))
    return Option(a,mode,pivot,motion,targets,rpm,f,max(DT,float(x[51])*FULL_S),bool(docking and last),rotation_setup)


def option(x,a):
    if a==6:
        return one_option(x,a,tuple(map(int,x[17:19])))
    candidates=pivot_candidates(a,goal(x)[2])
    options=[one_option(x,a,p) for p in candidates]
    # The 7-bit ABI omits the temporary axle-midpoint fallback. Bound steering
    # travel by both legal geometric realizations and keep the higher-cost one.
    return max(options,key=lambda o:(o.physical.sum(),o.rotation_setup_s))


def estimate_time(opt, coefficients):
    return float(np.clip(opt.physical@coefficients,DT,opt.remaining))


@dataclass(frozen=True)
class PublicHorizon:
    """All alternatives within one receding search share this published spatial endpoint."""
    phase: int
    final: bool
    tail_m: float
    tail_s: float

    @classmethod
    def from_root(cls, x):
        if x[27]<.5:
            # Patrol waypoints have no slots before marker alignment.
            return cls(0,False,0.,0.)
        segment=(x[36:38].astype(float)-x[34:36])*8.
        length=float(np.linalg.norm(segment))
        if np.max(np.abs(segment))<.008:
            return cls(1,True,0.,0.)
        sector=int(round(math.atan2(segment[1],segment[0])/(math.pi/4)))%8
        cap=.08 if x[43+sector]<=0 else .22
        return cls(1,False,length,length/cap)

    def remaining_m(self,x):
        # Reaching the capture disk completes the local leg. Its already known
        # suffix was present in the cost of *every* candidate from the root.
        return max(0.,math.hypot(*goal(x)[:2])-.030)+self.tail_m

    def phi(self,x):
        return -self.remaining_m(x)/.22-abs(goal(x)[2])/.30

    def crossed(self,x):
        return self.phase==1 and not self.final and math.hypot(*goal(x)[:2])<=.030+1.e-7

def terminal_drive(x,opt,tau):
    """Integrate a physical control tick at a time in the published final leg."""
    gx,gy,start_err=goal(x)
    dist=math.hypot(gx,gy)
    rotation=ROUTE_FINAL_TURN_RAD
    initial_fraction=terminal_fraction(dist,rotation)
    dx=dy=yaw=0.
    # Switching time is included in SMDP duration, not commanded displacement.
    left=min(opt.physical[1],max(0.,tau-opt.physical[3]-opt.physical[4]))
    if opt.physical[2] or opt.physical[3] or x[19]>.5:
        left=max(0.,left-opt.physical[5])
    initial=reference(x,opt.action,(0,0))
    caution=ordinary_scale(x,*initial[:3])<1.-1.e-9 or not x[43:51].any()
    while left>1.e-9:
        dt=min(DT,left)
        bx,by=rotate(gx-dx,gy-dy,-yaw)
        dist=math.hypot(bx,by)
        err=wrap(start_err-yaw+rotation*(terminal_fraction(dist,rotation)-initial_fraction))
        speed=min(.22,.85*dist)
        wz=max(-.30,min(.30,1.6*err))
        if opt.action==0:
            vx,vy,wz=pursuit(bx,by,dist,speed,wz)
        else:
            vx,vy=(speed*bx/dist,speed*by/dist) if dist else (0.,0.)
            if opt.action==1:
                wz=0.
            elif dist<.017:
                vx=vy=0.
                if abs(err)<=math.radians(1.5):wz=0.
        if caution:
            scale=min(1.,.08/max(1.e-12,math.hypot(vx,vy)),.12/max(1.e-12,abs(wz)))
            vx,vy,wz=vx*scale,vy*scale,wz*scale
        wx,wy=rotate(vx,vy,yaw+wz*dt/2)
        dx+=wx*dt;dy+=wy*dt;yaw+=wz*dt
        left-=dt
    return dx,dy,yaw


def project(x,m,opt,tau):
    y=x.copy()
    vx,vy,w,px,py=opt.motion
    active=min(opt.physical[1],tau)
    # Rigid body centre velocity when command is specified at the pivot.
    u,v=vx+w*py,vy-w*px
    theta=w*active
    rpm=opt.rpm
    if opt.action in (2,3,4):
        # A deadline can cut off HALT or swing before the first tractive frame.
        active=min(opt.physical[1],max(0.,tau-opt.physical[3]-opt.physical[4]))
        tractive=max(0.,active-opt.rotation_setup_s)
        theta=turned(goal(x)[2],tractive,abs(w))
        final_w=math.copysign(min(abs(w),1.6*abs(goal(x)[2]-theta)),w) if tractive>0. else 0.
        rpm=opt.rpm*(final_w/w) if w else np.zeros(4)
    if abs(w)>1.e-8:
        s,c=math.sin(theta),1.-math.cos(theta)
        tx,ty=(s*u-c*v)/w,(c*u+s*v)/w
    else:
        tx,ty=u*active,v*active
    dx,dy,err=goal(x)
    initial_d=math.hypot(dx,dy)
    is_final=x[27]>.5 and np.max(abs(x[34:36]-x[36:38]))<.001
    if is_final and opt.action in (0,1,5) and not opt.terminal_exit:
        # Track the public ordinary command as the local error changes. In
        # particular a Mode 1 shim can spend the whole event rotating in place.
        tx,ty,theta = terminal_drive(x,opt,tau)
    dx,dy=rotate(dx-tx,dy-ty,-theta)
    err=wrap(err-theta)
    if is_final:
        turn=ROUTE_FINAL_TURN_RAD
        err=wrap(err+turn*(terminal_fraction(math.hypot(dx,dy),turn)-terminal_fraction(initial_d,turn)))
    if x[27]<.5:
        y[28:32]=(dx/6,dy/6,math.sin(err),math.cos(err))
    else:
        nx,ny=rotate(float(x[36])*8-tx,float(x[37])*8-ty,-theta)
        y[34:41]=(dx/8,dy/8,nx/8,ny/8,math.sin(err),math.cos(err),math.hypot(dx,dy)/8)
        # The current target and already-published following point stay in the
        # same slots for this root. The search stops at the crossing before it
        # would need a newly observed waypoint or a new map authorization.
    turn_limit=(.5*max(0.,tau-.5-.4) if opt.terminal_exit else tuning()[0]*tau)
    angles=x[:4]*ANGLE_LIMIT
    actual=angles+np.clip(opt.targets-angles,-turn_limit,turn_limit)
    y[:4]=actual/ANGLE_LIMIT
    y[4:8]=1.-np.abs(y[:4])
    y[8:12]=rpm/450.
    y[12:17]=0.
    y[11+opt.mode]=1.
    y[17:19]=opt.pivot
    y[19]=np.max(np.abs(rpm))<=.5
    changed=bool(opt.physical[2] or opt.physical[3])
    continuing=bool(x[20]>.5 and not changed)
    starts=any(opt.motion[:3]) and (opt.physical[1]>0. or not changed)
    # A neutral A6 command on an existing VelocityStream keeps its handle alive.
    # A subsequent switch still requires HALT even after measured standstill.
    y[20]=not opt.terminal_exit and (continuing or starts)
    y[21]=min(1.,tau/10 if opt.physical[2] or opt.physical[3] else x[21]+tau/10)
    if opt.action in (2,3,4):
        u,v,w=final_w*py,-final_w*px,final_w
    y[22:25]=(u/2.52,v/2.52,w/.30)
    shift=int(round(theta/(math.pi/4)))
    before=np.roll(x[43:51],-shift)
    y[43:51]=np.maximum(0.,before-(math.hypot(tx,ty)+.32*abs(theta))/5)
    y[51]=max(0.,x[51]-tau/FULL_S)
    y[52:84]=x[68:100]
    y[84:100]=0.
    y[84:88]=(y[:4]-x[:4])/2
    y[88:92]=(y[8:12]-x[8:12])/2
    y[92+opt.action]=1.
    y[99]=tau/FULL_S
    np.clip(y,-1.,1.,out=y)
    # The root safety map is not available to a hypothetical future node. Do not
    # invent a newly allowed pivot; revalidate any future actual action at execution.
    future=m.copy()
    if math.hypot(tx,ty)>1.e-8 or abs(theta)>1.e-8:
        # A root arc certificate does not cover another arc from a new pose.
        future[3:5]=False
    future[6]=not bool(y[19])
    return y,future
