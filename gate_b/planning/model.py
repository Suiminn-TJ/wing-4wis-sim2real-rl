"""Public short-horizon approximation of the H16 primitives, with the native SDK allocator."""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import numpy as np
import yaml

from ..actions import MODE, _sweep, pivot_candidates, progress_mask
from ..native import ROOT, allocate
from ..onboard_pose import (CAPTURE_M, MODE1_TRANSLATION_DEADBAND_M, P5_CONTROL_M, capture_geometry,
                           endpoint_captured, exit_wheels_straight, marker_in_capture_band, primitive_velocity)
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


def reference(x, a, pivot):
    dx,dy,e=goal(x)
    last=bool(x[27]>.5 and np.max(abs(x[34:36]-x[36:38]))<.001)
    patrol=bool(x[27]>.5)
    valid=patrol or marker_in_capture_band(math.hypot(dx,dy),x[32]>.5)
    vx,vy,w=primitive_velocity(a,int(patrol),dx,dy,e,last,valid,x[:4].astype(float)*ANGLE_LIMIT)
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
        if abs(e)>=math.radians(3):
            if changed or x[19]>.5:
                rotation_setup=steer
            to_band=servo_time(abs(e),math.radians(3),abs(w),1.6)
            # The physical event uses strictly <3 degrees, checked after a
            # control tick. Project to the first tick *past* the boundary.
            active=min(3.,rotation_setup+(math.floor(to_band/DT)+1)*DT)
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
    at_endpoint=(last or x[27]<.5) and endpoint_captured(d,e,x[27]<.5,x[32]>.5)
    docking=at_endpoint and (not last or exit_wheels_straight(actual))
    if at_endpoint and not docking and not any((vx,vy,w)):
        mode=old_mode
        pivot=tuple(map(int,x[17:19]))
        fast=slow=False
        steer=0.
        targets=actual.copy()
    if docking:
        active=0.;mode=old_mode;pivot=tuple(map(int,x[17:19]))
        fast=slow=False
        brake=max(abs(x[8:12]))*450/brake_rate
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


def exit_duration(opt):
    """Physical lower bound including brake, business dwell, H16 travel and confirmation."""
    return float(opt.physical[[0,4,6,7]].sum())


def exit_bonus(opt, tau, successor):
    """Score only a completed public-model release. The hard deadline wins a tie."""
    if tau>=opt.remaining-1.e-8:
        return -20.
    if not opt.terminal_exit or tau+1.e-8<exit_duration(opt):
        return 0.
    dx,dy,yaw=goal(successor)
    ready=(successor[19]>.5 and successor[20]<.5
           and np.max(np.abs(successor[8:12]))*450<=.5
           and np.max(np.abs(successor[:4]))<=.01+1.e-8
           and capture_geometry(math.hypot(dx,dy),yaw,False))
    return 40. if ready else 0.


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

    @property
    def capture_m(self):
        if self.phase == 0:
            return MODE1_TRANSLATION_DEADBAND_M
        return P5_CONTROL_M if self.final else CAPTURE_M

    def remaining_m(self,x):
        # Reaching the capture disk completes the local leg. Its already known
        # suffix was present in the cost of *every* candidate from the root.
        return max(0.,math.hypot(*goal(x)[:2])-self.capture_m)+self.tail_m

    def phi(self,x):
        return -self.remaining_m(x)/.22-abs(goal(x)[2])/.30

    def crossed(self,x):
        return self.phase==1 and not self.final and math.hypot(*goal(x)[:2])<=.030+1.e-7

def terminal_drive(x,opt,tau):
    """Integrate a physical control tick at a time in the published final leg."""
    gx,gy,start_err=goal(x)
    dx=dy=yaw=0.
    # Switching time is included in SMDP duration, not commanded displacement.
    left=min(opt.physical[1],max(0.,tau-opt.physical[3]-opt.physical[4]-(DT if opt.physical[3] else 0.)))
    angles=x[:4].astype(float)*ANGLE_LIMIT
    spin=tuning()[0]
    if opt.physical[2] or opt.physical[3] or x[19]>.5:
        left=max(0.,left-opt.physical[5])
        angles += np.clip(opt.targets-angles,-spin*opt.physical[5],spin*opt.physical[5])
    initial=reference(x,opt.action,(0,0))
    caution=ordinary_scale(x,*initial[:3])<1.-1.e-9 or not x[43:51].any()
    while left>1.e-9:
        dt=min(DT,left)
        bx,by=rotate(gx-dx,gy-dy,-yaw)
        vx,vy,wz=primitive_velocity(opt.action,1,bx,by,wrap(start_err-yaw),True,True,angles)
        angles += np.clip(opt.targets-angles,-spin*dt,spin*dt)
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
    # Moving mode changes cannot earn displacement from the new option
    # before the command tick, measured braking and standstill confirmation.
    wait = sum(opt.physical[[0, 3, 4]]) if opt.physical[3] else 0.
    active=min(opt.physical[1],max(0.,tau-wait))
    holding = wait > 0. and tau <= wait
    if holding:
        vx=vy=w=0.
    u,v=vx+w*py,vy-w*px
    theta=w*active
    rpm=opt.rpm
    if opt.action in (2,3,4):
        if not wait:
            active=min(active,max(0.,tau-opt.physical[4]))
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
    is_final=x[27]>.5 and np.max(abs(x[34:36]-x[36:38]))<.001
    if is_final and opt.action in (0,1,5) and not opt.terminal_exit and not holding:
        # Track the public ordinary command as the local error changes. In
        # particular a Mode 1 shim can spend the whole event rotating in place.
        tx,ty,theta = terminal_drive(x,opt,tau)
    dx,dy=rotate(dx-tx,dy-ty,-theta)
    err=wrap(err-theta)
    if x[27]<.5:
        y[28:32]=(dx/6,dy/6,math.sin(err),math.cos(err))
    else:
        nx,ny=rotate(float(x[36])*8-tx,float(x[37])*8-ty,-theta)
        y[34:41]=(dx/8,dy/8,nx/8,ny/8,math.sin(err),math.cos(err),math.hypot(dx,dy)/8)
        # The current target and already-published following point stay in the
        # same slots for this root. The search stops at the crossing before it
        # would need a newly observed waypoint or a new map authorization.
    if opt.terminal_exit:
        # Physical order: brake, stationary business dwell, H16 quiet/confirm
        # windows and the rate-limited travel to the one-degree band.
        available=tau-opt.physical[0]-opt.physical[4]-opt.physical[6]-.4
        turn_limit=.5*max(0.,available)
    else:
        turn_limit=tuning()[0]*max(0.,tau-wait)
    angles=x[:4]*ANGLE_LIMIT
    actual=angles+np.clip(opt.targets-angles,-turn_limit,turn_limit)
    y[:4]=actual/ANGLE_LIMIT
    y[4:8]=1.-np.abs(y[:4])
    if holding:
        brake_s = opt.physical[4]
        fraction = max(0., 1. - max(0., tau - DT) / brake_s) if brake_s else 0.
        rpm = x[8:12].astype(float) * 450. * fraction
    y[8:12]=rpm/450.
    y[12:17]=0.
    if holding:
        y[12:19]=x[12:19]
    else:
        y[11+opt.mode]=1.
        y[17:19]=opt.pivot
    y[19]=np.max(np.abs(rpm))<=.5
    changed=bool(opt.physical[2] or opt.physical[3])
    continuing=bool(x[20]>.5 and not changed)
    starts=any(opt.motion[:3]) and (opt.physical[1]>0. or not changed)
    # A neutral A6 command on an existing VelocityStream keeps its handle alive.
    # A subsequent switch still requires HALT even after measured standstill.
    y[20]=not holding and not opt.terminal_exit and (continuing or starts)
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
    # Ordinary options may become legal again at the next public geometry.
    # Retain only inherited pivot evidence: a hypothetical map cannot certify it.
    future[:3]=True
    return y,progress_mask(future,err,bool(is_final),math.hypot(dx,dy),bool(y[19]))
