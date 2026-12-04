"""Fixed-scale, named onboard telemetry. Score and simulator parameters have no actor slots."""
from collections import deque
import math
import numpy as np

ANGLE_LIMIT = math.radians(100)
RPM_LIMIT = 450.
FRAME_N, HISTORY_N, ACTION_N = 52, 3, 7
HISTORY_EXTENDED = 6
ACTOR_N = FRAME_N + HISTORY_N * 16
ACTOR_HISTORY_N = FRAME_N + HISTORY_EXTENDED * 16
SWITCH_COST = .04
PUBLIC_KEYS = frozenset(("t","angles","rpm","mode","pivot","settled","stream_active","since_switch_s",
                         "twist","attitude","phase","p1","lookahead","heading_rad","corner_m",
                         "corner_rad","sectors"))
# Ordered exactly as serialized; wheel order is FL, FR, RL, RR.
SLICES = {"steer":slice(0,4),"margin":slice(4,8),"rpm":slice(8,12),"mode":slice(12,17),
          "pivot":slice(17,19),"settled":19,"stream":20,"since_switch":21,"twist":slice(22,25),
          "pitch_roll":slice(25,27),"phase":27,"p1":slice(28,34),"lookahead":slice(34,38),
          "heading":slice(38,40),"corner":slice(40,43),"lidar":slice(43,51),"remaining_time":51}


def vector(value, n):
    a=np.asarray(value,dtype=np.float64)
    if a.shape!=(n,) or not np.isfinite(a).all():
        raise ValueError(f"expected {n} finite telemetry values")
    return a


def frame(public, remaining_s, limit_s):
    if set(public)!=PUBLIC_KEYS:
        raise ValueError(f"incorrect public keys {set(public)^PUBLIC_KEYS}")
    if not math.isfinite(limit_s) or limit_s<=0 or not math.isfinite(public["t"]):
        raise ValueError("invalid clock")
    angles=vector(public["angles"],4)
    current_mode=public["mode"]
    if current_mode not in (1,2,3,4,5) or public["phase"] not in (0,1):
        raise ValueError("unknown mode or phase")
    x=np.zeros(FRAME_N,dtype=np.float32)
    x[:4]=angles/ANGLE_LIMIT
    x[4:8]=np.maximum(0.,1.-np.abs(angles)/ANGLE_LIMIT)
    x[8:12]=vector(public["rpm"],4)/RPM_LIMIT
    x[12+current_mode-1]=1.
    x[17:19]=vector(public["pivot"],2)
    x[19:22]=(bool(public["settled"]),bool(public["stream_active"]),public["since_switch_s"]/10.)
    x[22:25]=vector(public["twist"],3)/(2.52,2.52,.30)
    x[25:27]=vector(public["attitude"],2)/(math.pi/2)
    x[27]=public["phase"]
    p1=vector(public["p1"],5)
    lookahead=vector(public["lookahead"],4)
    if public["phase"]==0:
        dx,dy,yaw,valid,age=p1
        if valid not in (0.,1.) or age<0:
            raise ValueError("invalid marker validity or age")
        x[28:34]=(dx/6.,dy/6.,math.sin(yaw),math.cos(yaw),valid,age/.5)
    else:
        h=public["heading_rad"]
        c=public["corner_rad"]
        x[34:38]=lookahead/8.
        x[38:43]=(math.sin(h),math.cos(h),public["corner_m"]/8.,math.sin(c),math.cos(c))
    x[43:51]=vector(public["sectors"],8)/5.
    x[51]=remaining_s/limit_s
    if not np.isfinite(x).all():
        raise ValueError("nonfinite public observation")
    return np.clip(x,-1.,1.)


def critic(raw):
    """Training only: friction coefficient, servo speed ratio, latency (s), true clearance (m)."""
    return np.clip(vector(raw,4)/(2.,1.5,.5,5.),-1.,1.).astype(np.float32)


class History:
    def __init__(self, length=HISTORY_N):
        self.rows=deque(maxlen=length)

    def append(self, old, current, action, tau, limit_s):
        if not 0<=action<ACTION_N or not 0<tau<=limit_s+1e-8:
            raise ValueError("invalid action history")
        row=np.zeros(16,dtype=np.float32)
        row[:4]=(vector(current["angles"],4)-vector(old["angles"],4))/(2*ANGLE_LIMIT)
        row[4:8]=(vector(current["rpm"],4)-vector(old["rpm"],4))/(2*RPM_LIMIT)
        row[8+action]=1.
        row[-1]=tau/limit_s
        self.rows.append(np.clip(row,-1.,1.))

    def actor(self,public,remaining_s,limit_s):
        padded=np.zeros((self.rows.maxlen,16),np.float32)
        if self.rows:
            padded[-len(self.rows):]=np.stack(self.rows)
        return np.concatenate((frame(public,remaining_s,limit_s),padded.ravel()))


def require_ready(ready,now):
    if ready["source_generation"]!=ready["generation"]:
        raise ValueError("sensor or encoder belongs to an earlier reset")
    t0=ready["after_t"]
    if not all(math.isfinite(v) for v in (now,t0,ready["cloud_t"],ready["imu_t"])):
        raise ValueError("invalid sensor timestamps")
    def fresh(stamp,age):
        return t0-1e-8<=stamp<=now+1e-8 and now-stamp<=age+1e-8
    if (not ready["finite_xyz"]>0 or not fresh(ready["cloud_t"],.25)
            or not fresh(ready["imu_t"],.10)
            or not all(fresh(stamp,.10) for stamp in vector(ready["joint_t"],8))):
        raise ValueError("waiting for post-reset point cloud, IMU and eight joint channels")
