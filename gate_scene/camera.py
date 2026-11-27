"""Private simulator-side ID 1 observation model. Public packets never carry world poses."""
import math
import random

import numpy as np

from .geometry import TAG, TAG_YAW, obstacle


def body_rotation(roll,pitch,yaw):
    cr,sr,cp,sp,cy,sy=math.cos(roll),math.sin(roll),math.cos(pitch),math.sin(pitch),math.cos(yaw),math.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr,cp*cr]])


def _cylinder_blocks(start,end,cx,cy,r,zmin,zmax):
    # Intersect the finite segment with both the cylindrical XY disk and its height interval.
    ray=end-start
    offset=start[:2]-(cx,cy)
    a=float(ray[:2]@ray[:2])
    b=float(offset@ray[:2])
    c=float(offset@offset)-r*r
    if a < 1e-15:
        if c>0:
            return False
        lo,hi=0.,1.
    else:
        disc=b*b-a*c
        if disc<0:
            return False
        q=math.sqrt(disc)
        lo,hi=max(0.,(-b-q)/a),min(1.,(-b+q)/a)
    if abs(ray[2])<1e-12:
        return lo<=hi and zmin<=start[2]<=zmax
    z0,z1=sorted(((zmin-start[2])/ray[2],(zmax-start[2])/ray[2]))
    return max(lo,z0)<min(hi,z1)


class TagCamera:
    def __init__(self,seed,burst=None):
        if burst is not None and (len(burst)!=2 or burst[1]<=burst[0]):
            raise ValueError("burst must contain increasing absolute simulation times")
        self.rng=random.Random(seed)
        self.burst=burst
        self.pending=[]
        self.next_sample=None
        self.last=None
        self.extrinsic=np.array([.28,0,.24])
        tilt=math.radians(35)
        self.axes=np.array([[0.,-1.,0.],[-math.cos(tilt),0.,-math.sin(tilt)],
                            [math.sin(tilt),0.,-math.cos(tilt)]])
        self.tag_basis=None
        self.cylinder=None

    def _sample(self,t,pose,surface,angle):
        if self.tag_basis is None:
            n=surface.normal(*TAG[:2])
            axis=np.array([math.cos(TAG_YAW),math.sin(TAG_YAW),0.])
            axis-=n*(axis@n)
            axis/=np.linalg.norm(axis)
            side=np.cross(n,axis)
            tag=np.array(TAG)
            corners=np.array([tag+.05*(i*axis+j*side) for i,j in ((1,1),(1,-1),(-1,-1),(-1,1))])
            self.tag_basis=(n,axis,corners)
        if self.cylinder is None or self.cylinder[0]!=angle:
            cx,cy,r,h=obstacle(angle)
            bottom=surface.height(cx,cy)
            self.cylinder=(angle,cx,cy,r,bottom,bottom+h)
        normal,axis,corners=self.tag_basis
        pos=np.asarray(pose[:3])
        rotation=body_rotation(*pose[3:])
        origin=pos+rotation@self.extrinsic
        optical=(corners-origin)@rotation@self.axes.T
        x,y,d=optical.T
        in_view=(np.all(d>0) and np.all(np.abs(x)<=d*math.tan(math.radians(35))) and
                 np.all(np.abs(y)<=d*math.tan(math.radians(27.5))) and normal@(origin-TAG)>0)
        # Draw all random variables for every acquisition so different actions share the noise realization.
        jitter=self.rng.uniform(-.02,.02)
        missed=self.rng.random()<.05
        nx,ny=self.rng.gauss(0,.01),self.rng.gauss(0,.01)
        na=self.rng.gauss(0,math.radians(1))
        blocked=(self.burst is not None and self.burst[0]<=t<self.burst[1])
        if in_view and not (missed or blocked):
            points=[*corners, np.asarray(TAG)]
            blocked=any(surface.occluded(origin,p) or _cylinder_blocks(origin,p,*self.cylinder[1:]) for p in points)
        valid=bool(in_view and not missed and not blocked)
        packet={"sample_t":float(t),"delivery_t":float(t+.08+jitter),"valid":valid,"id":1 if valid else None}
        if valid:
            rel=rotation.T@(np.asarray(TAG)-pos)
            axis_body=rotation.T@axis
            angle_rel=math.atan2(axis_body[1],axis_body[0])+na
            packet.update(x_m=float(rel[0]+nx),y_m=float(rel[1]+ny),z_m=float(rel[2]),
                          yaw_rad=math.atan2(math.sin(angle_rel),math.cos(angle_rel)))
        return packet

    def tick(self,t,body_pose,surface,angle=-30):
        if self.last is not None and t < self.last-1e-9:
            raise ValueError("Create a new TagCamera on simulation reset")
        self.last=t
        if self.next_sample is None:
            self.next_sample=t
        if t+1e-9>=self.next_sample:
            self.pending.append(self._sample(t,body_pose,surface,angle))
            # A delayed caller has only the current pose; do not fabricate poses for missed captures.
            periods=max(1,math.floor((t-self.next_sample+1e-9)/.1)+1)
            self.next_sample+=periods*.1
        ready=[p for p in self.pending if p["delivery_t"]<=t+1e-9]
        self.pending=[p for p in self.pending if p["delivery_t"]>t+1e-9]
        return ready
