"""Private raster lidar transducer. Only dated local XYZ, joint readiness and IMU leave this layer."""
from functools import lru_cache
import math
import time

import numpy as np
from gate_a.ros_sensors import SensorWindow,euler_yaw_rate
from gate_scene.geometry import ROI, obstacle
from gate_b.scan import LIDAR_Z
from .terrain import source_surface

CELL = .04


@lru_cache(maxsize=1)
def terrain_samples():
    """Rasterize original uppermost intersections; empty cells have no return."""
    s = source_surface()
    xs = ROI[0] + np.arange(round((ROI[1]-ROI[0])/CELL)+1)*CELL
    ys = ROI[2] + np.arange(round((ROI[3]-ROI[2])/CELL)+1)*CELL
    z = np.full((len(ys),len(xs)), -np.inf)
    for i, det in enumerate(s.det):
        if abs(det) <= 1e-12: continue
        i0,i1 = xs.searchsorted(s.lo[i,0]-1e-9),xs.searchsorted(s.hi[i,0]+1e-9,side="right")
        j0,j1 = ys.searchsorted(s.lo[i,1]-1e-9),ys.searchsorted(s.hi[i,1]+1e-9,side="right")
        if i0>=i1 or j0>=j1: continue
        a,u,v = s.tri[i,0],s.u[i],s.v[i]
        dx,dy = xs[i0:i1]-a[0],ys[j0:j1,None]-a[1]
        l,m = (dx*v[1]-dy*v[0])/det,(dy*u[0]-dx*u[1])/det
        h = z[j0:j1,i0:i1]
        np.maximum(h,a[2]+l*u[2]+m*v[2],out=h,where=(l>=-1e-8)&(m>=-1e-8)&(l+m<=1+1e-8))
    return xs,ys,z


def rotation(roll,pitch,yaw):
    cy,sy,cp,sp,cr,sr = math.cos(yaw),math.sin(yaw),math.cos(pitch),math.sin(pitch),math.cos(roll),math.sin(roll)
    return np.array(((cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr),
                     (sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr),(-sp,cp*sr,cp*cr)))


class RasterLidar:
    def __init__(self,angle):
        self.x,self.y,self.height = terrain_samples()
        cx,cy,self.radius,h = obstacle(angle)
        self.post_center = np.array([cx,cy])
        self.post_base = source_surface().height(cx,cy)
        self.post_top = self.post_base+h
        # Sample the visible cylinder skin finely enough to retain its angular silhouette.
        phi = np.linspace(0,2*math.pi,96,endpoint=False)
        hh,theta = np.meshgrid(np.linspace(0,h,29),phi,indexing="ij")
        self.post = np.column_stack((cx+self.radius*np.cos(theta.ravel()),
                      cy+self.radius*np.sin(theta.ravel()),self.post_base+hh.ravel()))

    def scan(self,pose):
        xyz = np.asarray(pose[:3])
        mat = rotation(*pose[3:])
        origin = xyz+LIDAR_Z*mat[:,2]
        i0,i1 = self.x.searchsorted(origin[0]-4),self.x.searchsorted(origin[0]+4,side="right")
        j0,j1 = self.y.searchsorted(origin[1]-4),self.y.searchsorted(origin[1]+4,side="right")
        heights = self.height[j0:j1,i0:i1]
        jj,ii = np.nonzero(np.isfinite(heights) & (abs(heights-origin[2])<1.4))
        ground = np.column_stack((self.x[i0+ii],self.y[j0+jj],heights[jj,ii]))
        # Intersect each ray segment with the closed post before publishing a return.
        center = self.post_center-origin[:2]
        if center@center < (4+self.radius)**2 and len(ground):
            d = ground[:,:2]-origin[:2]
            a = np.einsum('ij,ij->i',d,d)
            dot = d@center
            disc = dot*dot-a*(center@center-self.radius**2)
            t = (dot-np.sqrt(np.maximum(0.,disc)))/np.maximum(a,1e-12)
            at_z = origin[2] + t*(ground[:,2]-origin[2])
            shadow = (disc>=0)&(t>0)&(t<1)&(at_z>=self.post_base)&(at_z<=self.post_top)
            ground=ground[~shadow]
            # Only include near wall; the rear wall cannot generate an independent measurement.
            normal=self.post[:,:2]-self.post_center
            visible=np.einsum('ij,ij->i',normal,origin[:2]-self.post[:,:2])>=0
            ground=np.concatenate((ground,self.post[visible]))
        local = (ground-origin)@mat
        distance = np.einsum("ij,ij->i",local,local)
        az = np.arctan2(local[:,1],local[:,0])
        el = np.arctan2(local[:,2],np.hypot(local[:,0],local[:,1]))
        keep = (distance<=16)&(abs(el)<=np.pi/12)&(distance>1e-8)
        local,distance,az,el=local[keep],distance[keep],az[keep],el[keep]
        # Resolve first returns in angle space before enforcing the published near gate.
        bins = (np.rint((el+np.pi/12)*31/(np.pi/6)).astype(int)*440+
                np.rint((az+np.pi)*439/(2*np.pi)).astype(int))
        nearest=np.full(440*32,np.inf)
        np.minimum.at(nearest,bins,distance)
        valid=(distance==nearest[bins])&(distance>=.9**2)&(abs(local[:,2])<=1.)
        return local[valid].astype(np.float32)


class BoardSensors(SensorWindow):
    def __init__(self,angle,physics):
        super().__init__()
        self.physics=physics
        self.wheel_pos=[physics.model.jnt_qposadr[physics.model.joint(n+"_spin").id] for n in ("fl","fr","rl","rr")]
        self.lidar=RasterLidar(angle)
        self.last_cloud=None

    def capture(self,frame,t,generation):
        if generation!=self.generation or t<=self.floor:
            return
        stamp=time.time_ns()
        for i in (4,9,14,19):
            roll,pitch=frame.poses[i,3:5]
            _,q,r=frame.sensors[i,:3]
            self.put("imu",round(t+(i-19)*.001,9),stamp,
                     (float(r),float(pitch),float(roll),euler_yaw_rate(pitch,roll,q,r)))
        count=sum(math.isfinite(x) and math.isfinite(v) for x,v in zip(frame.angles,frame.steer_rates))
        count+=sum(math.isfinite(q) and math.isfinite(v) for q,v in
                   zip(self.physics.data.qpos[self.wheel_pos],frame.rpm))
        self.put("joints",t,stamp,count)
        tick=round(t*50)
        if tick%5==0 and self.last_cloud!=(generation,tick):
            cloud=self.lidar.scan(frame.pose)
            self.put("cloud",t,stamp,(len(cloud),cloud))
            self.last_cloud=(generation,tick)
