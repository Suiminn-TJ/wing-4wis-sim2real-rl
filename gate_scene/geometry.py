"""Original C919 surface and deterministic Gate A mission geometry (metres, radians)."""
from functools import cached_property, lru_cache
import math
from pathlib import Path
import re

import numpy as np

from bench.scene.prepare import POSE, SCALE, WING


ROOT = Path(__file__).resolve().parents[1]
TAG = (-42.0656, -94.7850, 4.1819)
TAG_YAW = math.radians(-30)
P1 = (-42.49, -94.54)
ROI = (-47.0, -34.0, -101.0, -88.0)
GRID = 0.05
LENGTH, WIDTH = 0.50, 0.40
WHEELS = ((.185, .130), (.185, -.130), (-.185, .130), (-.185, -.130))


@lru_cache(maxsize=1)
def real_route():
    path = ROOT / "assets/route/putn_waypoint_generator/src/sample_waypoints.h"
    source = path.read_text().split("nav_msgs::Path wing()", 1)[1].split("return waypoints;", 1)[0]
    numbers = re.findall(r"pt\.pose\.position\.[xyz]\s*=\s*([-\d.]+);", source)
    values = tuple(map(float, numbers))
    if len(values) != 15:
        raise ValueError("Expected the frozen five xyz waypoints")
    return tuple(zip(values[::3], values[1::3], values[2::3]))


def route(angle=-30):
    if angle not in (-30, -40):
        raise ValueError("Approved route angles are -30 and -40 degrees")
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    x0, y0, _ = real_route()[0]
    return [(P1[0] + c*(x-x0) - s*(y-y0), P1[1] + s*(x-x0) + c*(y-y0))
            for x, y, _ in real_route()]


def entry(angle=-30):
    # Both routes perform the very same -30 degree marker approach before diverging.
    p = route(angle)[0]
    return p[0] - .6*math.cos(TAG_YAW), p[1] - .6*math.sin(TAG_YAW)


@lru_cache(maxsize=2)
def obstacle(angle=-30):
    points = np.asarray(route(angle))
    fourth = points[3]
    rays = points[[2, 4]] - fourth
    outward = -np.sum(rays / np.linalg.norm(rays, axis=1)[:, None], axis=0)
    cx, cy = fourth + .49 * outward / np.linalg.norm(outward)
    return float(cx), float(cy), .12, .40


def projected_box(x,y,yaw,roll=0.,pitch=0.):
    """Yaw-aligned conservative footprint of the tilted wheel and base collision geometry."""
    c,s=math.cos(yaw),math.sin(yaw)
    cr,sr,cp,sp=math.cos(roll),math.sin(roll),math.cos(pitch),math.sin(pitch)
    zmid,half_z=(.1385-.0535)/2,(.1385+.0535)/2
    ox,oy=sp*cr*zmid,-sr*zmid
    half_x=abs(cp)*LENGTH/2+abs(sp*sr)*WIDTH/2+abs(sp*cr)*half_z
    half_y=abs(cr)*WIDTH/2+abs(sr)*half_z
    return x+c*ox-s*oy,y+s*ox+c*oy,c,s,half_x,half_y


def post_clearance(box,angle):
    x,y,c,s,half_x,half_y=box
    cx,cy,r,_=obstacle(angle)
    dx,dy=cx-x,cy-y
    fx=abs(c*dx+s*dy)-half_x
    fy=abs(-s*dx+c*dy)-half_y
    return math.hypot(max(fx,0.),max(fy,0.))+min(max(fx,fy),0.)-r


class WingSurface:
    """Bin original triangles; query the highest physical intersection inside the approved wing ROI."""
    bucket = .25

    def __init__(self):
        dtype = np.dtype([("normal","<f4",(3,)), ("points","<f4",(3,3)), ("attr","<u2")])
        with WING.open("rb") as source:
            source.read(80)
            count = int.from_bytes(source.read(4), "little")
            facets = np.fromfile(source, dtype=dtype, count=count)
            if len(facets) != count or source.read(1):
                raise ValueError("STL length does not match header")
        points = facets["points"].astype(np.float64) * SCALE + POSE
        low, high = points[:, :, :2].min(1), points[:, :, :2].max(1)
        inside = ((low[:,0] <= ROI[1]) & (high[:,0] >= ROI[0]) &
                  (low[:,1] <= ROI[3]) & (high[:,1] >= ROI[2]))
        self.tri = points[inside]
        self.lo, self.hi = low[inside], high[inside]
        self.u = self.tri[:,1] - self.tri[:,0]
        self.v = self.tri[:,2] - self.tri[:,0]
        self.det = self.u[:,0] * self.v[:,1] - self.u[:,1]*self.v[:,0]
        bins = {}
        for i,(lo,hi) in enumerate(zip(self.lo,self.hi)):
            for bx in range(math.floor(max(lo[0], ROI[0])/self.bucket),
                            math.floor(min(hi[0], ROI[1])/self.bucket)+1):
                for by in range(math.floor(max(lo[1], ROI[2])/self.bucket),
                                math.floor(min(hi[1], ROI[3])/self.bucket)+1):
                    bins.setdefault((bx,by),[]).append(i)
        self.bins = {k:np.asarray(ids,dtype=np.intp) for k,ids in bins.items()}

    def _raw_top(self, x, y):
        if not (ROI[0] <= x <= ROI[1] and ROI[2] <= y <= ROI[3]):
            return math.nan
        ids = self.bins.get((math.floor(x/self.bucket),math.floor(y/self.bucket)))
        if ids is None:
            return math.nan
        ids = ids[np.abs(self.det[ids]) > 1e-12]
        if len(ids) == 0:
            return math.nan
        a = self.tri[ids,0]
        u,v = self.u[ids], self.v[ids]
        dx,dy = x-a[:,0],y-a[:,1]
        l = (dx*v[:,1]-dy*v[:,0])/self.det[ids]
        m = (dy*u[:,0]-dx*u[:,1])/self.det[ids]
        hit = (l >= -1e-8) & (m >= -1e-8) & (l+m <= 1+1e-8)
        if not np.any(hit):
            return math.nan
        return float(np.max((a[:,2]+l*u[:,2]+m*v[:,2])[hit]))

    def height(self, x, y):
        z = self._raw_top(x,y)
        if not 2.5 < z < 6.0:
            raise ValueError(f"Point outside upper-wing mask: ({x:.4f}, {y:.4f})")
        return z

    def normal(self,x,y):
        step = .01
        dx = (self.height(x+step,y) - self.height(x-step,y))/(2*step)
        dy = (self.height(x,y+step) - self.height(x,y-step))/(2*step)
        n = np.array([-dx,-dy,1.0])
        return n / np.linalg.norm(n)

    @cached_property
    def boundary(self):
        # Rasterise the original top surface. Empty cells and cells outside the wing height band are unsupported.
        xs = np.arange(round((ROI[1]-ROI[0])/GRID)+1)*GRID + ROI[0]
        ys = np.arange(round((ROI[3]-ROI[2])/GRID)+1)*GRID + ROI[2]
        heights = np.full((len(ys),len(xs)), -np.inf)
        for i,det in enumerate(self.det):
            if abs(det) < 1e-12:
                continue
            i0,i1 = np.searchsorted(xs,self.lo[i,0]-1e-9), np.searchsorted(xs,self.hi[i,0]+1e-9,side="right")
            j0,j1 = np.searchsorted(ys,self.lo[i,1]-1e-9), np.searchsorted(ys,self.hi[i,1]+1e-9,side="right")
            if i1<=i0 or j1<=j0:
                continue
            a,u,v=self.tri[i,0],self.u[i],self.v[i]
            dx,dy=xs[i0:i1]-a[0],ys[j0:j1,None]-a[1]
            l,m=(dx*v[1]-dy*v[0])/det,(dy*u[0]-dx*u[1])/det
            use=(l>=-1e-8) & (m>=-1e-8) & (l+m<=1+1e-8)
            current=heights[j0:j1,i0:i1]
            np.maximum(current,a[2]+l*u[2]+m*v[2],out=current,where=use)
        valid = np.pad((heights>2.5) & (heights<6.0),1)
        neighbours=np.zeros_like(valid)
        neighbours[1:,:] |= valid[:-1,:]
        neighbours[:-1,:] |= valid[1:,:]
        neighbours[:,1:] |= valid[:,:-1]
        neighbours[:,:-1] |= valid[:,1:]
        j,i=np.nonzero(~valid & neighbours)
        return (i-1)*GRID+ROI[0], (j-1)*GRID+ROI[2]

    def clearance(self,x,y,yaw,angle=-30,roll=0.0,pitch=0.0):
        box=projected_box(x,y,yaw,roll,pitch)
        ox,oy,c,s,half_x,half_y=box
        bx,by=self.boundary
        dx,dy=bx-ox,by-oy
        fx,fy=np.abs(c*dx+s*dy)-half_x,np.abs(-s*dx+c*dy)-half_y
        dist=np.hypot(np.maximum(fx,0),np.maximum(fy,0))+np.minimum(np.maximum(fx,fy),0)
        edge=float(np.min(dist))-GRID/math.sqrt(2)
        top=self._raw_top(x,y)
        if not 2.5 < top < 6:
            edge=-abs(edge)
        near=post_clearance(box,angle)
        return {"edge_m":edge,"obstacle_m":near,"min_m":min(edge,near)}

    def occluded(self, start, end):
        """Segment-triangle intersection excluding the camera and the last 2 mm of the tag itself."""
        start,end = np.asarray(start),np.asarray(end)
        ray=end-start
        length=np.linalg.norm(ray)
        if length <= .002:
            return False
        # Query every bucket of the segment's planar bounding box.
        ids=set()
        lo,hi=np.minimum(start,end),np.maximum(start,end)
        for bx in range(math.floor(lo[0]/self.bucket),math.floor(hi[0]/self.bucket)+1):
            for by in range(math.floor(lo[1]/self.bucket),math.floor(hi[1]/self.bucket)+1):
                ids.update(self.bins.get((bx,by),()))
        if not ids:
            return False
        ids=np.fromiter(ids,dtype=np.intp)
        cross=np.cross(ray,self.v[ids])
        det=np.einsum("ij,ij->i",self.u[ids],cross)
        use=np.abs(det)>1e-12
        ids,cross,det=ids[use],cross[use],det[use]
        tvec=start-self.tri[ids,0]
        u=np.einsum("ij,ij->i",tvec,cross)/det
        q=np.cross(tvec,self.u[ids])
        v=q@ray/det
        t=np.einsum("ij,ij->i",self.v[ids],q)/det
        return bool(np.any((u>=0)&(v>=0)&(u+v<=1)&(t>1e-8)&(t<1-.002/length)))
