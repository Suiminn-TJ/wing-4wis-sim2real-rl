"""Public rolling grid from lidar returns, captured IMU and wheel odometry (x forward, y left)."""
from collections import deque
import math

import numpy as np


BODY_HALF = (.25, .20)
WHEELS = np.array(((.185,.130), (.185,-.130), (-.185,.130), (-.185,-.130)))
WHEEL_RADIUS = .0535
# The tyre is 41 mm wide; 6 mm static compression bounds the nominal longitudinal patch.
PATCH_RADIUS = math.hypot(.041/2, math.sqrt(2*WHEEL_RADIUS*.006-.006**2))
LIDAR_Z = .20
NOISE_PAD = 3*.008
SCAN_MAX_AGE = .25
# These are public observation thresholds, not bounds on real slip or unseen objects.
MIN_OBSTACLE_MARGIN = .0092
# At the 0.08 m/s caution cap, 8 s covers just 0.64 m of the 0.90 m near blind zone.
# Retain directly witnessed cells across a continuous approach of at most 2 m / 25 s.
MEMORY_DISTANCE_M = 2.
MEMORY_MAX_S = 25.
# Only an actual anchored tyre-support return/connected patch gets this static-wing lifetime.
STATIC_SUPPORT_MAX_S = 120.
STATIC_SUPPORT_DISTANCE_M = 12.
BODY_CORNER_M = math.hypot(*BODY_HALF)


class SectorMap:
    def __init__(self, cell=.04, lifetime=8.):
        if not (.01 <= cell <= .10 and 0 < lifetime <= 30):
            raise ValueError("invalid local grid resolution or age")
        self.cell, self.lifetime = cell, lifetime
        self.size = math.ceil(10./cell)
        # Layers 0–4 hold support/free/occupied/drop/shadow stamps; layer 5 stores
        # cumulative public wheel odometry when that support was measured.
        self.layers = np.full((6,self.size,self.size), -np.inf, dtype=np.float64)
        self.origin = None
        self.last = -math.inf
        self.last_pose = None
        self.cached = None
        self.obstacle_margin = math.inf
        self.stats = {}
        self.witness_trace = None
        self.negative_witness = None
        self.occupied_history = deque()
        self.motion_history = deque()
        self.travel = 0.
        self.obstacle_cache = None
        self.last_obstacle_xyz = self.last_support_xyz = np.empty((0,3))
        self.last_obstacle_xy = self.last_support_xy = np.empty((0,2))

    def enable_witness_trace(self):
        # Diagnostic-only latest positive support/free timestamp and cumulative odometry.
        self.witness_trace=np.full((4,self.size,self.size),-np.inf)

    def _center(self, pose):
        center = np.floor(np.asarray(pose[:2])/self.cell).astype(int)
        if self.origin is None:
            self.origin = center-self.size//2
            return
        offset = center-(self.origin+self.size//2)
        if max(abs(offset)) < self.size//8:
            return
        self.origin += offset
        self.layers = np.roll(self.layers, (-int(offset[0]),-int(offset[1])), axis=(1,2))
        if self.witness_trace is not None:
            self.witness_trace=np.roll(self.witness_trace,(-int(offset[0]),-int(offset[1])),axis=(1,2))
        for axis, shift in enumerate(offset, start=1):
            if shift:
                clear = [slice(None)]*3
                clear[axis] = slice(-shift,None) if shift>0 else slice(None,-shift)
                self.layers[tuple(clear)] = -np.inf
                if self.witness_trace is not None:self.witness_trace[tuple(clear)]=-np.inf

    def _indices(self, xy):
        return np.floor(xy/self.cell).astype(int)-self.origin

    def _mark(self, layer, xy, stamp):
        if len(xy):
            ix = self._indices(xy)
            ix = ix[((ix>=0)&(ix<self.size)).all(axis=1)]
            self.layers[layer,ix[:,0],ix[:,1]] = stamp
            if layer==0:
                self.layers[5,ix[:,0],ix[:,1]]=self.travel if math.isfinite(stamp) else -np.inf
            if self.witness_trace is not None and layer<2 and math.isfinite(stamp):
                self.witness_trace[layer,ix[:,0],ix[:,1]]=stamp
                self.witness_trace[layer+2,ix[:,0],ix[:,1]]=self.travel

    def observe(self, stamp, xyz, pose, attitude=None):
        """Register a measured scan at its own stamp. Missing or invalid IMU does not refresh it."""
        if stamp is None or not math.isfinite(stamp) or stamp <= self.last or xyz is None or attitude is None:
            return False
        points = np.asarray(xyz)
        if (points.ndim!=2 or points.shape[1]!=3 or len(pose)!=3 or len(attitude)!=2 or
                not np.isfinite((*pose,*attitude)).all()):
            return False
        points = points[np.isfinite(points).all(axis=1)]
        points = points[(np.linalg.norm(points,axis=1)>=.9-1e-6) & (np.abs(points[:,:2])<=4).all(axis=1)]
        if not len(points):
            return False
        self._center(pose)
        if self.last_pose is not None:
            dt = stamp-self.last
            jump = math.dist(pose[:2], self.last_pose[:2])
            yaw_jump = abs(math.remainder(pose[2]-self.last_pose[2],math.tau))
            if dt>SCAN_MAX_AGE or jump>.08+.35*dt or yaw_jump>.12+.35*dt:
                self.layers.fill(-np.inf)
                if self.witness_trace is not None:self.witness_trace.fill(-np.inf)
                self.occupied_history.clear()
                if self.negative_witness is not None:
                    self.negative_witness.clear()
                self.motion_history.clear()
                self.travel=0.
            else:
                self.travel+=jump+BODY_CORNER_M*yaw_jump
        self.motion_history.append((stamp,self.travel))
        while (len(self.motion_history)>512 or stamp-self.motion_history[0][0]>MEMORY_MAX_S
               or self.travel-self.motion_history[0][1]>MEMORY_DISTANCE_M):
            self.motion_history.popleft()
        x,y,yaw = pose
        roll,pitch = attitude
        cr,sr = math.cos(roll),math.sin(roll)
        cp,sp = math.cos(pitch),math.sin(pitch)
        cy,sy = math.cos(yaw),math.sin(yaw)
        # Rz(yaw) Ry(pitch) Rx(roll); never obtain static or dynamic truth TF.
        matrix = np.array(((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
                           (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
                           (-sp,   cp*sr,          cp*cr)))
        origin = np.array((x,y)) + LIDAR_Z*matrix[:2,2]
        offsets = points@matrix[:2].T
        xy = origin+offsets
        # Distance along the instantaneous chassis normal to its nominal tyre tangent.
        # This avoids mistaking an inclined wing for an upright obstacle in level XY.
        height = points[:,2]+LIDAR_Z+WHEEL_RADIUS
        az = np.arctan2(points[:,1],points[:,0])
        elev = np.arctan2(points[:,2],np.hypot(points[:,0],points[:,1]))
        slots = np.rint((az+math.pi)*439/math.tau).astype(int)
        rings = np.rint((elev+math.pi/12)*31/(math.pi/6)).astype(int)
        radius = np.hypot(points[:,0],points[:,1])
        # Estimate the local wing tangent from adjacent actual returns. Positive and
        # negative height residuals stay separate; the nominal axle plane alone is not
        # a terrain classifier. Reject steep, discontinuous or unanchored surfaces.
        bins = np.floor((az+math.pi)*24/math.tau).astype(int)%24
        apparent = height/np.maximum(radius,.1)
        eligible = (abs(apparent)<=math.tan(math.radians(15))) & (height < .18) & (radius<=3.)
        slope = np.full(24,np.nan)
        for bin_id in range(24):
            neighbors = ((bins-bin_id+12)%24)-12
            values = apparent[(abs(neighbors)<=1)&eligible]
            if len(values)>=8:
                # A wall contributes returns on many vertical beams at one range.
                # Pick the densest slope cluster; use its median to reject those outliers.
                edges = np.arange(-.28,.301,.035)
                hist = np.histogram(values,bins=edges)[0]
                i = int(np.argmax(hist))
                group = values[(values>=edges[i]-.0175)&(values<=edges[i+1]+.0175)]
                slope[bin_id] = np.median(group)
        close = eligible & (radius<=2.0)
        surface_ok = False
        intercept = None
        predicted = radius*slope[bins]
        if close.sum()>=45:
            raw_xy=points[:,:2]
            # Bounded-area Cartesian cells give the central fit equal spatial weight,
            # independent of ray density. A quadratic accommodates local wing curvature.
            ix=np.floor(raw_xy[close]/.18).astype(int)
            _,rev=np.unique(ix,axis=0,return_inverse=True)
            cnt=np.bincount(rev)
            xx=np.bincount(rev,raw_xy[close,0])/cnt
            yy=np.bincount(rev,raw_xy[close,1])/cnt
            zz=np.bincount(rev,height[close])/cnt
            xx,yy,zz=xx[cnt>=2],yy[cnt>=2],zz[cnt>=2]
            bearings=np.sort(np.arctan2(yy,xx))
            angle_gap=np.diff(np.r_[bearings,bearings[0]+math.tau]).max() if len(bearings) else math.tau
            X=np.column_stack((np.ones(len(xx)),xx,yy,xx*xx,xx*yy,yy*yy))
            kept=np.ones(len(xx),dtype=bool)
            for repeat in range(4):
                if kept.sum()<15:break
                coef,_,rank,_=np.linalg.lstsq(X[kept],zz[kept],rcond=None)
                if rank!=6 or angle_gap>=math.pi:break
                error=abs(zz-X@coef)
                scale=max(.012,2.8*np.median(error[kept]))
                keep2=error<=scale
                if (kept==keep2).all() or repeat==3:
                    b0,ax,ay,qx,qxy,qy=coef
                    surface_ok=(kept.mean()>=.55 and np.median(error[kept])<=.02 and abs(b0)<=NOISE_PAD+.008 and math.hypot(ax,ay)<=math.tan(math.radians(25))
                                and max(abs(qx),abs(qy),abs(qxy))<.46)
                    if surface_ok:
                        x0,y0=raw_xy.T
                        predicted=b0+ax*x0+ay*y0+qx*x0*x0+qxy*x0*y0+qy*y0*y0
                    intercept=float(b0)
                    break
                kept=keep2
        residual = height-predicted
        band = NOISE_PAD+.008+radius*math.tan(math.radians(.75))
        ground = abs(residual)<=band
        # A measured vertical stack inside a grid cell establishes a column. Retain
        # points above the hull if the same measured column extends down to its band.
        columns,rev = np.unique(np.floor(points[:,:2]/self.cell).astype(int),axis=0,return_inverse=True)
        low_z,high_z = np.full(len(columns),np.inf),np.full(len(columns),-np.inf)
        np.minimum.at(low_z,rev,height)
        np.maximum.at(high_z,rev,height)
        stack = ((high_z-low_z)[rev] > WHEEL_RADIUS+NOISE_PAD)
        stack &= low_z[rev]-predicted<.20
        high = ((stack&(residual>NOISE_PAD)) |
                ((residual>band)&(residual<=.20+NOISE_PAD))) & (residual<.50)
        support = ground & ~high & surface_ok & (radius<=2.)
        low = (residual < -band) & surface_ok
        self.last_obstacle_xyz,self.last_obstacle_xy = points[high].copy(),xy[high].copy()
        self.last_support_xyz,self.last_support_xy = points[support].copy(),xy[support].copy()
        # A new ambiguous terrain return invalidates older support at its location.
        # Failure to anchor the current surface must not leave a displaced deck certified.
        if not surface_ok:
            self._mark(0,xy[radius<=2.],-np.inf)
        self._mark(0,xy[support],stamp)
        self._mark(2,xy[high],stamp)
        self._mark(3,xy[low],stamp)
        if self.negative_witness is not None and low.any():
            indices=np.flatnonzero(low)
            keys=np.floor(xy[indices]/self.cell).astype(int)
            unique,first=np.unique(keys,axis=0,return_index=True)
            for key,i in zip(unique,indices[first]):
                self.negative_witness[tuple(key)]=dict(
                    t=float(stamp), range_m=float(radius[i]), residual_m=float(residual[i]),
                    band_m=float(band[i]), within_fit_radius=bool(radius[i]<=2.),
                    slope_prediction_m=float(radius[i]*slope[bins[i]]) if math.isfinite(slope[bins[i]]) else None,
                    measured_height_m=float(height[i]), ring=int(rings[i]), beam=int(slots[i]))

        # A newly measured positive return occludes older evidence strictly behind it.
        # Carve no free space behind the endpoint. Fresh measurements from a later
        # viewpoint can establish visibility again. Keep this independent of drop vetoes.
        if high.any():
            sectors=slots[high]
            nearest=np.argsort(radius[high])
            _,first=np.unique(sectors[nearest],return_index=True)
            chosen=np.flatnonzero(high)[nearest[first]]
            rays=offsets[chosen]
            length=np.linalg.norm(rays,axis=1)
            keep=(length>.01)&(length<2.)
            if keep.any():
                length=length[keep]
                depth=np.arange(self.cell,2.,self.cell*.5)[None,:]
                i,j=np.nonzero(length[:,None]+depth<=2.)
                xy_shadow=origin+(rays[keep]/length[:,None])[i]*(length[i]+depth[0,j])[:,None]
                self._mark(4,xy_shadow,stamp)
        # Cache measured obstacle coordinates at 4 mm precision for collision geometry;
        # the 40 mm observation grid must not move a near post by half its cell.
        voxels = np.unique(np.floor(xy[high]/.004).astype(np.int32),axis=0)
        self.occupied_history.append((stamp,voxels))
        while self.occupied_history and self.occupied_history[0][0]<self.motion_history[0][0]:
            self.occupied_history.popleft()
        self.obstacle_cache = None
        # Interpolate only measured four-vertex patches below one tyre diameter.
        valid = support & (rings>=0) & (rings<32) & (slots>=0) & (slots<440)
        grid = np.full((32,440,2),np.nan)
        grid[rings[valid],slots[valid]] = xy[valid]
        a,b,c,d = grid[:-1,:-1],grid[:-1,1:],grid[1:,:-1],grid[1:,1:]
        connected = (np.linalg.norm(a-d,axis=2)<=2*WHEEL_RADIUS)&(np.linalg.norm(b-c,axis=2)<=2*WHEEL_RADIUS)
        if connected.any():
            a,b,c,d = (q[connected] for q in (a,b,c,d))
            # Two adjacent support rings can be up to three grid cells apart.
            for blend in (.25,.50,.75):
                left,right = a+(c-a)*blend,b+(d-b)*blend
                self._mark(0,np.concatenate((left,(left+right)*.5,right)),stamp)
        # Only a returned beam witnesses free space. Sample the ray section within
        # body collision heights (base z=.0685..1385), excluding the noisy endpoint.
        depth = -points[:,2]
        planar = np.linalg.norm(offsets,axis=1)
        valid = (depth>0)&(planar>.01)
        xy_ray, length = offsets[valid],planar[valid]
        if len(length):
            start = (.20-.1385)*length/depth[valid]
            end = np.minimum((.20-.0685)*length/depth[valid],length-NOISE_PAD)
            # Carve only measured emitted rays, including every vertical ring. Four
            # representative rays per azimuth can miss the sole publicly seen shell cell.
            passed=end>=start
            start,end,directions=start[passed],end[passed],xy_ray[passed]/length[passed,None]
            for off in range(0,len(start),256):
                begin,stop=start[off:off+256],end[off:off+256]
                span=stop-begin
                step=self.cell*.5
                n=np.ceil(span/step).astype(int)
                fraction=np.arange(n.max()+1)[None,:]/np.maximum(n[:,None],1)
                i,j=np.nonzero(fraction<=1.)
                distance=begin[i]+span[i]*fraction[i,j]
                self._mark(1,origin+directions[off+i]*distance[:,None],stamp)
        self.last,self.last_pose,self.cached = float(stamp),tuple(pose),None
        self.stats = {"stamp":float(stamp),"points":len(points),"support_hits":int(support.sum()),
                      "obstacle_hits":int(high.sum()),"below_surface_hits":int(low.sum()),
                      "support_quads":int(connected.sum()),"ground_anchored":bool(surface_ok),
                      "fit_axle_intercept_m":intercept,"imu_roll_pitch_rad":list(map(float,attitude))}
        return True

    def _cutoff(self, now, pose):
        if not self.motion_history:
            return now-self.lifetime
        advance=math.dist(pose[:2],self.last_pose[:2])
        turn=abs(math.remainder(pose[2]-self.last_pose[2],math.tau))
        dt=now-self.last
        if advance>.08+.35*max(dt,0.) or turn>.12+.35*max(dt,0.):
            return math.inf
        distance=self.travel+advance+BODY_CORNER_M*turn
        return next((stamp for stamp,traveled in self.motion_history
                     if now-stamp<=MEMORY_MAX_S and distance-traveled<=MEMORY_DISTANCE_M),math.inf)

    def _motion_at(self,pose):
        if self.last_pose is None:return self.travel
        return self.travel+math.dist(pose[:2],self.last_pose[:2])+BODY_CORNER_M*abs(math.remainder(pose[2]-self.last_pose[2],math.tau))

    def _samples(self, now, xy, cutoff=None, *, motion=None):
        ix = self._indices(xy)
        valid = ((ix>=0)&(ix<self.size)).all(axis=-1)
        safe = np.clip(ix,0,self.size-1)
        stamps = self.layers[:,safe[...,0],safe[...,1]]
        floor=now-self.lifetime if cutoff is None else cutoff
        known=(stamps[:4]>=floor)&(stamps[:4]<=now+1e-8)&valid
        if motion is not None and math.isfinite(floor):
            age=now-stamps[0]
            distance=motion-stamps[5]
            static=(age>=-1e-8)&(age<=STATIC_SUPPORT_MAX_S)&(distance>=-1e-8)&(distance<=STATIC_SUPPORT_DISTANCE_M)&valid
            known[0] |= static
            # A later drop remains a veto for the lifetime of the older static support,
            # even when the independent short-lived drop/obstacle cache has expired.
            known[3] |= static & np.isfinite(stamps[3]) & (stamps[3]>=stamps[0])
        # New negative or occupied returns cannot be undone by expiry of another layer.
        # Newer positive hits may re-establish support; recent hazards still veto independently.
        known[0] &= (stamps[0]>stamps[3])&(stamps[0]>stamps[2])
        known[:2] &= stamps[:2]>stamps[4]
        return known

    def distances(self, now, pose):
        key = (float(now),tuple(pose),self.last)
        if self.cached and self.cached[0]==key:return self.cached[1]
        self.obstacle_margin = math.inf
        margins = [0.]*8
        if self.origin is not None and 0<=now-self.last<=SCAN_MAX_AGE:
            a = np.arange(8)[:,None,None]*math.pi/4+np.array([-.32,0,.32])[None,:,None]*math.pi/4
            hull = np.minimum(.25/np.maximum(abs(np.cos(a)),1e-8),.20/np.maximum(abs(np.sin(a)),1e-8))
            radii = hull+self.cell*np.arange(1,int(2.6/self.cell)+1)[None,None,:]
            theta = a+pose[2]
            xy = np.stack((pose[0]+radii*np.cos(theta),pose[1]+radii*np.sin(theta)),axis=-1)
            cutoff=self._cutoff(now,pose)
            support,free,occupied,drop = self._samples(now,xy,cutoff,motion=self._motion_at(pose))
            first = np.cumprod(support & free & ~occupied & ~drop,axis=-1).sum(axis=-1)
            margins = np.maximum(0.,first.min(axis=1)*self.cell-math.sqrt(2)*self.cell).tolist()
            seen = np.argwhere(self.layers[2]>=cutoff)
            if len(seen):
                q = (seen+self.origin+.5)*self.cell-np.asarray(pose[:2])
                c,s = math.cos(pose[2]),math.sin(pose[2])
                q = np.abs(q@np.array(((c,-s),(s,c))))-BODY_HALF
                d = np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(0,np.max(q,axis=1))
                self.obstacle_margin = float(d.min()-self.cell/math.sqrt(2)-NOISE_PAD)
        self.cached = (key,margins)
        return margins

    def sweep(self, now, pose, pivot, angle_rad, *, dx=0., dy=0., uncertainty_m=NOISE_PAD, debug=False, witness_debug=False, min_obstacle_m=MIN_OBSTACLE_MARGIN, surveyed_entry=None):
        """Sweep chassis + four rolling patches; pivot is the H16 normalised axis code.

        dx/dy are in the current body axes, in addition to rotation about the
        pivot. Only growth beyond the starting footprint demands new evidence.
        Bounded pose sampling inflates the shape by the maximum intersample travel.
        """
        if (len(pose)!=3 or len(pivot)!=2 or any(v not in (-1,0,1) for v in pivot)
                or not np.isfinite((now,*pose,angle_rad,dx,dy,uncertainty_m)).all()
                or not math.isfinite(min_obstacle_m) or min_obstacle_m<0 or uncertainty_m<0 or math.hypot(dx,dy)>2.7 or abs(angle_rad)>math.pi):
            raise ValueError("invalid public sweep")
        if min_obstacle_m >= .05 and "imu_roll_pitch_rad" in self.stats:
            # The flat chassis rectangle shrinks the public forecast on slopes.
            # Enclose its actual tilted collision envelope using measured attitude.
            roll,pitch=self.stats["imu_roll_pitch_rad"]
            sr,cr,sp,cp=math.sin(roll),math.cos(roll),math.sin(pitch),math.cos(pitch)
            center_shift=.0425*math.hypot(sp*cr,sr)
            hx=abs(cp)*.25+abs(sp*sr)*.20+abs(sp*cr)*.096
            hy=abs(cr)*.20+abs(sr)*.096
            uncertainty_m+=center_shift+math.hypot(max(hx-.25,0.),max(hy-.20,0.))
        report = dict(authorized=False,observable=False,reason="stale_cloud",covered_fraction=0.,
                      support_known=0,support_required=0,hull_known=0,hull_required=0,
                      unknown_support=0,unknown_hull=0,obstacle_cells=0,drop_cells=0,
                      min_obstacle_m=None,margin_m=-1.,uncertainty_m=float(uncertainty_m),
                      cloud_age_s=float(now-self.last) if math.isfinite(self.last) else None)
        if abs(angle_rad)+abs(dx)+abs(dy)<1e-12:
            report.update(authorized=True,reason="hold_no_sweep",margin_m=0.)
            return report
        if self.origin is None or not 0<=now-self.last<=SCAN_MAX_AGE:
            return report
        p = np.asarray(pivot)*(.185,.130)
        # Farthest point on the vehicle bounds sweep speed about the selected pivot.
        travel = math.hypot(dx,dy)+abs(angle_rad)*math.hypot(.25+abs(p[0]),.20+abs(p[1]))
        count = max(1,math.ceil(travel/(self.cell*.5)))
        u = np.linspace(0.,1.,count+1)
        a = u*angle_rad
        c,s = np.cos(a),np.sin(a)
        cx = p[0]*(1-c)+p[1]*s+u*dx
        cy = p[1]*(1-c)-p[0]*s+u*dy
        c0,s0 = math.cos(pose[2]),math.sin(pose[2])
        world = np.column_stack((pose[0]+c0*cx-s0*cy,pose[1]+s0*cx+c0*cy))
        pad = uncertainty_m + self.cell/math.sqrt(2) + travel/(2*count)
        # Output margin is capped by the observed region queried around this sweep.
        extent = math.hypot(*BODY_HALF)+pad+.10
        lo = self._indices(world.min(axis=0)-extent)
        hi = self._indices(world.max(axis=0)+extent)
        gx,gy = np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing="ij")
        ix = np.column_stack((gx.ravel(),gy.ravel()))
        xy = (ix+self.origin+.5)*self.cell
        d = xy-np.asarray(pose[:2])
        bx,by = c0*d[:,0]+s0*d[:,1],-s0*d[:,0]+c0*d[:,1]
        qx = (bx[:,None]-cx)*c+(by[:,None]-cy)*s
        qy = -(bx[:,None]-cx)*s+(by[:,None]-cy)*c
        ex,ey = abs(qx)-BODY_HALF[0],abs(qy)-BODY_HALF[1]
        hull = np.hypot(np.maximum(0,ex),np.maximum(0,ey))+np.minimum(0,np.maximum(ex,ey))
        nearest = hull.min(axis=1)
        hull_cells = ((nearest <= pad+min_obstacle_m) &
                      (hull[:,0] >= -self.cell/math.sqrt(2)) & (nearest<hull[:,0]-1e-10))
        per_wheel = []
        support_cells = np.zeros(len(ix),dtype=bool)
        for wx,wy in WHEELS:
            wheel = (qx-wx)**2+(qy-wy)**2
            best = wheel.min(axis=1)
            required = ((best<=(PATCH_RADIUS+pad)**2) & (best<wheel[:,0]-1e-12)
                              & (wheel[:,0]>=max(0.,PATCH_RADIUS-self.cell/math.sqrt(2))**2))
            per_wheel.append(required)
            support_cells |= required
        cutoff=self._cutoff(now,pose)
        if not math.isfinite(cutoff):
            report["reason"]="unregistered_pose"
            return report
        support,free,obstacle,drop = self._samples(now,xy,cutoff,motion=self._motion_at(pose))
        prior_support = np.zeros(len(ix), dtype=bool)
        if surveyed_entry is not None:
            # The entry survey is fixed in route coordinates. Use only cells wholly
            # inside its swept footprint after accounting for cell size and pose error.
            # Do not inject prior evidence into a sensor layer or erase a newer hazard.
            nav_x, nav_y, nav_yaw, entry, marker = surveyed_entry
            vx, vy = marker[0]-entry[0], marker[1]-entry[1]
            length = math.hypot(vx, vy)
            ex, ey = vx/length, vy/length
            c, s = math.cos(nav_yaw), math.sin(nav_yaw)
            wx = nav_x-entry[0] + bx*c - by*s
            wy = nav_y-entry[1] + bx*s + by*c
            along, across = ex*wx + ey*wy, ex*wy - ey*wx
            inset = NOISE_PAD + self.cell/math.sqrt(2)
            from .motion_guard import ENTRY_END_MARGIN_M, ENTRY_HALF_WIDTH_M
            end_margin = ENTRY_END_MARGIN_M + BODY_HALF[0] + .050 - inset
            width = ENTRY_HALF_WIDTH_M + BODY_HALF[1] + .050 - inset
            prior_support = ((along >= -end_margin) & (along <= length+end_margin)
                             & (abs(across) <= width) & ~obstacle & ~drop)
            report["new_support_from_entry"] = int((support_cells & ~support & prior_support).sum())
            support = support | prior_support
        safe=np.clip(ix,0,self.size-1)
        in_map=((ix>=0)&(ix<self.size)).all(axis=1)
        stamps=self.layers[:,safe[:,0],safe[:,1]]
        shadow=stamps[4]
        occluded=in_map&(shadow>=cutoff)&((support_cells&(shadow>=stamps[0]))|(hull_cells&(shadow>=stamps[1])))
        # A measured obstacle in the growing sweep or intersecting the starting
        # hull remains a veto; unknown cells under the present hull confer no evidence.
        if self.obstacle_cache is None or self.obstacle_cache[0]!=cutoff:
            batches=[r for t,r in self.occupied_history if cutoff<=t<=now and len(r)]
            all_xy=(np.unique(np.concatenate(batches),axis=0)+.5)*.004 if batches else np.empty((0,2))
            self.obstacle_cache=(cutoff,all_xy)
        ox=self.obstacle_cache[1]
        extent = math.hypot(*BODY_HALF)+uncertainty_m+.15
        ox = ox[((ox>=world.min(axis=0)-extent)&(ox<=world.max(axis=0)+extent)).all(axis=1)]
        margin = None
        block_count = 0
        if len(ox):
            d = ox-np.asarray(pose[:2])
            hx,hy = c0*d[:,0]+s0*d[:,1],-s0*d[:,0]+c0*d[:,1]
            fine_count = max(1,math.ceil(travel/.005))
            v = np.linspace(0.,1.,fine_count+1)
            rc,rs = np.cos(v*angle_rad),np.sin(v*angle_rad)
            tx,ty = p[0]*(1-rc)+p[1]*rs+v*dx,p[1]*(1-rc)-p[0]*rs+v*dy
            ax = abs((hx[:,None]-tx)*rc+(hy[:,None]-ty)*rs)-BODY_HALF[0]
            ay = abs(-(hx[:,None]-tx)*rs+(hy[:,None]-ty)*rc)-BODY_HALF[1]
            dist = np.hypot(np.maximum(0,ax),np.maximum(0,ay))+np.minimum(0,np.maximum(ax,ay))
            conservative = dist.min(axis=1)-uncertainty_m-.004/math.sqrt(2)-travel/(2*fine_count)
            margin = float(conservative.min())
            block_count = int((conservative<=min_obstacle_m).sum())
        if min_obstacle_m >= .05:
            approaching = drop & (nearest<hull[:,0]-1e-10)
            report["min_drop_m"] = float(nearest[approaching].min()-pad) if approaching.any() else None
        hole = drop & (support_cells | hull_cells) if min_obstacle_m >= .05 else drop & support_cells
        if min_obstacle_m >= .05 and hole.any():
            report["drop_witnesses"] = [
                {"body_xy": [float(bx[i]), float(by[i])], "drop_s": float(stamps[3, i]),
                 "last_support_s": float(stamps[0, i]) if np.isfinite(stamps[0, i]) else None,
                 "raw_negative_witness": (self.negative_witness or {}).get(tuple(ix[i]+self.origin))}
                for i in np.flatnonzero(hole)]
        ns,nh = int(support_cells.sum()),int(hull_cells.sum())
        missing_s = int((support_cells&~support&~drop).sum())
        missing_h = int((hull_cells&~free).sum())
        observed = ns+nh-missing_s-missing_h
        known = (missing_s==0 and missing_h==0 and ns+nh>0)
        why = ("obstacle" if block_count else "below_surface" if hole.any() else "occluded_sweep" if occluded.any() else
               "unknown_support" if missing_s else "unknown_hull" if missing_h else
               "unresolved_sweep" if not known else "observed_sweep")
        authorized = known and not block_count and not hole.any() and not occluded.any()
        report.update(authorized=bool(authorized),observable=bool(known),reason=why,
                      covered_fraction=observed/(ns+nh) if ns+nh else 0.,
                      support_known=ns-missing_s,support_required=ns,hull_known=nh-missing_h,hull_required=nh,
                      unknown_support=missing_s,unknown_hull=missing_h,obstacle_cells=block_count,
                      drop_cells=int(hole.sum()),occluded_cells=int(occluded.sum()),evidence_floor_s=float(cutoff),min_obstacle_m=margin,
                      margin_m=min(.10,margin if margin is not None else .10) if authorized else -1.,
                      sampling_inflation_m=float(travel/(2*count)),sample_poses=count+1)
        report["wheel_support"] = {name:dict(required=int(cells.sum()),known=int((cells&support).sum()),
                                             below=int((cells&drop).sum()))
                                   for name,cells in zip(("FL","FR","RL","RR"),per_wheel)}
        if witness_debug and self.witness_trace is None:
            raise ValueError("per-cell witness diagnostics require collection from reset")
        if debug or witness_debug:
            report["blocked_4mm_xy"]=ox[conservative<=min_obstacle_m].tolist() if len(ox) else []
            for name,missing,layer in (("support",support_cells&~support,0),("hull",hull_cells&~free,1)):
                unknown = []
                for k in np.flatnonzero(missing):
                    cell = ix[k]
                    stamp = self.layers[layer,cell[0],cell[1]] if ((cell>=0)&(cell<self.size)).all() else -np.inf
                    unknown.append(dict(odom_xy=xy[k].tolist(),body_xy=[float(bx[k]),float(by[k])],
                                        age_s=float(now-stamp) if np.isfinite(stamp) else None))
                    if witness_debug:
                        at=unknown[-1]
                        loc=(int(safe[k,0]),int(safe[k,1]))
                        witness=float(self.witness_trace[layer,loc[0],loc[1]]) if in_map[k] else -math.inf
                        travel=float(self.witness_trace[layer+2,loc[0],loc[1]]) if in_map[k] else -math.inf
                        current_travel=self._motion_at(pose)
                        age_limit=STATIC_SUPPORT_MAX_S if layer==0 else MEMORY_MAX_S
                        travel_limit=STATIC_SUPPORT_DISTANCE_M if layer==0 else MEMORY_DISTANCE_M
                        elapsed=now-witness if math.isfinite(witness) else None
                        distance=current_travel-travel if math.isfinite(travel) else None
                        at.update(odom_cell=(ix[k]+self.origin).tolist(),last_positive_age_s=elapsed,
                            since_positive_motion_m=distance,last_shadow_age_s=float(now-shadow[k]) if math.isfinite(shadow[k]) else None,
                            shadow_blocks=bool(in_map[k] and math.isfinite(shadow[k]) and shadow[k]>=stamp),
                            floor_excludes_positive=bool(math.isfinite(witness) and (elapsed>age_limit or distance>travel_limit)) if layer==0
                                else bool(math.isfinite(witness) and witness<cutoff),
                            max_age_s=age_limit,max_motion_m=travel_limit,
                            beyond_time_limit=elapsed is not None and elapsed>age_limit,
                            beyond_motion_limit=distance is not None and distance>travel_limit,
                            positive_revoked=bool(math.isfinite(witness) and not math.isfinite(stamp)),
                            wheels=[w for w,mask in zip(("FL","FR","RL","RR"),per_wheel) if layer==0 and mask[k]])
                report["missing_"+name]=unknown
        return report
