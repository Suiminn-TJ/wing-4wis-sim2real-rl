"""Short-lived local occupancy from measured lidar points and public (x,y,yaw) odometry."""
import math
import numpy as np


class SectorMap:
    # Store occupied cells and observed support separately; no CAD, truth or empty-ray freespace.
    def __init__(self, cell=.10, lifetime=3.):
        self.cell=cell
        self.lifetime=lifetime
        self.cells={}
        self.last=-math.inf
        self.cached=None
        self.obstacle_margin=math.inf

    def observe(self, stamp, xyz, pose):
        if stamp is None or stamp<=self.last or xyz is None:
            return
        self.last=stamp
        self.cached=None
        stale=[k for k,(t,_) in self.cells.items() if stamp-t>self.lifetime]
        for k in stale:del self.cells[k]
        if len(xyz)==0:return
        x,y,yaw=pose
        c,s=math.cos(yaw),math.sin(yaw)
        # Lidar origin is +0.20 m above the chassis frame. Local z is body-normal.
        z=xyz[:,2]+.20
        floor=(z>=-.098)&(z<=-.018)
        obstacle=(z>=.015)&(z<=.41)
        for active,occupied in ((floor,False),(obstacle,True)):
            lx,ly=xyz[active,:2].T
            gx=np.floor((x+c*lx-s*ly)/self.cell).astype(int)
            gy=np.floor((y+s*lx+c*ly)/self.cell).astype(int)
            for a,b in np.unique(np.column_stack((gx,gy)),axis=0):
                key=(int(a),int(b))
                if not occupied and self.cells.get(key,(0,False))[1]:
                    continue
                self.cells[key]=(stamp,occupied)

    def distances(self, now, pose):
        # At most one occupancy ray query per control tick. Ages remain in simulation time.
        key=(now,tuple(pose),self.last)
        if self.cached and self.cached[0]==key:return self.cached[1]
        x,y,yaw=pose
        c,s=math.cos(yaw),math.sin(yaw)
        nearest=math.inf
        for (gx,gy),(when,occupied) in self.cells.items():
            if not occupied or now-when>self.lifetime:continue
            dx,dy=(gx+.5)*self.cell-x,(gy+.5)*self.cell-y
            sx,sy=abs(dx*c+dy*s)-.25,abs(-dx*s+dy*c)-.20
            nearest=min(nearest,math.hypot(max(0.,sx),max(0.,sy))+min(0.,max(sx,sy))-.71*self.cell)
        self.obstacle_margin=nearest
        margins=[]
        for sector in range(8):
            values=[]
            for side in (-1,0,1):
                a=(sector+side*.32)*math.pi/4
                hull=min(.25/max(abs(math.cos(a)),1e-9),.20/max(abs(math.sin(a)),1e-9))
                dx,dy=math.cos(a+yaw),math.sin(a+yaw)
                clearance=0.
                for j in range(1,27):
                    d=hull+j*self.cell
                    k=(math.floor((x+d*dx)/self.cell),math.floor((y+d*dy)/self.cell))
                    item=self.cells.get(k)
                    if item is None or item[1] or now-item[0]>self.lifetime:break
                    clearance=max(0.,j*self.cell-self.cell*math.sqrt(2.))
                values.append(clearance)
            margins.append(min(values))
        self.cached=(key,margins)
        return margins
