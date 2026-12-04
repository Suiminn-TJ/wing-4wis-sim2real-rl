"""Batched 20 ms planar training surrogate. Native engines remain the acceptance scorers."""
import ctypes
import hashlib
from functools import lru_cache
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from gate_b.observations import ANGLE_LIMIT, HISTORY_N, RPM_LIMIT
from gate_scene.geometry import GRID, ROI, TAG_YAW, WingSurface, entry, obstacle, route

SOURCE = Path(__file__).with_name("vector_4wis.cc")
STATE, RESULT = 112, 6


@lru_cache(maxsize=2)
def geometry(angle):
    from scipy.ndimage import distance_transform_edt, label

    goals = np.asarray(route(angle))
    anchor = goals[0]
    x0, x1, y0, y1 = ROI
    width, height = round((x1-x0)/GRID)+3, round((y1-y0)/GRID)+3
    origin = np.array([x0-GRID,y0-GRID])
    walls = np.zeros((height,width), dtype=bool)
    cells = np.rint((np.asarray(WingSurface().boundary).T-origin)/GRID).astype(int)
    valid = (cells[:,0]>=0)&(cells[:,0]<width)&(cells[:,1]>=0)&(cells[:,1]<height)
    walls[cells[valid,1],cells[valid,0]] = True
    ids, _ = label(~walls)
    cell = np.rint((anchor-origin)/GRID).astype(int)
    inside = ids == ids[cell[1],cell[0]]
    if inside[0,0] or not inside[cell[1],cell[0]]:
        raise ValueError("native wing boundary does not enclose the training route")
    signed = (distance_transform_edt(walls == 0)*np.where(inside,1,-1)-.71)*GRID
    post = np.asarray(obstacle(angle)[:2])-anchor
    scene = np.r_[(goals-anchor).flatten(),np.asarray(entry(angle))-anchor,post,math.radians(angle),
                  origin-anchor,width,height].astype("f")
    return scene, signed.astype("f")


def library():
    cxx = os.environ.get("CXX") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("a C++ compiler with OpenMP is required for the CPU fallback")
    cache = Path.home()/".cache/wing-vector"
    cache.mkdir(parents=True,exist_ok=True)
    version = subprocess.check_output([cxx,"--version"])
    name = cache/(hashlib.sha256(SOURCE.read_bytes()+version).hexdigest()[:20]+".so")
    if not name.exists():
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            output = Path(stage)/"vector.so"
            subprocess.run([cxx,"-O3","-march=native","-fopenmp","-shared","-fPIC",str(SOURCE),"-o",str(output)],check=True)
            os.replace(output,name)
    dll = ctypes.CDLL(str(name))
    fn = dll.batch_step
    fn.argtypes = [ctypes.c_void_p]*5+[ctypes.c_int]*2
    fn.restype = None
    return fn


def choose_device(requested):
    if requested=="cpu":
        return "cpu"
    if torch.cuda.is_available():
        try:
            import cupy
            with cupy.cuda.Device(0):
                cupy.RawKernel('extern "C" __global__ void check() {}',"check")((1,),(1,),())
            return "cuda"
        except (ImportError, RuntimeError, OSError):
            if requested=="cuda":
                raise
    if requested=="cuda":
        raise RuntimeError("CUDA was required but is unavailable")
    return "cpu"


class VectorEnv:
    def __init__(self, batch=2048, seed=386761, device="auto", threads=10, angle=-30, gain=1., history_length=HISTORY_N):
        self.device = choose_device(device)
        self.batch, self.threads, self.angle, self.gain = batch, threads, angle, gain
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.state = torch.zeros((batch,STATE),device=self.device)
        self.output = torch.zeros((batch,RESULT),device=self.device)
        self.history = torch.zeros((batch,16*history_length),device=self.device)
        self.idx = torch.arange(batch,device=self.device)
        self.scene,self.map = (torch.as_tensor(a,device=self.device) for a in geometry(angle))
        self.directions = torch.arange(8,device=self.device)*math.pi/4
        self.distances = torch.arange(.25,5.25,.25,device=self.device)
        if self.device=="cuda":
            import cupy
            self.cupy = cupy
            self.native = cupy.RawKernel(SOURCE.read_text(),"batch_step",options=("--std=c++11",))
        else:
            self.native = library()
        self.reset(torch.ones(batch,dtype=torch.bool,device=self.device))

    def reset(self, rows):
        q = self.state
        draw = torch.rand((self.batch,10),generator=self.generator,device=self.device)
        fresh = torch.zeros_like(q)
        fresh[:,0:2] = self.scene[10:12]
        fresh[:,2] = TAG_YAW
        fresh[:,3:5] = fresh[:,:2] + .024*(draw[:,:2]-.5)
        fresh[:,5] = TAG_YAW + math.radians(2)*(draw[:,2]-.5)
        fresh[:,8] = 5
        fresh[:,16] = 10
        fresh[:,18] = .30+.70*draw[:,3]
        fresh[:,19] = (25.+25.*draw[:,4])*math.tau/60*.02
        fresh[:,20] = (draw[:,5]*5).long()
        fresh[:,21] = self.gain + .05*(draw[:,6]-.5)
        pattern = torch.where((draw[:,7]<.5)[:,None],1.,torch.tensor([1.,-1.,-1.,1.],device=self.device))
        fresh[:,22:26] = pattern*(math.pi/2)
        rings = fresh[:,33:88].view(self.batch,5,11)
        rings[:,:,:3] = fresh[:,None,3:6]
        rings[:,:,3:7] = fresh[:,None,22:26]
        self.state = torch.where(rows[:,None],fresh,q)
        self.history = torch.where(rows[:,None],0.,self.history)

    def measurements(self):
        head = (self.state[:,17].long()-self.state[:,20].long())%5
        return self.state[:,33:88].view(self.batch,5,11)[self.idx,head]

    def ranges(self, pose):
        yaw = pose[:,2,None]+self.directions
        rays = torch.stack((torch.cos(yaw),torch.sin(yaw)),dim=-1)
        points = pose[:,None,None,:2]+rays[:,:,None,:]*self.distances[None,None,:,None]
        cells = ((points-self.scene[15:17])/GRID).round().long()
        width,height = self.map.shape[1],self.map.shape[0]
        valid = (cells[...,0]>=0)&(cells[...,0]<width)&(cells[...,1]>=0)&(cells[...,1]<height)
        supported = self.map[cells[...,1].clamp(0,height-1),cells[...,0].clamp(0,width-1)] > 0
        hits = ~(valid&supported) | ((points-self.scene[12:14]).square().sum(-1)<.13**2)
        distance = torch.where(hits,self.distances,5.).amin(-1)
        return (distance-(torch.abs(torch.cos(self.directions))*.25+torch.abs(torch.sin(self.directions))*.20)).clamp(0.,5.)

    def observation(self):
        q,p=self.state,self.measurements()
        leg=q[:,6].long()
        patrol=leg>0
        points=self.scene[:10].view(5,2)
        same=(leg+1).clamp(max=4)
        c,s=p[:,2].cos(),p[:,2].sin()

        def relative(goal):
            x,y=(goal-p[:,:2]).unbind(-1)
            return torch.stack((c*x+s*y,c*y-s*x),dim=-1)

        f,l=relative(points[leg]).unbind(-1)
        dist=torch.sqrt(f*f+l*l)
        err=torch.where(patrol,self.scene[14],TAG_YAW)-p[:,2]
        x=torch.zeros((self.batch,52),device=self.device)
        x[:,:4]=p[:,3:7]/ANGLE_LIMIT
        x[:,4:8]=1.-x[:,:4].abs()
        x[:,8:12]=p[:,7:11]/RPM_LIMIT
        x[self.idx,11+q[:,8].long()]=1.
        x[:,17:19]=q[:,9:11]
        settled=p[:,7:11].abs().amax(1)<=.5
        x[:,19]=settled
        x[:,20]=~settled
        x[:,21]=1.
        x[:,22:25]=q[:,30:33]/torch.tensor([2.52,2.52,.30],device=self.device)
        x[:,27]=patrol
        x[:,28:34]=(torch.stack((f/6,l/6,err.sin(),err.cos(),(dist<1.6).float(),torch.zeros_like(err)),1)
                    *(~patrol[:,None]))
        turn=torch.zeros(5,device=self.device)
        segments=torch.diff(points,dim=0)
        directions=torch.atan2(segments[:,1],segments[:,0])
        turn[1:4]=torch.diff(directions)
        x[:,34:43]=(torch.column_stack((f/8,l/8,relative(points[same])/8,err.sin(),err.cos(),dist/8,
                                       turn[leg].sin(),turn[leg].cos()))*patrol[:,None])
        ranges=self.ranges(p)
        x[:,43:51]=ranges/5
        x[:,51]=1.-q[:,7]/6750
        clear=ranges.amin(1)
        mask=torch.ones((self.batch,7),dtype=torch.bool,device=self.device)
        err=torch.atan2(err.sin(),err.cos()).abs()
        mask[:,2:5]=(err>=math.radians(3))[:,None]
        mask[:,3:5]&=(clear>=.18)[:,None]
        mask[:,0]&=(leg!=4)|(dist>=.023)
        mask[:,1]&=(leg!=4)|(dist>.064)|(err<=math.radians(1))
        mask[:,6]=~settled|~mask[:,:6].any(1)
        critic=torch.column_stack((q[:,18]/2,q[:,19]/(.02*math.tau/60*50*1.5),q[:,20]*.04,clear/5))
        return torch.cat((x,self.history),dim=1).clamp(-1.,1.),mask,critic

    def step(self, action):
        previous=self.measurements()[:,3:].clone()
        args=(self.state,self.scene,self.map,action.contiguous(),self.output)
        if self.device=="cuda":
            cp=self.cupy
            with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                self.native(((self.batch+127)//128,),(128,),
                            (*map(cp.from_dlpack,args),np.int32(self.batch),np.int32(self.threads)))
        else:
            self.native(*(a.data_ptr() for a in args),self.batch,self.threads)
        now=self.measurements()[:,3:]
        row=torch.zeros((self.batch,16),device=self.device)
        row[:,:4]=(now[:,:4]-previous[:,:4])/(2*ANGLE_LIMIT)
        row[:,4:8]=(now[:,4:]-previous[:,4:])/(2*RPM_LIMIT)
        row[self.idx,8+action.clamp_min(0)]=(action>=0).float()
        row[:,15]=self.output[:,1]/135
        self.history=torch.cat((self.history[:,16:],row),dim=1)
        self.reset(self.output[:,2]>0)
        return self.output.clone()
