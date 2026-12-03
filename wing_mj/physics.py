"""MuJoCo wheel-driven chassis. Only sensor/score adapters consume private poses."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes
import fcntl
import hashlib
import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from gate_scene.geometry import WHEELS, obstacle,entry
from .terrain import add_skin, source_surface

RPM = 2*math.pi/60
RADIUS = .0535
STEP = .001
NAMES = ('fl','fr','rl','rr')
DEFAULT_REF = .072
IMPEDANCE = .50
TREAD_HALF_FLAT = .005

@dataclass(frozen=True)
class PhysicsFrame:
    t: float
    pose: tuple
    angles: tuple
    steer_rates: tuple
    rpm: tuple
    gyro: tuple
    contact_masks: tuple
    post_contact: bool
    body_contact: bool
    poses: np.ndarray
    sensors: np.ndarray


def model_xml(angle, flat, tc, imp,tile=None):
    root=ET.Element('mujoco', model='wing_mujoco')
    ET.SubElement(root,'compiler',angle='radian',autolimits='true')
    ET.SubElement(root,'option',timestep=str(STEP),gravity='0 0 -9.8',
                  integrator='implicitfast',cone='elliptic',jacobian='dense',solver='Newton',impratio='100',iterations='40',tolerance='1e-9')
    # Closed, convex tread crown. Calibration retains 41 mm sidewall width and
    # 53.5 mm radial envelope. The small flat load strip reproduces partial
    # lateral scrubbing during the independent 90-degree steering sweep.
    shoulder=np.linspace(0.,math.pi/2,5)
    half_flat=TREAD_HALF_FLAT
    lateral=half_flat+(.0205-half_flat)*np.sin(shoulder)
    lateral=np.r_[lateral,-lateral]
    radial=np.tile(RADIUS*np.cos(shoulder),2)
    theta=np.arange(96)*math.tau/96
    points=np.stack((radial[:,None]*np.cos(theta),radial[:,None]*np.sin(theta),
                     lateral[:,None]*np.ones_like(theta)),axis=-1).reshape(-1,3)
    points=np.unique(np.round(points,12),axis=0)
    asset=ET.SubElement(root,'asset')
    ET.SubElement(asset,'mesh',name='tread',vertex=' '.join(map(str,points.flat)))
    world=ET.SubElement(root,'worldbody')
    contact=dict(condim='3',friction='1 0 0',solimp=f'{imp} {imp} 0.01 0.5 2',
                 solref=f'{tc} 1')
    geom=lambda body,**kwargs: ET.SubElement(body,'geom',**kwargs)
    if flat:
        geom(world,name='floor',type='plane',size='0 0 .1',contype='1',conaffinity='2',**contact)
    else:
        add_skin(world,angle,contact,tile)
        x,y,r,h=obstacle(angle)
        z=source_surface().height(x,y)
        geom(world,name='post',type='cylinder',size=f'{r} {h/2}',pos=f'{x} {y} {z+h/2}',
             contype='1',conaffinity='2',**contact)
    base=ET.SubElement(world,'body',name='chassis')
    ET.SubElement(base,'freejoint',name='root')
    geom(base,name='hull',type='box',size='.25 .20 .035',pos='0 0 .1035',
         mass='10',contype='2',conaffinity='1',**contact)
    for name,mass,z,diag in [('imu','.01','.10','.000001 .000001 .000001'),
                             ('lidar','.1','.20','.00006 .00006 .00008')]:
        sensor=ET.SubElement(base,'body',name=name,pos='0 0 '+z)
        ET.SubElement(sensor,'inertial',pos='0 0 0',mass=mass,diaginertia=diag)
    motor=dict(solimpfriction='.9999 .9999 .001 .5 2',solreffriction='.002 1')
    for name,(x,y) in zip(NAMES,WHEELS):
        pod=ET.SubElement(base,'body',name=name+'_pod',pos=f'{x} {y} 0')
        ET.SubElement(pod,'joint',name=name+'_steer',type='hinge',axis='0 0 1',
                      range=f'{-math.radians(100)} {math.radians(100)}',damping='.1',frictionloss='5',**motor)
        geom(pod,type='cylinder',size='.02 .03425',pos='0 0 .03425',mass='1',
             contype='0',conaffinity='0')
        wheel=ET.SubElement(pod,'body',name=name+'_wheel')
        ET.SubElement(wheel,'joint',name=name+'_spin',type='hinge',axis='0 1 0',damping='.01',frictionloss='2',**motor)
        # Effective rounded tread retains the URDF cylinder's envelope, axial
        # inertia and mass without a flat rim edge sticking on a single CAD facet.
        r,l=RADIUS,.041
        lateral=.5*(3*r*r+l*l)/12
        ET.SubElement(wheel,'inertial',pos='0 0 0',mass='.5',
                      diaginertia=f'{lateral} {.5*r*r/2} {lateral}')
        geom(wheel,name=name+'_tire',type='mesh',mesh='tread',
             euler=f'{math.pi/2} 0 0',mass='.5',priority='1',contype='2',conaffinity='1',**contact)
    return ET.tostring(root,encoding='unicode')


@lru_cache(maxsize=1)
def native():
    src=Path(__file__).with_name('physics_step.c')
    pkg=Path(mujoco.__file__).parent
    lib=next(pkg.glob('libmujoco.so.*'))
    header=src.parents[1]/"gate_b/exam_geometry.h"
    tag=hashlib.sha256(src.read_bytes()+header.read_bytes()+lib.name.encode()).hexdigest()[:16]
    build=src.parents[1]/'build'/'wing_mj'
    build.mkdir(parents=True,exist_ok=True)
    so=build/f'physics-{tag}.so'
    with (build/'compile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not so.exists():
            tmp=so.with_suffix('.tmp')
            compiler=shutil.which('cc') or str(Path.home()/'.local/wing-sim/bin/cc')
            subprocess.run([compiler,'-O3','-std=c11','-shared','-fPIC','-I'+str(pkg/'include'),
                            str(src),str(lib),'-Wl,-rpath,'+str(pkg),'-lm','-o',str(tmp)],check=True)
            os.replace(tmp,so)
    lib=ctypes.CDLL(str(so))
    fn=lib.advance
    fn.argtypes=[ctypes.c_void_p]*5+[ctypes.c_double]+[ctypes.c_void_p]*4+[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
    fn.restype=ctypes.c_int
    arm=lib.wing_mj_exam_arm
    arm.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
    arm.restype=None
    return fn,arm


@lru_cache(maxsize=40)
def _compiled(angle,flat,tc,imp,tile):
    # Serialize once, so each instance has independently writable domain parameters.
    model=mujoco.MjModel.from_xml_string(model_xml(angle,flat,tc,imp,tile))
    if (mujoco.mj_isSparse(model) or model.opt.solver!=mujoco.mjtSolver.mjSOL_NEWTON
            or model.opt.enableflags & mujoco.mjtEnableBit.mjENBL_DIAGEXACT):
        raise ValueError('Tire contact requires a dense primal Newton solve with default diagonal')
    return model


class ChassisPhysics:
    def __init__(self,angle=-30,flat=False,mu=1.,steer_rpm=50.,tc=DEFAULT_REF,imp=IMPEDANCE,tiled=True):
        import copy
        self.angle,self.flat=angle,flat
        self.tiled=tiled and not flat
        self.tc,self.imp=tc,imp
        self.tile=tuple(map(math.floor,entry(angle))) if self.tiled else None
        self.model=copy.copy(_compiled(angle,flat,tc,imp,self.tile))
        self.data=mujoco.MjData(self.model)
        self._advance,self._arm_exam=native()
        self.exam=None
        m=self.model
        addr=lambda names,kind: [getattr(m,kind)[m.joint(name).id] for name in names]
        steer=[p+'_steer' for p in NAMES]
        self.sa=np.array(addr(steer,'jnt_qposadr'))
        self.sv=np.array(addr(steer,'jnt_dofadr'))
        self.dv=np.array(addr([p+'_spin' for p in NAMES],'jnt_dofadr'))
        geoms=[m.geom(p+'_tire').id for p in NAMES]
        self.ids=np.array([*self.sa,*self.sv,*geoms,m.geom('floor').id if flat else -1,
                           -1 if flat else mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_FLEX,'skin'),-1 if flat else m.geom('post').id,
                           m.geom('hull').id],dtype=np.int32)
        self.tire=np.zeros(8+20*8)
        self.tire_trace=self.tire[8:].reshape(20,8)
        self.tow_probe=False
        self.samples=np.zeros((20,12))
        self.poses=np.zeros((20,6))
        self.masks=np.zeros(20,dtype='uint8')
        self.hits=np.zeros(2,dtype='uint8')
        self.set_domain(mu,steer_rpm)

    def set_domain(self,mu,steer_rpm):
        if not .30-1e-12 <= mu <= 1.00+1e-12 or not 25 <= steer_rpm <= 50:
            raise ValueError('Outside calibrated physical domain')
        self.mu,self.steer_rpm=float(mu),float(steer_rpm)
        self.model.geom_friction[:,0]=mu
        self.model.flex_friction[:,0]=mu

    def _select_tile(self,x,y):
        if not self.tiled:
            return
        key=(math.floor(x),math.floor(y))
        if key==self.tile:
            return
        import copy
        spec=mujoco.mjtState.mjSTATE_INTEGRATION
        state=np.empty(mujoco.mj_stateSize(self.model,spec))
        mujoco.mj_getState(self.model,self.data,state,spec)
        self.model=copy.copy(_compiled(self.angle,self.flat,self.tc,self.imp,key))
        self.data=mujoco.MjData(self.model)
        mujoco.mj_setState(self.model,self.data,state,spec)
        self.tile=key
        self.set_domain(self.mu,self.steer_rpm)
        self.model.geom_condim[self.ids[8:12]]=np.where(self.tire[4:8],1,3)
        mujoco.mj_forward(self.model,self.data)

    def reset(self,x,y,yaw,angles=(0.,0.,0.,0.),seat_above_skin_m=.052):
        self._select_tile(x,y)
        self.tire.fill(0.)
        self.model.geom_condim[self.ids[8:12]]=3
        mujoco.mj_resetData(self.model,self.data)
        z=0 if self.flat else source_surface().height(x,y)
        d=self.data
        d.qpos[:3]=(x,y,z+seat_above_skin_m)
        d.qpos[3:7]=(math.cos(yaw/2),0,0,math.sin(yaw/2))
        d.qpos[self.sa]=angles
        mujoco.mj_forward(self.model,d)
        # Same pre-takeover settling/recentring as Gazebo. Pose corrections stop
        # before this episode's clock and sensor generation start.
        for attempt in range(4):
            for _ in range(40):
                self.step(angles,(0,)*4)
            px,py,_,_,_,psi=self.poses[-1]
            dyaw=math.remainder(yaw-psi,2*math.pi)
            if math.hypot(x-px,y-py)<.0005 and abs(dyaw)<math.radians(.05):
                break
            if attempt<3:
                d.qpos[0]+=x-px
                d.qpos[1]+=y-py
                half=dyaw/2
                q=d.qpos[3:7].copy()
                mujoco.mju_mulQuat(d.qpos[3:7],np.array([math.cos(half),0,0,math.sin(half)]),q)
                mujoco.mj_forward(self.model,d)
        d.time=0.
        return self.frame()

    def step(self,target_angles,drive_rpm,centering=False,*,faulted=False):
        self._select_tile(*self.data.qpos[:2])
        target=np.ascontiguousarray(target_angles,dtype=np.float64)
        wheel=np.ascontiguousarray(drive_rpm,dtype=np.float64)*RPM
        if target.shape!=(4,) or wheel.shape!=(4,):
            raise ValueError('Expected four wheel commands in FL FR RL RR order')
        rate=.5 if centering else self.steer_rpm*RPM
        if faulted:
            # Match the physical stop: all eight velocity motors brake at zero.
            # Holding a sampled steering angle would drive it back after inertia moves it.
            rate=0.
            wheel.fill(0.)
        if self.exam and self.exam.native.stop:
            raise RuntimeError("exam-interrupted world cannot advance")
        count=self._advance(self.model._address,self.data._address,self.ids.ctypes.data,
                      target.ctypes.data,wheel.ctypes.data,rate,self.masks.ctypes.data,
                      self.poses.ctypes.data,self.hits.ctypes.data,self.samples.ctypes.data,
                      int(self.tow_probe and self.flat),self.tire.ctypes.data,
                      ctypes.byref(self.exam.native) if self.exam else None)
        if self.exam:
            self.exam.record(count, self.poses, self.masks, self.hits,self.data.time)
        return self.frame()

    def frame(self):
        d=self.data
        return PhysicsFrame(float(d.time),tuple(self.poses[-1]),tuple(d.qpos[self.sa]),
                            tuple(d.qvel[self.sv]),tuple(d.qvel[self.dv]/RPM),tuple(d.qvel[3:6]),
                            tuple(self.masks),bool(self.hits[0]),bool(self.hits[1]),self.poses.copy(),
                            self.samples.copy())
