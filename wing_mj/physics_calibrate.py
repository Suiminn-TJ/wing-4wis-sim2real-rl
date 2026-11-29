"""Independent physical calibration. Writes native flat-pad evidence and a wheel model lock."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

from gate_scene.geometry import WHEELS, entry
from bench.scene.prepare import WING
from .physics import ChassisPhysics, RADIUS, RPM, STEP, DEFAULT_REF, IMPEDANCE, TREAD_HALF_FLAT
from .terrain import crop


def pad(out):
    c=ChassisPhysics(flat=True)
    c.reset(0,0,0)
    poses=[]; masks=[]
    for _ in range(110):
        f=c.step((0,)*4,(0,)*4)
        poses.extend(f.poses)
        masks.extend(f.contact_masks)
    poses=np.asarray(poses)[-2000:]
    axle_z=np.stack([poses[:,2]-np.sin(poses[:,4])*x+
                     np.cos(poses[:,4])*np.sin(poses[:,3])*y for x,y in WHEELS],axis=1)
    sag=(RADIUS-axle_z)*1000
    p99_p1=float(np.diff(np.quantile(1000*poses[:,2],[.01,.99]))[0])
    np.savez_compressed(out/'mujoco-static-native.npz',sag_mm=sag,poses_m_rad=poses,
                        positive_contact_mask=np.asarray(masks[-2000:],dtype='uint8'))
    mean=sag.mean(0)
    return dict(samples=len(poses),sag_mm=mean.tolist(),p99_p1_mm=p99_p1,
                four_contact_fraction=masks[-2000:].count(15)/2000,
                pass_gate=bool(np.all((mean>=3)&(mean<=6)) and p99_p1<=1))


def domain(out,mu,steer_rpm):
    c=ChassisPhysics(flat=True,mu=mu,steer_rpm=steer_rpm)
    c.reset(0,0,0)
    c.tow_probe=True
    data=[];masks=[]; poses=[]
    for tick in range(225):
        steer=(math.pi/2,)*4 if tick>=165 else (0,)*4
        f=c.step(steer,(0,)*4)
        data.extend(f.sensors);masks.extend(f.contact_masks);poses.extend(f.poses)
    data=np.asarray(data); poses=np.asarray(poses); masks=np.array(masks,dtype='uint8')
    t=(np.arange(len(data))+1)*STEP
    # Probe COM momentum is sampled pre-integration at (t - STEP).
    pre=t-STEP
    pulse=(pre>=2.055-1e-9)&(pre<=2.175+1e-9)
    accel=np.polyfit(pre[pulse], data[pulse,11],1)[0]
    measured=(13.5-accel)/9.8
    peak=[]
    for i in range(4):
        angle=np.abs(data[:,3+i])
        ramp=(t>=3.25)&(angle>math.radians(5))&(angle<math.radians(70))
        peak.append(float(np.quantile(np.abs(data[ramp,7+i]),.95)/RPM))
    contact=float(np.mean(masks[pulse]==15))
    np.savez_compressed(out/f'mujoco-pad-mu{mu:.2f}-rpm{steer_rpm}.npz',t_s=t,
                        measured= data,poses_m_rad=poses,positive_contact_mask=masks)
    return dict(mu=mu,steer_rpm=steer_rpm,measured_traction_mu=float(measured),
                measured_steer_rpm=peak,applied_lateral_N=13.5*sum(c.model.body_mass),
                pulse_s=[2.,2.25],regression_window_s=[2.055,2.175],samples=int(pulse.sum()),
                com_accel_y_mps2=float(accel),four_tire_ground_fraction=contact,
                pass_gate=bool(abs(measured-mu)<=.09 and contact>=.95 and
                               all(abs(value-steer_rpm)<=2 for value in peak)))


def rolling(flat):
    c=ChassisPhysics(flat=flat)
    c.reset(*((0.,0.) if flat else entry()),0.)
    for _ in range(50):
        f=c.step((0,)*4,(30,)*4)
    start=np.asarray(f.pose[:2])
    rotation=0.
    for _ in range(150):
        f=c.step((0,)*4,(30,)*4)
        rotation+=np.mean(f.rpm)*RPM*.02
    delta=np.asarray(f.pose[:2])-start
    return dict(window_s=[1.,4.],target_rpm=30.,actual_mean_wheel_delta_rad=float(rotation),
                delta_xy_m=delta.tolist(),effective_radius_mm=float(1000*np.linalg.norm(delta)/rotation))


def corner(out, mu):
    c=ChassisPhysics(mu=mu)
    c.reset(*entry(),-math.pi/6)
    angular=.3
    vx=np.array([.18-angular*y for x,y in WHEELS])
    vy=np.array([angular*x for x,y in WHEELS])
    turn_steer=np.arctan2(vy,vx)
    turn_drive=np.hypot(vx,vy)/RADIUS/RPM
    trace=[]; support=[]
    for tick in range(160):
        steer,rpm=((0.,)*4,(30.,)*4) if tick<50 else (turn_steer,turn_drive)
        f=c.step(steer,rpm)
        trace.extend(c.tire_trace.copy())
        support.extend(f.contact_masks)
    log=np.asarray(trace); use=log[:,1]>0
    np.savez_compressed(out/f'mujoco-corner-mu{mu:.2f}.npz',tire=log,mask=support)
    return dict(mu=mu,turn_twist_reference_mps_radps=[.18,0.,angular],steps=len(log),
                four_contact_fraction=support.count(15)/len(log),kinetic_steps=int(use.sum()),
                peak_patch_slip_mps=float(log[:,0].max()),work_J=float(log[:,5].sum()*STEP),
                peak_kinetic_power_W=float(log[use,5].max()) if use.any() else None,
                max_ratio_force_over_mu_normal=float(log[:,4].max()),
                max_power_minus_wrench_power_W=float(np.max(np.abs(log[:,5]-log[:,6]))))


def public_routes(path):
    if path is None:
        return []
    rows=[]
    for seed in (101,102):
        evidence=path/f'B2-{seed}.json'
        r=json.loads(evidence.read_text())
        runtime=path/f'B2-{seed}-runtime.json'
        tape=path/f'B2-{seed}.csv.gz'
        manifest=json.loads(runtime.read_text())
        if (r['method'],r['angle'],r['seed'])!=('B2',-30,seed):
            raise ValueError(f'Wrong method, route or seed in {evidence}')
        if manifest['model_id']!=r['model_id'] or (rows and rows[0]['model_id']!=r['model_id']):
            raise ValueError('Mixed physical model IDs')
        for name in ('physics.py','terrain.py','physics_step.c'):
            held=manifest['source_at_first_initialization_sha256']['wing_mj/'+name]
            if held!=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest():
                raise ValueError(f'Wrong physics build in {evidence}')
        metric=r['physics']
        steps=metric['native_scored_steps']
        full=metric['native_four_wheel_steps']
        post_ticks=metric['post_contact_control_ticks']
        body_ticks=metric['body_contact_control_ticks']
        if any(type(value) is not int or not 0<=value<=metric['control_intervals']
               for value in (post_ticks,body_ticks)):
            raise ValueError(f'Invalid physical contact counters in {evidence}')
        rows.append(dict(angle=r['angle'],seed=seed,native_steps=steps,full_steps=full,
                         four_contact_fraction=full/steps,
                         missing_steps=round(r['elapsed_s']/STEP)-steps,
                         terminal=r['reason'],finished=r['reason']=='success',true_p5_mm=r['true_p5_mm'],
                         body_contact=bool(body_ticks),post_contact=bool(post_ticks),
                         body_contact_control_ticks=body_ticks,post_contact_control_ticks=post_ticks,
                         segments=r['segment_counts'],source=str(evidence),model_id=r['model_id'],
                         runtime_sha256=hashlib.sha256(runtime.read_bytes()).hexdigest(),
                         trace_sha256=hashlib.sha256(tape.read_bytes()).hexdigest(),
                         source_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest()))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('evidence/sim2sim'))
    p.add_argument('--routes',type=Path,help='Directory of attested public B2/101 and B2/102 runs.')
    p.add_argument('--attach-routes',action='store_true',help='Validate and attach routes to existing pad evidence.')
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if args.attach_routes:
        if not args.routes:
            p.error('--attach-routes requires --routes')
        result=out/'mujoco-physics.json'
        report=json.loads(result.read_text())
        for name,stored in report['calibration_files_sha256'].items():
            digest=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            if name!=Path(__file__).name and digest!=stored:
                raise ValueError('Pad and current physics differ')
        report['routes']=public_routes(args.routes)
        report['route_attachment_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result.write_text(json.dumps(report,indent=2)+'\n')
        return
    report=dict(stl_sha256=hashlib.sha256(WING.read_bytes()).hexdigest(),
                upper_and_lower_original_route_triangles={a:len(crop(a)[1]) for a in (-30,-40)},
                wheel_envelope_m=[2*RADIUS,.041],tread_flat_halfwidth_m=TREAD_HALF_FLAT,
                contact_solref=[DEFAULT_REF,1],contact_solimp=[IMPEDANCE,IMPEDANCE,.01,.5,2],
                timestep_s=STEP,steer_and_wheel_torque_Nm=[5,2],
                static=pad(out),domains=[domain(out,mu,rpm) for mu,rpm in
                                         [(1.,50),(.55,35),(.30,25)]],
                independent_rolling={name:rolling(flat) for name,flat in [('flat',True),('wing',False)]},
                slip_corner=[corner(out,mu) for mu in (.3,1.)],routes=public_routes(args.routes),
                calibration_files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (Path(__file__),Path(__file__).with_name('terrain.py'),Path(__file__).with_name('physics.py'),
                 Path(__file__).with_name('physics_step.c'))})
    (out/'mujoco-physics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if not report['static']['pass_gate'] or not all(x['pass_gate'] for x in report['domains']):
        raise SystemExit(2)

if __name__=='__main__':
    main()
