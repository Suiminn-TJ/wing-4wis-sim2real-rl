"""Exercise the frozen H16 controller and ROS velocity request at all three gears on a stationary service fixture."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import yaml
from gate_b.motion_guard import guarded_command
from gate_b.native import allocate
from gate_b.plant import primitives, requested_motion
from . import transport
from .session import Sample
from .units import H16Units


def same(values,expected):
    if len(values)!=len(expected) or any(not math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-11) for x,y in zip(values,expected)):
        raise AssertionError((values,expected))


def deliver(clock,client_module,controller_type,sticks,units,cmd,expected):
    bus=transport.Bus(clock,1,[])
    client=transport.transport_client(client_module,bus)
    control=controller_type(client,*units.tuning)
    source=clock.now
    for i in range(100):
        clock.now=source+.02*i
        row=Sample(t=clock.now,seq=i,fault=False,owner=bus.owner,operation=bus.op,stopped=True,angles=[0.]*4,rpm=[0.]*4)
        bus.observe(row)
        if client.timer:
            client.timer.advance(clock.now)
        axes=[cmd[k] for k in ('forward','left','turn')] if control.phase=='drive' else (0.,0.,0.)
        packet=sticks('stop' if i==0 else 'control',cmd['mode'],cmd['gear'],cmd['pivot'],*axes)
        control.tick(packet,clock.now,frame_received=clock.now)
        if bus.kind=='V':
            same(bus.args,expected)
            same(units.reference(cmd),bus.args)
            angles,rpm=allocate(bus.args,row.angles)
            return dict(command=cmd,expected_reference_si=expected,accepted_ros_reference_si=bus.args,
                        sim_clock_s=clock.now-source,phase=control.phase,sdk_allocated_angles_rad=angles,sdk_allocated_rpm=rpm)
    raise AssertionError((cmd,control.phase,control.status,bus.events))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=transport.ROOT
    cfg=root/'vendor/chassis_sdk/config/chassis.rk3588.yaml'
    clock=transport.SimClock()
    clock.now=5.
    _,module,controller,sticks=transport.frozen_modules(clock)
    units=H16Units.from_config(yaml.safe_load(cfg.read_text()),sys.modules[sticks.__module__])
    forward,yaw,half_l,half_w=units.tuning
    recorded={}
    for gear,gain in enumerate(units.gains):
        cases={}
        def check(name,cmd,expected):
            cases[name]=deliver(clock,module,controller,sticks,units,cmd,expected)
        check('mode1_si',units.encode(1,forward_mps=.22,yaw_radps=-.30,gear=gear),(.22,0.,-.30,0.,0.))
        check('mode2_signed',units.encode(2,forward_mps=-.22,bearing_rad=math.pi/4,gear=gear),
              (-.22/math.sqrt(2),-.22/math.sqrt(2),0.,0.,0.))
        check('mode3_capped',units.encode(3,yaw_radps=3.14,gear=gear),(0.,0.,.30,0.,0.))
        check('mode4_pivot',units.encode(4,(-1,1),yaw_radps=-.30,gear=gear),(0.,0.,-.30,-half_l,half_w))
        check('mode5_diagonal',units.encode(5,forward_mps=.16,left_mps=.12,yaw_radps=.24,gear=gear),(.16,.12,.24,0.,0.))
        check('mode5_radial_saturation',units.encode(5,forward_mps=4.,left_mps=-3.,gear=gear),
              (.8*forward*gain,-.6*forward*gain,0.,0.,0.))
        raw=dict(mode=4,pivot=(1,-1),gear=gear,forward=0.,left=0.,turn=1.)
        check('diagnostic_full_yaw_stick',raw,(0.,0.,yaw*gain,half_l,-half_w))
        raw_linear=dict(mode=1,pivot=(0,0),gear=gear,forward=1.,left=0.,turn=0.)
        check('diagnostic_full_linear_stick',raw_linear,(forward*gain,0.,0.,0.,0.))
        unknown=dict(reason='unknown_support',authorized=False,obstacle_cells=0,drop_cells=0,hull_known=0,support_known=0)
        public=dict(phase=1,p1=(0.,0.,0.),lookahead=(0.,-.9),heading_rad=-1.4,mode=5,pivot=(0,0))
        crab=primitives(1,public,(0,0),units,gear)
        guarded,label=guarded_command(1,crab,requested_motion(crab,units),unknown,True)
        assert label=='caution_entry' and guarded['turn']==crab['turn']
        check('mode2_unknown_bearing',guarded,(0.,-.08,0.,0.,0.))
        for mode,action,cmd,expected in ((3,2,units.encode(3,yaw_radps=.30,gear=gear),(0.,0.,.12,0.,0.)),
                                        (5,5,units.encode(5,left_mps=.2,gear=gear),(0.,.08,0.,0.,0.))):
            guarded,label=guarded_command(action,cmd,requested_motion(cmd,units),unknown,True)
            assert label=='caution_entry'
            check(f'mode{mode}_unknown',guarded,expected)
        recorded[str(gear)]=cases
    sources=['gate_h16/units.py','gate_h16/units_check.py','gate_b/plant.py','gate_b/motion_guard.py',
             'gate_h16/transport.py','vendor/h16/chassis_tools/h16/input.py','vendor/h16/chassis_tools/h16/control.py',
             'vendor/h16/chassis_tools/stream.py','vendor/chassis_sdk/config/chassis.rk3588.yaml','build/gate-b/libgate_allocator.so']
    data=dict(tuning=units.tuning,gear_gains=units.gains,results=recorded,
              source_sha256={path:hashlib.sha256((root/path).read_bytes()).hexdigest() for path in sources},
              scope='20 ms simulated stationary feedback fixture; actual frozen H16 controller and velocity stream, generated ROS set_velocity request accepted by simulation endpoint, compiled SDK allocation at zero initial steering. No Gazebo motion or hardware measurement.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as out:
        json.dump(data,out,indent=2,allow_nan=False)
        out.write('\n')
    print(f'{sum(map(len,recorded.values()))} accepted service requests across {len(recorded)} gears')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
