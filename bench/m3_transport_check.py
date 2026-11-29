"""Offline transport contract. Run with the simulation Python, without Gazebo."""
import json
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from gate_a.policy import Navigation
from gate_a.ros_sensors import SensorWindow
from gate_b.onboard_pose import RelativeHeading
from gate_b.plant import ActuatorSession, Plant
from gate_b.observations import require_ready
from gate_b.steering_trace import SteeringTrace
from gate_b.safety import SteeringSafety
from gate_b.transport_delay import DelayLink


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected rejected stale, duplicate or rewound simulation sample")


def verify(delay):
    epoch=("offline",3)
    fifo=DelayLink(delay)
    fifo.reset(epoch)
    fifo.send(epoch,1.0,"old")
    if delay:
        for _ in range(20):
            assert fifo.receive(epoch,1.0)==[]  # a paused simulation does not advance the transport
        assert fifo.receive(epoch,1+delay/1000-1e-6)==[]
    assert fifo.receive(epoch,1+delay/1000)[0].value=="old"
    assert not fifo.receive(epoch,1+delay/1000)
    rejected(lambda: fifo.send(epoch,1.0,"duplicate"))
    rejected(lambda: fifo.receive(epoch,.5))
    fifo.send(epoch,2.0,"retired")
    fifo.reset(("offline",4))
    rejected(lambda: fifo.receive(epoch,2.5))
    rejected(lambda: fifo.send(epoch,2.5,"late"))
    assert not fifo.receive(("offline",4),0.)
    fifo.send(("offline",4),0.,"new")
    assert [x.value for x in fifo.receive(("offline",4),delay/1000)]==["new"]

    plant=object.__new__(Plant)
    plant.world_id,plant.epoch="offline",epoch
    plant.command_link,plant.observation_link=DelayLink(delay),DelayLink(delay)
    for link in (plant.command_link,plant.observation_link):
        link.reset(epoch)
    plant.sim=NS(control=NS(selection=(5,None),stream=True,phase="drive"),bus=NS(kind="V"),tick=Mock(),authorize_velocity=Mock())
    plant.option_serial=1
    plant.actuator_serial=None
    plant.cap_latched=False
    plant.safety=SteeringSafety()
    plant.cap_replacements=0
    plant.first_cap=None
    plant.trace_delay=True
    plant.calibration_commands={}
    plant.calibration_observations={}
    plant.board=None
    plant.warming=False
    plant.surface=NS(clearance=lambda x,*_: {"min_m":x})
    plant.camera=NS(tick=lambda *_: [])
    plant.angle=-30
    plant.points=[(i+1.,0.) for i in range(5)]
    spec=dict(kind="route",method="route",points=plant.points,goal_yaw=0.,prior=(0,0,0),tag=(0,0))
    plant.heading=RelativeHeading()
    plant.nav=Navigation(spec)
    plant.local_odom=Navigation(spec)
    plant.map=NS(last=1e6,distances=lambda *_: [1.]*8)
    plant.sensors=SensorWindow()
    plant.sensors.begin(3,-1.,1)
    plant.leg=1
    plant.last_mode=5
    plant.last_selection=(5,(0,0))
    plant.switched=1.
    plant.modes=plant.control_ticks=plant.fresh_imu_ticks=0
    plant.min_clr=float("inf")
    plant.settled_from=plant.public_settled_from=None
    plant.public_pose_trace=None
    ticks=delay//20
    for i in range(12):
        now=1.+.02*i
        plant.sensors.put("imu",now,i+1,[i,0.,0.,0.])
        plant.sensors.put("joints",now,i+1,8)
        plant.sensors.put("cloud",now,i+1,(1,[(3,0,0)]))
        plant.row=NS(generation=3,t=now,seq=i,angles=[i/100.]*4,rpm=[float(i)]*4,stopped=i==0,
                     pose=[100+i,0.,0.,0.,0.,0.])
        plant.exiting=i==6
        plant.option_serial=i
        cmd=dict(mode=5,pivot=(0,0),forward=i/20.,left=0.,turn=0.)
        serial=plant._dispatch(cmd,5)
        plant._observe()
        assert plant.clearance==100+i  # private scorer is never queued
        delivered=i-ticks
        tick=plant.sim.tick.call_args.kwargs
        if delivered<0:
            assert plant.board is None and serial is None and tick=={"mode":5}
            continue
        pub=plant.public()
        assert pub["t"]==now and pub["angles"]==[delivered/100.]*4
        assert pub["rpm"]==[float(delivered)]*4 and pub["twist"][2]==delivered
        assert pub["settled"]==(delivered==0) and plant.board["t"]==1.+.02*delivered
        assert "pose" not in plant.board and "clearance" not in plant.board and "critic" not in pub
        assert serial==delivered
        if delivered==6:
            assert tick["exiting"] is True
        else:
            assert tick["forward"]==delivered/20.
        assert plant.sim.tick.call_count==i+1
    for link in (plant.observation_link,plant.command_link):
        stats=link.summary()
        assert stats["received"]==12-ticks and stats["pending"]==ticks
        assert stats["min_ns"]==stats["max_ns"]==delay*1_000_000
    return {"delay_ms":delay,"commands_delivered":plant.command_link.received,
            "observations_delivered":plant.observation_link.received,"private_score_frames":12}


def hard_limit(delay_ms,action,soft=False,edge=False):
    """Send via the real option boundary and capture the final serialized Gazebo wire."""
    t0=100
    limit_ticks=150 if action==2 else 75
    target_mode=3 if action==2 else 5
    delay_ticks=delay_ms//20
    axes=(0.,0.,.30) if action==2 else (.22,0.,0.)
    sim=object.__new__(ActuatorSession)
    sim.reset_deadline_meter()
    sim.bus=NS(kind="V",wire_owner=21,op=11,args=(0.,0.,0.,.185,-.130))
    sim.socket=Mock()
    sim.control=NS(phase="halt",selection=None)
    plant=object.__new__(Plant)
    plant.sim=sim
    plant.safety=SteeringSafety()
    plant.world_id="test"
    plant.option_serial=1
    plant.actuator_serial=None
    plant.exiting=False
    plant.cap_latched=False
    plant.cap_replacements=0
    plant.first_cap=None
    plant.calibration_commands={}
    plant.trace_delay=True
    plant.command_link=DelayLink(delay_ms)
    plant.command_link.reset(("test",3))
    align_ticks=0
    def tick(*,mode=5,forward=0.,left=0.,turn=0.,**unused):
        nonlocal align_ticks
        if plant.actuator_serial is not None and sim.control.phase!="drive":
            align_ticks+=1
            if align_ticks==5:
                sim.control.phase="drive"
                sim.control.selection=(target_mode,None)
        requested=(forward,left,turn)
        # Reproduce an outstanding H16 receipt/unchanged cached velocity at
        # the boundary. Even a stale V must be harmless after the hard cap.
        if any(requested) or not (sim.cap_velocity or edge):
            target=(*requested,.185,-.130)
            # Unchanged targets are deduplicated; the cached packet remains.
            if target!=sim.bus.args:
                sim.bus.args=target
        sim._send("V",sim.bus.args)
    sim.tick=tick
    timeline=[]
    i=0
    def step(ser,kind):
        nonlocal i
        plant.option_serial=ser
        forward,left,turn=axes if kind!=6 else (0.,0.,0.)
        cmd=dict(mode=target_mode,pivot=(0,0),forward=forward,left=left,turn=turn)
        sim.pending=True
        sim.row=plant.row=NS(generation=3,seq=i,t=(t0+i)*.02)
        received=plant._dispatch(cmd,kind)
        wire=sim.socket.sendall.call_args.args[0].decode().split()
        assert wire[:5]==["3",str(i),"21","11","V"]
        sent=tuple(map(float,wire[5:]))
        assert sent==sim.forwarded_velocity and sent[3:]==(.185,-.130)
        timeline.append(dict(tick=i,sent_serial=ser,received_serial=received,drive_ticks=plant.drive_ticks
                             if plant.actuator_serial is not None else 0,
                             nonzero=any(sent[:3]),wire_cap=sim.cap_velocity))
        i+=1
    cutoff=limit_ticks-delay_ticks-1 if edge else (6 if soft else limit_ticks)
    while plant.actuator_serial is None or plant.drive_ticks<cutoff:
        assert i<500
        step(1,action)
    decision=i
    for _ in range(delay_ticks+5):
        step(2,6)
    brake_end=i
    for _ in range(delay_ticks+3):
        step(3,action)
    first_new=next(t for t in timeline[brake_end:] if t["received_serial"]==3)
    assert first_new["nonzero"] and not first_new["wire_cap"]
    assert align_ticks==5 and decision==delay_ticks+5+cutoff
    assert not any(t["nonzero"] for t in timeline[:delay_ticks+5])
    actual_ticks=sum(t["nonzero"] for t in timeline[:brake_end])
    category="rotation" if action==2 else "translation"
    assert not any(sim.wire_overruns.values())
    assert sim.peak_wire_ticks[category]==actual_ticks
    if edge:
        assert actual_ticks==limit_ticks and not plant.cap_replacements
        # The last legal residual V enters after A6 reaches H16, then the
        # unchanged cached V is zeroed before it can exceed the old budget.
        assert timeline[decision+delay_ticks]["nonzero"] and not timeline[decision+delay_ticks+1]["nonzero"]
        assert sim.neutralized_wire_frames>0
    elif soft:
        assert actual_ticks==cutoff+delay_ticks and not plant.cap_replacements
    else:
        assert actual_ticks==limit_ticks
        assert plant.cap_replacements==delay_ticks
        assert not any(t["nonzero"] for t in timeline[decision:brake_end])
    return dict(action=action,one_way_ms=delay_ms,soft_stop=soft,cached_soft_edge=edge,
                cached_nonzero_wire_frames_zeroed=sim.neutralized_wire_frames,h16_switch_ticks_excluded=align_ticks,
                original_serial_nonzero_wire_s=actual_ticks*.02,late_nonzero_neutralized=plant.cap_replacements,
                terminal_trace=timeline[decision-2:brake_end],first_identical_target_resumed=first_new)


def reset_gate(delay_ms):
    sensors=SensorWindow()
    sensors.begin(1,.98,1)
    sensors.reset_proof={"generation":1,"reset_stamp":.98}
    clock=iter(range(12))
    def read():
        i=next(clock)
        now=1.+i*.02
        sensors.put("imu",now,i+1,[0.,0.,0.,0.])
        sensors.put("joints",now,i+1,8)
        sensors.put("cloud",now,i+1,(1,np.array([[1.,0.,-.2]])))
        return NS(generation=1,t=now,seq=i,angles=[math.pi/2]*4,angle_targets=[math.pi/2]*4,
                  rpm=[0.]*4,stopped=True,owner=1,pose=[-42.49,-94.54,4.,0.,0.,-.52])
    sim=NS(control=NS(selection=(5,None),stream=True,phase="drive",centered=False),tick=Mock(),
           placement_evidence=[],read=read,reset_deadline_meter=Mock())
    surface=NS(clearance=lambda *_:dict(min_m=1.,obstacle_m=1.,edge_m=1.))
    with TemporaryDirectory() as directory, patch("gate_b.plant.H16Units.from_session"), \
            patch("gate_b.plant.reset_and_claim",side_effect=lambda *_args,**_kwargs:read()), \
            patch("gate_b.plant.TagCamera",return_value=NS(tick=lambda *_:[])), \
            patch.dict("os.environ",{"WING_GATE_DELAY_MS":str(delay_ms)},clear=True):
        plant=Plant(sim,sensors,surface,-30)
        plant.archive=Path(directory)
        plant.native=NS(begin=Mock(),steps=0,full=0,last=round((1+delay_ms/1000)*1e9))
        trace=StringIO()
        plant.steering_trace=SteeringTrace(trace)
        packet=plant.reset(3,{"layout":"parallel"})
        start=packet["public"]["t"]
        require_ready(packet["ready"],start)
        assert round((start-1)*1000)==delay_ms
        assert packet["ready"]["imu_t"]==packet["ready"]["cloud_t"]==1.
        assert packet["ready"]["joint_t"]==[1.]*8
        assert sim.tick.call_count==delay_ms//20
        plant.native.begin.assert_called_once_with(start)
        nxt=read()
        plant.safety.update(nxt.t,nxt.angle_targets,nxt.angles)
        assert plant.safety.summary()["control_intervals"]==1
        assert float(trace.getvalue().splitlines()[1].split(",")[1])==start
    return start


if __name__=="__main__":
    print(json.dumps({"source":"offline deterministic timestamp fixtures",
                      "profiles":[dict(**verify(delay),reset_ready_at_s=reset_gate(delay)) for delay in (0,40,60,80)],
                      "actuator_deadlines":[hard_limit(delay,action,soft,edge) for delay in (0,40,80)
                                            for action in (2,5) for soft,edge in ((False,False),(True,False),(True,True))]},indent=2))
