"""Service/state contracts with generated ROS IDL and simulated measurements. No Gazebo or hardware."""
import argparse
import hashlib
import json
import socket
from uuid import uuid4
from pathlib import Path

from chassis_ros.srv import Command, GetOperation

from .session import Sample, Session
from .transport import Bus, FROZEN, SimClock, frozen_modules, transport_client


class Rig:
    def __init__(self, *, fault=False):
        self.clock = SimClock()
        self.clock.now = 5.
        _, self.module, self.controller_type, self.sticks = frozen_modules(self.clock)
        self.events = []
        self.bus = Bus(self.clock,15,self.events)
        self.client = transport_client(self.module,self.bus)
        self.h16 = self.controller_type(self.client)
        self.seq = 0
        self.emit(fault=fault)

    def emit(self, *, dt=.02, owner=0, op=0, stopped=True, rpm=0., fault=False, device=0, sampled=None):
        self.clock.now = round(self.clock.now+dt,9)
        self.seq += 1
        row = Sample(seq=self.seq,generation=self.bus.generation,t=self.clock.now,owner=owner,operation=op,
                     stopped=stopped,rpm=[float(rpm)]*4,angles=[0.]*4,fault=fault,wheel_fault_mask=device)
        if sampled is not None:
            row["wheel_sample_t"] = sampled
        self.bus.observe(row)
        return row

    def progress(self, op):
        return self.bus.query(GetOperation.Request(operation_id=op)).progress

    def another(self, name):
        return transport_client(self.module,self.bus,owner=name)

    def button(self, *, edge=False, switches=None, batch=True):
        if self.client.timer:
            self.client.timer.advance(self.clock.now)
        sample = self.sticks("stop",1,0,(0,0),0.,0.,0.,stop_edge=edge,reset_switches=switches,reset_batch_ok=batch)
        self.h16.tick(sample,self.clock.now,frame_received=self.clock.now)


def stop_and_halt():
    r = Rig()
    other = r.another("other-owner")
    grant = other.send("claim").result()
    other.accept_claim(grant)
    r.emit(owner=grant.session_id)
    halt = other.send("halt").result()
    r.emit(owner=grant.session_id,op=halt.operation_id)
    assert r.progress(halt.operation_id)==3 and r.bus.owner==grant.session_id
    drive = other.send("set_velocity",vx_mps=.1).result()
    r.emit(owner=grant.session_id,op=drive.operation_id,stopped=False,rpm=8.)
    r.button(edge=True)  # The H16 sender holds no session. Another client owns and moves.
    stop = r.h16.future.result()
    assert stop.accepted and stop.session_id==0 and r.bus.kind=="S" and r.bus.owner==0
    assert not other.send("set_velocity",vx_mps=.2).result().accepted
    # Old stationary readback or an old/native operation ID cannot prove this STOP.
    r.emit(owner=0,op=drive.operation_id)
    r.button()
    r.emit(owner=0,op=stop.operation_id,stopped=False,rpm=2.)
    r.button()
    sampled = r.clock.now
    for _ in range(12):
        r.emit(op=stop.operation_id,sampled=sampled)
        r.button()
    assert r.progress(stop.operation_id)!=3
    # Interrupt the quiet interval, then measure 200 ms using fresh individual samples.
    r.emit(op=stop.operation_id,stopped=False,rpm=.51)
    r.button()
    for _ in range(10):
        r.emit(op=stop.operation_id)
        r.button()
    assert r.progress(stop.operation_id)!=3
    r.emit(op=stop.operation_id)
    r.button()
    assert r.progress(stop.operation_id)==3
    for _ in range(3):
        r.emit(op=stop.operation_id)
        r.button()
    assert r.h16.phase=="idle" and len([x for x in r.events if x.get("command")=="stop"])==1
    no_owner = other.send("stop").result()
    assert no_owner.accepted and no_owner.operation_id!=stop.operation_id and not r.bus.owner
    return dict(cross_owner_stop_accepted=True,no_owner_stop_accepted=True,old_session_velocity_denied=True,
                halt_retains_owner=True,prestop_or_republished_samples_rejected=True,new_quiet_window_s=.2,
                stop_edge_count=1,terminal_progress=3)


def unknown_claim():
    r = Rig()
    c = r.client
    c.control.response_delay_s=.20
    r.h16.phase="claim"
    r.h16.future=c.send("claim")
    late=r.h16.future
    grant_a=r.bus.owner
    r.h16.usb_disconnected(r.clock.now)
    assert r.h16.pending_claim and not c.session and not r.h16.auto_claim
    # Independent STOP followed by fresh CLAIM; the late A grant must never revoke B.
    b=r.another("replacement")
    stop=b.send("stop").result()
    grant=b.send("claim").result()
    b.accept_claim(grant)
    assert grant.session_id!=grant_a
    for _ in range(13):
        r.emit(op=stop.operation_id)
        r.h16._reconcile_claim()
    assert late.result().session_id==grant_a and not c.session
    assert r.bus.owner==grant.session_id and r.h16.pending_claim
    for _ in range(30):
        b.send("heartbeat")
        r.emit(owner=grant.session_id)
        r.h16._reconcile_claim()
    assert r.h16.pending_claim  # Still before the abandoned request TTL.
    for _ in range(10):
        b.send("heartbeat")
        r.emit(owner=grant.session_id)
        if r.h16.pending_claim:r.h16._reconcile_claim()
    assert r.h16.pending_claim is None and r.bus.owner==grant.session_id
    # Lost acknowledgement: only the strictly later server publication can clear it.
    q=Rig()
    q.client.control.response_delay_s=20.
    q.h16.phase="claim"
    q.h16.future=q.client.send("claim")
    unresolved=q.h16.future
    q.h16.usb_disconnected(q.clock.now)
    foreign=q.another("safety-operator")
    stopped=foreign.send("stop").result()
    q.emit(dt=1.,op=stopped.operation_id)
    q.h16._reconcile_claim()
    assert q.h16.pending_claim and unresolved in q.bus.pending
    q.emit(op=stopped.operation_id)
    q.h16._reconcile_claim()
    assert q.h16.pending_claim is None and unresolved not in q.bus.pending
    return dict(late_grant_not_adopted=True,replacement_owner_preserved=True,
                strict_ttl_boundary=True,unreturned_receipt_removed=True)


def world_and_lease():
    r=Rig()
    client=r.client
    grant=client.send("claim").result()
    client.accept_claim(grant)
    r.emit(owner=grant.session_id,dt=1.)
    assert r.bus.kind=="L" and not r.bus.owner and r.bus.wire_owner==grant.session_id
    req=Command.Request(owner=r.bus.name,request_id=81,command=Command.Request.STOP,ttl_ms=2000)
    req.issued_at.sec,req.issued_at.nanosec=divmod(r.clock.time_ns(),10**9)
    r.client.control.response_delay_s=5.
    future=r.client.send("stop")
    old_op=r.bus.op
    old_bus=r.bus
    old_bus.retire()
    assert future.done() and isinstance(future.exception(),ConnectionError)
    assert not old_bus.command(req).accepted
    r.clock.next_generation(0.)
    r.bus=Bus(r.clock,16,[])
    r.client=transport_client(r.module,r.bus)
    r.emit(dt=.02)
    assert not r.bus.command(req).accepted and r.progress(old_op)==0
    try:r.bus.observe(Sample(generation=15,seq=500,t=r.clock.now))
    except ValueError:pass
    else:raise AssertionError("old epoch readback accepted")
    req.issued_at.sec,req.issued_at.nanosec=divmod(r.clock.time_ns(),10**9)
    assert r.bus.command(req).accepted
    return dict(lease_expiration_is_control_lost=True,retired_endpoint_inert=True,past_call_invalidated=True,
                rewind_rejects_old_unowned_stop=True,previous_epoch_operation_unknown=True,
                previous_epoch_feedback_rejected=True)


def maintenance():
    r=Rig(fault=True)
    x_begin=None
    fault=True
    last_reset=0
    # Independent input/feedback fixture; the unmodified upstream H16 decides when to send X.
    def tick(position, *, device=0):
        nonlocal fault,x_begin,last_reset
        bus=r.bus
        kind=bus.kind
        owner=bus.wire_owner if kind not in ("S","R","L") else 0
        if kind=="X" and x_begin is None:
            x_begin=r.clock.now
            last_reset=bus.op
        after=0. if x_begin is None else r.clock.now-x_begin
        if x_begin is not None and after>=.2-1e-8:fault=False
        r.emit(owner=owner,op=bus.op,stopped=kind!="X" or after>=.2-1e-8,fault=fault,device=device)
        r.button(switches=position)
    tick((0,0))
    for _ in range(106):tick((1,-1))
    for _ in range(60):tick((0,0))
    resets=[e for e in r.events if e.get("command")=="reset_fault"]
    assert len(resets)==1 and x_begin is not None and r.progress(last_reset)==3, (r.h16.phase,r.h16.status,r.events)
    assert r.h16.phase=="idle" and not r.bus.owner and not r.client.session
    assert not [e for e in r.events if e.get("command")=="set_velocity"]
    fault=True
    r.emit(op=r.bus.op,fault=True)
    r.button(switches=(0,0))
    assert r.h16.reset_manual and not r.h16.auto_claim
    bad=Rig(fault=True)
    bad.h16.phase="idle"
    for step in range(120):
        bad.emit(fault=True,device=1)
        bad.button(switches=(0,0) if step in (0,119) else (1,-1))
    assert not bad.bus.owner and bad.h16.phase=="idle"
    assert all(e.get("command")!="reset_fault" for e in bad.events)
    assert bad.client.state.steering_by_id[1].fault==1 and not any(w.fault for w in bad.client.state.drive_channels)
    return dict(valid_gesture_sent_one_reset=True,physical_reset_sample_restarted_stop_window=True,
                post_reset_released=True,refault_within_10s_requires_manual=True,
                device_alarm_inhibits_recovery=True,device_fault_separate_from_global_latch=True)


def session_socket():
    # Exercise the production socket reader, generation rollover, H16 sample producer
    # and outgoing arithmetic directly. This intentionally sends no commands to Gazebo.
    path="\0wing-h16-contract-"+uuid4().hex
    with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as listener:
        listener.bind(path)
        listener.listen()
        with Session(path) as session:
            peer,_=listener.accept()
            with peer:
                def input_frame(gen,seq,t,op=0,mask=0):
                    packet=[gen,seq,t,int(bool(mask)),1,0,op,"0",*([0.]*18),0,*([0.]*8),mask]
                    peer.sendall(" ".join(map(str,packet)).encode())
                    return session.read()

                input_frame(3,1,5.0)
                session.tick(switch="control")
                assert peer.recv(1024).decode().split()[4]=="I"
                input_frame(3,2,5.02)
                session.tick(switch="stop")
                output=peer.recv(1024).decode().split()
                op=int(output[3])
                assert output[4]=="S" and int(output[2])==0 and op>>32==3
                input_frame(3,3,5.04,op)
                session.tick(switch="stop")
                assert int(peer.recv(1024).decode().split()[3])==op
                old=session.bus
                input_frame(4,1,.01,mask=4)
                assert not old.active and session.bus.active and session.last_switch is None
                assert session.client.state.steering_by_id[2].fault==1
                session.maintenance_tick((0,0))
                assert peer.recv(1024).decode().split()[4]=="I"
                try:input_frame(3,10,5.16)
                except RuntimeError as exc:assert "retired" in str(exc)
                else:raise AssertionError("old native packet accepted")
    return dict(real_seqpacket=True,automatic_stop_edge=True,held_switch_single_ticket=True,
                native_36_field_device_mask=True,maintenance_input_only_via_separate_method=True,
                old_generation_feedback_rejected=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=dict(scope="actual generated ROS IDL and frozen H16, virtual clock and explicit measured-data fixture",
                stop=stop_and_halt(),late_claim=unknown_claim(),epoch=world_and_lease(),maintenance=maintenance(),session=session_socket())
    sources = ("chassis_tools/client.py", "chassis_tools/stream.py", "chassis_tools/h16/control.py",
               "chassis_tools/h16/input.py", "msg/State.msg", "srv/Command.srv", "srv/GetOperation.srv")
    result["frozen_sha256"] = {name: hashlib.sha256((FROZEN / name).read_bytes()).hexdigest() for name in sources}
    result["command_request_type"] = Command.Request.__module__ + "." + Command.Request.__qualname__
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x") as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
