"""Offline checks for the generated H16 contracts and virtual clock rejection paths."""
import hashlib
import json
from pathlib import Path
import sys
from chassis_ros.msg import State
from chassis_ros.srv import Command, GetOperation
from .transport import Bus, ROOT, SimClock, frozen_modules, transport_client
from .session import Sample


def check():
    clock=SimClock()
    clock.now=5
    _,module,_,_=frozen_modules(clock)
    bus=Bus(clock,21,[])
    client=transport_client(module,bus)
    row=Sample(t=clock.now, fault=False, owner=0, operation=0, stopped=True,
               angles=[.040,-.03,.02,-.01], rpm=[.1,-.2,.3,-.4])
    bus.observe(row)
    assert isinstance(client.state,State)
    drive=[(w.controller,w.channel,w.motor_rpm) for w in client.state.drive_channels]
    steer=[(w.id,w.angle_rad) for w in client.state.steering_by_id]
    assert drive==[(0,0,-.3),(0,1,-.4),(1,0,-.2),(1,1,-.1)]
    assert steer==[(1,.03),(2,-.04),(3,-.02),(4,.01)]
    request=Command.Request(owner=bus.name,request_id=1,ttl_ms=1000,command=Command.Request.CLAIM)
    request.issued_at.sec,request.issued_at.nanosec=divmod(clock.time_ns()-2_000_000_000,10**9)
    assert not bus.command(request).accepted
    request.issued_at.sec,request.issued_at.nanosec=divmod(clock.time_ns(),10**9)
    reply=bus.command(request)
    assert isinstance(reply,Command.Response) and reply.accepted
    assert not bus.command(request).accepted
    predecessor=(20<<32)+9
    query=bus.query(GetOperation.Request(operation_id=predecessor))
    assert isinstance(query,GetOperation.Response) and query.progress==0
    clock.now+=.51
    try: client.fresh_state()
    except TimeoutError: pass
    else: raise AssertionError("stale sample accepted")
    assert not client.stopped_feedback(4.0)
    clock.now=5
    req=Command.Request(owner=bus.name,request_id=200,ttl_ms=1000,command=Command.Request.SET_VELOCITY,
                        session_id=predecessor)
    req.issued_at.sec,req.issued_at.nanosec=divmod(clock.time_ns(),10**9)
    assert not bus.command(req).accepted
    req.session_id,req.request_id,req.command=bus.owner,2,Command.Request.HEARTBEAT
    assert bus.command(req).accepted
    interfaces={}
    for path in sorted((ROOT/"src/chassis_ros").glob("*/*")):
        if path.suffix in (".msg",".srv"):
            interfaces[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(interfaces)==5
    return dict(real_state_type=str(type(client.state)),real_reply_type=str(type(reply)),
                expired_request_rejected=True,duplicate_rejected=True,stale_session_rejected=True,
                stale_receipt_rejected=True,old_operation_unknown=True,
                rejected_old_session_did_not_consume_live_sequence=True,motor_drive_by_channel=drive,
                motor_angle_by_id=steer,interface_sha256=interfaces)


if __name__=="__main__":
    result=check()
    if len(sys.argv)==2:
        path=Path(sys.argv[1]);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x") as out: json.dump(result,out,indent=2);out.write("\n")
    else: print(json.dumps(result,indent=2))
