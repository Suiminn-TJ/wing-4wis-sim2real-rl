"""Offline parity, bounded search, deployment and recovery contracts; explicitly synthetic probes."""
import argparse
import ast
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import numpy as np
import yaml

from .collect import RELEASE, ROW, digest, episode_file, retrieve, seal, start_meta
from .fit import bundle, qa_prior, save_json
from .fsm import Hysteresis, goal
from .model import FEATURES, PRIORS, ROOT, estimate_time, one_option, option, project, reference, wrap
from .policy import RUNTIME, load_policy, residual_input


def fixture(directory):
    directory.mkdir(parents=True,exist_ok=False)
    t=directory/"timing.json"
    save_json(t,dict(features=list(FEATURES),coefficients=PRIORS.tolist(),probe=True))
    rng=np.random.default_rng(510)
    nn={"handoff_count":np.array(1,dtype=np.int32),"handoff_v0":np.array(0.,dtype=np.float32)}
    for prefix,n in (("value",100),("residual",70)):
        nn[prefix+"_w0"]=rng.normal(0,.005,(32,n)).astype("f")
        nn[prefix+"_b0"]=np.zeros(32,"f")
        nn[prefix+"_w1"]=rng.normal(0,.005,(1,32)).astype("f")
        nn[prefix+"_b1"]=np.zeros(1,"f")
    weights=directory/"networks.npz"
    np.savez(weights,**nn)
    for method,folder in (("B3","b3"),("B4","b4"),("B4-2","b4-depth2"),
                          ("M1","m1"),("M1-no-residual","m1-no-residual")):
        static=method.startswith("B")
        bundle(directory/folder,method,None if static else 7321,None if method=="B3" else t,
               None if static else weights,probe=True)


def example():
    x=np.zeros(100,np.float32)
    x[:4]=(-.9,.9,.9,-.9)
    x[4:8]=1.-np.abs(x[:4])
    x[16]=x[19]=x[31]=x[32]=x[51]=1.
    x[28:30]=(.30,.07);x[43:51]=.3
    return x


def parity():
    # Extract only the existing public primitive body. No ROS/scorer import.
    from gate_h16.units import H16Units
    plant=ast.parse((ROOT/"gate_b/plant.py").read_text())
    fn=next(v for v in plant.body if isinstance(v,ast.FunctionDef) and v.name=="primitives")
    tree=ast.Module(body=[fn],type_ignores=[])
    from gate_b.onboard_pose import capture_geometry, primitive_velocity
    from gate_b.onboard_pose import marker_in_capture_band
    ns=dict(math=math,primitive_velocity=primitive_velocity,capture_geometry=capture_geometry,
            marker_in_capture_band=marker_in_capture_band,
            MODE=(1,2,3,4,4,5,None),HIGH_GEAR=2,wrap=wrap,
            limit=lambda x,limit:max(-limit,min(limit,x)))
    exec(compile(tree,"public-primitives","exec"),ns)
    path=ROOT/"vendor/h16/chassis_tools/h16/input.py"
    spec=importlib.util.spec_from_file_location("test_planner_h16_input",path)
    inputs=importlib.util.module_from_spec(spec);spec.loader.exec_module(inputs)
    units=H16Units.from_config(yaml.safe_load((ROOT/"vendor/chassis_sdk/config/chassis.rk3588.yaml").read_text()),inputs)
    rng=np.random.default_rng(12389)
    max_err=0.
    for _ in range(32):
        x=example()
        x[27]=rng.integers(2);x[28:30]=rng.uniform(-.3,.3,2);x[34:38]=rng.uniform(-.3,.3,4)
        angle=rng.uniform(-math.pi,math.pi)
        x[30:32]=x[38:40]=(math.sin(angle),math.cos(angle))
        dx,dy,yaw=goal(x)
        source=dict(phase=int(x[27]),p1=(dx,dy,yaw,bool(x[32]>.5),0.),
                    lookahead=(dx,dy,float(x[36])*8,float(x[37])*8),heading_rad=yaw,mode=5,pivot=(0,0))
        for a in range(7):
            pivot=(1,-1) if a in (3,4) else (0,0)
            expected=units.reference(ns["primitives"](a,source,pivot,units))
            max_err=max(max_err,max(abs(v-w) for v,w in zip(expected,reference(x,a,pivot))))
    assert max_err<1e-9,max_err
    return max_err


def forward_progress(policy):
    x=example()
    x[28:30]=(.10,0.)  # 0.60 m ingress, marked heading already aligned
    x[43:51]=0.          # ordinary motion uses the publicly capped entry command
    m=np.array((True,True,True,False,False,True,False))
    distances=[float(x[28])*6]
    for _ in range(3):
        a=policy.act(x,m)
        q=option(x,a)
        x,m=project(x,m,q,estimate_time(q,policy.coefficients))
        gx,gy,_=goal(x)
        distances.append(math.hypot(gx,gy))
    if distances[-1]>=distances[0]-.025:
        raise AssertionError(("short option loop in achievable straight entry", distances))
    return distances


def angle_limits():
    from itertools import product
    from ..native import allocate
    from ..observations import ANGLE_LIMIT
    extremes=(-1.,1.,np.nextafter(np.float32(-1.),np.float32(0.)),np.nextafter(np.float32(1.),np.float32(0.)))
    tested=0
    x=example()
    # Check both representations at the stops: ±100° in double and the float32
    # immediately-inside/exact endpoint. Each wheel can have a different sign.
    rounded=float(np.float32(ANGLE_LIMIT))
    assert rounded>ANGLE_LIMIT
    try:allocate((.08,0.,0.,0.,0.),(rounded,)*4)
    except ValueError: pass
    else:raise AssertionError("negative control did not catch naive float32 physical angle")
    for vector in product(extremes,repeat=4):
        x[:4]=vector
        raw=x[:4].astype(np.float64)*ANGLE_LIMIT
        assert np.all(np.abs(raw)<=ANGLE_LIMIT)
        for a in range(7):
            q=option(x,a)
            assert np.all(np.abs(q.targets)<=ANGLE_LIMIT)
            tested+=1
    return dict(independent_layouts=len(extremes)**4,options_checked=tested,limit_rad=ANGLE_LIMIT,
                naive_float32_rad=rounded,naive_outside_rejected=True,normalized_endpoints_accepted=True)


def recovery(tmp):
    out=tmp/"recovery"
    engine=out/"engines"/"unit"
    engine.mkdir(parents=True)
    att=engine/"physics-attestation.json"
    att.write_text('{"validated":true}')
    attempt=out/"attempt"
    attempt.mkdir()
    identity=dict(kind="b4",seed=381001,episode=0,transition_schema=2,generation=["test",2],engine="engines/unit",
                  attestation="engines/unit/physics-attestation.json",attestation_sha256=digest(att),wall_start=0.)
    start_meta(attempt,identity)
    e=engine/"terminal-2.json"
    e.write_text(json.dumps(dict(generation=["test",2],seed=381001,start_s=2.,terminal_s=2.3,outcome="timeout")))
    x=example();m=np.ones(7,bool)
    rows=np.array([(x,x,m,5,.10,0.,False,False,0.),(x,x,m,0,.20,0.,True,False,0.)],dtype=ROW)
    spool=attempt/"transitions.bin"
    rows[:1].tofile(spool)
    try:seal(out,episode_file(out,0),attempt)
    except RuntimeError as exc:assert "incomplete public data" in str(exc)
    else:raise AssertionError("sealed physical terminal with missing transition discarded")
    rows.tofile(spool)
    assert seal(out,episode_file(out,0),attempt)
    meta,payload=retrieve(episode_file(out,0))
    assert meta["native_sha256"]==digest(e) and meta["reason"]=="timeout" and "reward" not in payload
    # The same durable layout preserves both *true* quantities for M1's
    # gauge transform. B4 has no reward and cannot enter this branch.
    second=out/"attempt-m1"
    second.mkdir()
    m1=dict(identity,kind="m1",episode=1)
    start_meta(second,m1)
    training=rows.copy()
    training["r"]=[1.2,-20.3]
    training["shaping"]=[1.3,-.1]
    training.tofile(second/"transitions.bin")
    assert seal(out,episode_file(out,1),second)
    _,payload=retrieve(episode_file(out,1))
    assert np.allclose(payload["reward"]-payload["shaping"],[-.1,-20.2])


def formal_evidence(file):
    manifest=json.loads(file.read_text())
    fit=file.parent.parent/"fit.json"
    record=json.loads(fit.read_text())
    if (manifest["method"]!="B4" or manifest.get("probe") is not False or
            record["model_sha256"]["b4"]!=digest(file) or len(record["episodes"])!=12
            or record["release_sha256"]!=digest(RELEASE)):
        raise ValueError("expected the registered twelve-episode formal B4")
    frozen=RELEASE.parent
    builds=json.loads((frozen/"final-build.json").read_text())["binary_sha256"]
    vendor={name:checksum for checksum,name in (s.split() for s in (frozen/"vendor-SHA256SUMS").read_text().splitlines())}
    if (manifest["runtime"][RUNTIME[0]]!=builds[RUNTIME[0]] or manifest["runtime"][RUNTIME[1]]!=vendor[RUNTIME[1]]):
        raise ValueError("model does not use the signed H16 binary and geometry")
    return dict(model_sha256=digest(file),fit_sha256=digest(fit),registered_release_sha256=digest(RELEASE),
                source_sha256=manifest["public_source"],runtime_sha256=manifest["runtime"],
                payload_sha256=manifest["files"],physical_groups=record["groups"],
                designs=[dict(seed=e["seed"],episode=e["episode"],reason=e["reason"],trace_sha256=e["native_sha256"])
                         for e in record["episodes"]])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe",type=Path)
    ap.add_argument("--out",type=Path,help="new JSON evidence file")
    ap.add_argument("--manifest",type=Path,help="also check a fitted three-step B4 on the public ingress contract")
    args=ap.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        probes=args.probe if args.probe else tmp/"probe"
        fixture(probes)
        x=example()
        m=np.asarray([True,True,False,False,False,True,False])
        results={}
        for file in sorted(probes.glob("*/model.json")):
            data=json.loads(file.read_text())
            p=load_policy(file);p.reset()
            a=p.act(x,m)
            assert m[a]
            restricted=np.zeros(7,bool);restricted[2]=True
            assert p.act(x,restricted)==2
            results[data["method"]]=a
        rr=parity()
        bounds=angle_limits()
        travel=forward_progress(load_policy(args.manifest or probes/"b4"/"model.json"))
        q=one_option(x,5,(0,0)); assert q.physical[3]==0
        moving=x.copy();moving[19]=0.;moving[8:12]=.1;moving[20]=1.
        q=option(moving,0);assert q.physical[4]>.24 and q.physical[3]==.2
        hold=option(moving,6)
        held,_=project(moving,m,hold,estimate_time(hold,PRIORS))
        assert held[19] and held[20] and option(held,0).physical[3]==.2
        y,m1=project(moving,m,q,estimate_time(q,PRIORS))
        assert np.all(y[52:84]==x[68:100]) and np.sum(y[92:99])==1 and y[99]>0
        assert x[51]>y[51] and not (m1[3:5]&~m[3:5]).any()
        assert len(residual_input(x,0))==70
        recovery(tmp)
        _,qa=qa_prior()
        report=dict(synthetic_model_actions=results,command_parity_max_abs=rr,
                    checked_native_runtime=True,recovery=True,angle_limits=bounds,
                    predicted_entry_distances_m=travel,qa_sha256=qa["sha256"],
                    formal_b4=formal_evidence(args.manifest) if args.manifest else None)
        if args.out:
            args.out.parent.mkdir(parents=True,exist_ok=True)
            save_json(args.out,report)
        print(json.dumps(report))
    return 0


if __name__=="__main__":
    main()
