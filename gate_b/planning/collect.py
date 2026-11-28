"""Collect full-route Gazebo episodes. Start one independent invocation per assigned slot."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
import signal
from uuid import uuid4
from pathlib import Path
import tempfile
import time
import numpy as np

from .fsm import Hysteresis

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT/"evidence/tournament/upstream-5d324254/release.json"
PROTOCOL = ROOT/"evidence/tournament/protocol.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def specification(kind, seed, focus=None):
    protocol=(focus if focus is not None else json.loads(PROTOCOL.read_text()))["training"]
    if kind == "b4":
        if seed is not None or focus is not None:
            raise ValueError("B4 uses the registered common development seeds")
        return 12, 381001
    if kind != "m1" or seed not in protocol["seeds"]:
        raise ValueError("invalid registered M1 training seed")
    base=focus["m1_scene_base"] if focus is not None else 1000000
    return protocol["m1_episodes"],base+1000*protocol["seeds"].index(seed)


def focused_inputs(root,expert,kind,seed,data,output=None):
    if root is None:
        return None,{}
    from gate_b.learning.focus_protocol import bound,location
    root=location(root)
    if kind!="m1" or expert is None:
        raise ValueError("focused collection and fitting require the registered M1 expert")
    protocol,release=bound(root)
    if (expert.resolve(strict=True)!=Path(release["model"]) or data.resolve()!=root/"m1-data"/str(seed)
            or output is not None and output.resolve()!=root/"m1-models"/str(seed)):
        raise ValueError("focused teacher, dataset or output differs from the registered campaign")
    return protocol,dict(focus_protocol_sha256=digest(root/"focus-protocol.json"),
                         focus_teacher_release_sha256=digest(root/"teacher-release.json"))


def episode_file(root, eid):
    return Path(root)/"episodes"/f"{eid:04d}.npz"


def retrieve(path, expected=None):
    with np.load(path, allow_pickle=False) as data:
        meta=json.loads(str(data["meta"]))
        rows={k:data[k] for k in data.files if k!="meta"}
    count=len(rows["action"])
    expected_fields={"actor","mask","action","tau","done","last_actor"}
    if meta["kind"]=="m1":
        expected_fields.update(("reward","shaping"))
    if (set(rows)!=expected_fields or count<1 or rows["actor"].shape!=(count,100)
            or rows["last_actor"].shape!=(100,) or rows["mask"].shape!=(count,7)
            or rows["action"].shape!=(count,) or rows["tau"].shape!=(count,)
            or rows["done"].shape!=(count,) or not rows["done"][-1] or rows["done"][:-1].any()
            or meta["kind"]=="m1" and (rows["reward"].shape!=(count,) or rows["shaping"].shape!=(count,))
            or not all(np.isfinite(v).all() for v in rows.values())
            or np.any(rows["tau"]<=0) or np.any(rows["action"]<0) or np.any(rows["action"]>6)
            or rows["mask"].dtype!=np.bool_ or rows["done"].dtype!=np.bool_
            or not np.all(rows["mask"][np.arange(count),rows["action"]])
            or abs(rows["tau"].sum()-meta["sim_s"])>1e-5):
        raise ValueError(f"invalid sealed episode: {path}")
    if expected and any(meta.get(k)!=v for k,v in expected.items()):
        raise ValueError(f"episode provenance mismatch: {path}")
    attestation=Path(path).parent.parent/meta["attestation"]
    if not attestation.is_file() or digest(attestation)!=meta["attestation_sha256"]:
        raise ValueError(f"physics attestation missing/changed: {path}")
    return meta, rows


def record(path, meta, rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        name=Path(tmp.name)
    try:
        with name.open("wb") as f:
            np.savez_compressed(f, meta=json.dumps(meta), **rows)
            f.flush()
            os.fsync(f.fileno())
        os.link(name,path)  # publish once; a concurrent collector cannot overwrite it
    finally:
        name.unlink(missing_ok=True)


OLD_ROW=np.dtype([("actor","<f4",(100,)),("next","<f4",(100,)),("mask","?",(7,)),
              ("a","i1"),("tau","<f8"),("r","<f8"),("done","?"),("teacher","?")])
ROW=np.dtype(OLD_ROW.descr+[("shaping","<f8")])


def append_audit(out,event):
    with (out/"attempts.jsonl").open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        stream.write(json.dumps(event,allow_nan=False)+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def start_meta(attempt,meta):
    with (attempt/"reset.json").open("x") as f:
        json.dump(meta,f,allow_nan=False)
        f.flush();os.fsync(f.fileno())


def seal(out,path,attempt):
    """Recover a business terminal after worker death, without another reset."""
    meta=json.loads((attempt/"reset.json").read_text())
    epoch=meta["generation"]
    native=out/meta["engine"]/f"terminal-{int(epoch[1])}.json"
    if not native.exists():
        return False
    # Only identity and outcome enter a separate accounting ledger. The training
    # timer uses public observations, elapsed time, and the terminal bit.
    native_header=json.loads(native.read_text())
    if native_header["generation"]!=epoch or native_header["seed"]!=meta["seed"]:
        raise RuntimeError("native terminal identity mismatch")
    log=attempt/"transitions.bin"
    size=log.stat().st_size if log.exists() else 0
    schema=ROW if meta.get("transition_schema")==2 else OLD_ROW
    if meta["kind"]=="m1" and schema==OLD_ROW:
        raise RuntimeError("old M1 data lacks the physical PBRS term for the base-value target")
    disk=np.fromfile(log,dtype=schema,count=size//schema.itemsize) if size else []
    outcome=dict(native_trace=str(native.relative_to(out)), native_sha256=digest(native),
                 reason=native_header["outcome"], generation=epoch)
    if not len(disk) or size%schema.itemsize or not disk["done"][-1] or disk["done"][:-1].any():
        append_audit(out,dict(state="sealed_terminal_missing_public_transition",attempt=attempt.name,
                     episode=meta["episode"],**outcome))
        raise RuntimeError(f"preserved sealed native terminal; incomplete public data: {attempt}")
    if not np.array_equal(disk["next"][:-1],disk["actor"][1:]):
        raise ValueError("public transition sequence is discontinuous")
    total=disk["tau"].sum()
    if abs(total-(native_header["terminal_s"]-native_header["start_s"]))>1.e-6:
        raise RuntimeError("terminal physical clock and public samples disagree")
    rows=dict(actor=disk["actor"],mask=disk["mask"],action=disk["a"],tau=disk["tau"],
              done=disk["done"],last_actor=disk["next"][-1])
    if meta["kind"]=="m1":
        rows["reward"]=disk["r"]
        rows["shaping"]=disk["shaping"]
    meta.update(sim_s=float(total),expert_calls=int(disk["teacher"].sum()),
                wall_s=max(0.,log.stat().st_mtime-meta["wall_start"]),**outcome)
    record(path,meta,rows)
    append_audit(out,dict(state="sealed",attempt=attempt.name,episode=meta["episode"],
                     artifact=str(path.relative_to(out)),sha256=digest(path),steps=len(disk),**outcome))
    log.unlink()
    print(json.dumps(dict(episode=meta["episode"],steps=len(disk),sim_s=total,
                          actions=np.bincount(disk["a"],minlength=7).tolist())),flush=True)
    return True


def physical_episode(env,out,path,attempt,identity,teacher):
    eid,seed,layout=identity["episode"],identity["seed"],identity["layout"]
    start=time.time()
    obs,_=env.reset(seed=seed,options={"layout":layout})
    engine=Path(env.driver.out)
    att=engine/"physics-attestation.json"
    if json.loads(att.read_text()).get("validated") is not True:
        raise RuntimeError("physical worker reset lacks rubber-tire attestation")
    meta=dict(**identity,transition_schema=2,wall_start=start,slot=env.driver.slot,generation=env.driver.episode["generation"],
              engine=str(engine.relative_to(out)),attestation=str(att.relative_to(out)),
              attestation_sha256=digest(att),physical_source="Gazebo GateBEnv full route")
    start_meta(attempt,meta)
    append_audit(out,dict(state="reset_ready",attempt=attempt.name,**meta))
    fsm=Hysteresis()
    rng=np.random.default_rng(seed)
    counts=np.zeros(7,dtype=int)
    with (attempt/"transitions.bin").open("xb",buffering=0) as spool:
        while True:
            x=obs["actor"].copy()
            m=env.action_masks().copy()
            explore=rng.random()<(.30 if teacher is None else .12)
            if explore:
                legal=np.flatnonzero(m)
                weights=1./np.sqrt(1.+counts[legal])
                action=int(rng.choice(legal,p=weights/weights.sum()))
            else:
                action=teacher(x,m) if teacher else fsm.act(x,m)
            counts[action]+=1
            obs,r,end,trunc,info=env.step(action)
            if trunc or info["executed_action"]!=action:
                raise RuntimeError("unexpected truncation or shield rewrite")
            row=np.array((x,obs["actor"],m,action,info["tau_s"],r if teacher else 0.,end,
                          teacher is not None and not explore,
                          info["reward_terms"]["shaping"] if teacher is not None else 0.),dtype=ROW)
            if spool.write(row.tobytes())!=ROW.itemsize:
                raise IOError("incomplete public transition write")
            if end:
                os.fsync(spool.fileno())
                break
    if not seal(out,path,attempt):
        raise RuntimeError("public terminal arrived without a sealed native trace")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=("b4","m1"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int)
    p.add_argument("--expert",type=Path)
    p.add_argument("--slots",type=int,default=3,choices=(1,2,3))
    p.add_argument("--slot",type=int,required=True,choices=(0,1,2))
    p.add_argument("--focus-root",type=Path)
    a=p.parse_args()
    focus,extra=focused_inputs(a.focus_root,a.expert,a.kind,a.seed,a.out)
    n,base=specification(a.kind,a.seed,focus)
    if a.slot>=a.slots or (a.kind=="m1")!=(a.expert is not None):
        p.error("slot must be assigned; M1 requires exactly one frozen B4 expert")
    admission=json.loads(RELEASE.read_text())
    if not all(admission.get(k) is True for k in ("physical_pass","p0_pass","formal_training_released")):
        raise RuntimeError("joint release missing")
    model_hash=digest(a.expert) if a.expert else None
    collector_hash=digest(Path(__file__))
    teacher=None
    if a.expert:
        if json.loads(a.expert.read_text()).get("probe") is True:
            raise ValueError("synthetic QA experts cannot collect training trajectories")
        from . import load_expert
        teacher=load_expert(a.expert)
    out=a.out.resolve()
    (out/"episodes").mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        # Lock a physical slot even when two dataset paths were accidentally scheduled.
        lock=stack.enter_context((Path.home()/".cache"/f"wing-planning-slot-{a.slot}.lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        env=None
        for eid in range(a.slot,n,a.slots):
            path=episode_file(out,eid)
            seed=base+eid
            layout=("parallel","diagonal")[(eid+eid//4)%2]
            identity=dict(kind=a.kind, train_seed=a.seed, episode=eid, seed=seed, angle=-30,
                          layout=layout, expert_sha256=model_hash, release_sha256=digest(RELEASE),**extra)
            if path.exists():
                retrieve(path,identity)
                continue
            attempts=out/"attempts"/f"{eid:04d}"
            attempts.mkdir(parents=True,exist_ok=True)
            recovered=False
            for previous in sorted(attempts.iterdir()):
                if not (previous/"reset.json").is_file():
                    continue
                prior=json.loads((previous/"reset.json").read_text())
                if any(prior.get(k)!=v for k,v in identity.items()):
                    raise ValueError("attempt has incompatible seed, release, layout or expert")
                if seal(out,path,previous):
                    recovered=True
                    break
            if recovered:
                continue
            if focus is not None:
                from gate_b.learning.focus_protocol import bound
                bound(a.focus_root)
            attempt=attempts/uuid4().hex
            attempt.mkdir()
            append_audit(out,dict(state="started",attempt=attempt.name,slot=a.slot,wall=time.time(),**identity))
            try:
                if env is None:
                    from gate_b.worker import make_env
                    env=make_env(slot=a.slot,angle=-30,training=False,run_root=out/"engines")
                    stack.callback(env.close)
                physical_episode(env,out,path,attempt,{**identity,"collector_sha256":collector_hash},teacher)
            except BaseException as exc:
                state="interrupted" if isinstance(exc,(KeyboardInterrupt,SystemExit)) else "infrastructure_error"
                append_audit(out,dict(state=state,attempt=attempt.name,episode=eid,slot=a.slot,
                                      error=repr(exc),wall=time.time()))
                raise



if __name__=="__main__":
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,terminate)
    main()
