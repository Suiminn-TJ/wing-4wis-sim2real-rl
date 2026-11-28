"""Use temporary public test policies and historical native traces. Never starts Gazebo or scores a held-out seed."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from gate_b.evaluation import METHODS,STATIC
from gate_b.verify_native import verify_window
from .bundle import PLANNERS,PROTOCOL,ROOT,publish,sha
from .deployment import TournamentActor,abi_negatives
from .native import clearance
from .run import conditions,dump,finalize,lines


def planner_fixture(root,method,seed):
    from gate_b.planning.model import FEATURES
    from gate_b.planning.policy import RUNTIME
    root.mkdir()
    files={}
    if method!="B3":
        timing=root/"timing.json"
        dump(timing,dict(features=list(FEATURES),coefficients=[1.]*len(FEATURES)))
        files[timing.name]=sha(timing)
    if method.startswith("M1"):
        weights=root/"networks.npz"
        params={}
        for prefix,n in (("value",100),("residual",70)):
            for name,shape in (("w0",(32,n)),("b0",(32,)),("w1",(1,32)),("b1",(1,))):
                params[prefix+"_"+name]=np.zeros(shape,dtype=np.float32)
        np.savez(weights,**params);files[weights.name]=sha(weights)
    model=root/"model.json"
    dump(model,dict(method=method,train_seed=seed,abi="public100-mask7",runtime={p:sha(ROOT/p) for p in RUNTIME},
                    files=files,fixture="offline deployment isolation check"))
    return model


def checks():
    cfg=json.loads(PROTOCOL.read_bytes())
    held=conditions("heldout",cfg);selection=conditions("selection",cfg)
    assert len(held)==2880 and len(selection)==270 and {c["seed"] for c in selection}.isdisjoint(c["seed"] for c in held)
    assert all(c["route_angle"]==-30 for c in selection)
    selected=[c for c in selection if c["method"]=="M2" and c["train_seed"]==7321]
    assert len(selected)==6 and sum(c["layout"]=="parallel" for c in selected)==3
    evidence={}
    with TemporaryDirectory(prefix="wing-offline-deployment-") as tmp:
        root=Path(tmp);test_file=root/"private-native-score.json"
        test_file.write_text("offline scorer sentinel\n")
        x=np.zeros(100,dtype=np.float32);x[12]=1.;x[19]=1.;x[28:30]=(.1,.15);x[43:51]=.2;x[51]=1.
        for m in METHODS:
            train=None if m in STATIC else 7321
            model=(planner_fixture(root/m,m,train) if m in PLANNERS else None if m in ("B1","B2")
                   else ROOT/"evidence/gate-b/learning/contract-actor.onnx")
            path=publish(root/"bundles",m,train,model,allow_probe=True)
            if m in PLANNERS:
                from .bundle import verify
                try:verify(path,m,train)
                except ValueError:pass
                else:raise AssertionError("probe accepted for formal publication")
            with TournamentActor(path,m,train,audit_path=test_file,allow_probe=True) as actor:
                denied=abi_negatives(actor)
                reply=actor.request({"public":x.tolist(),"masks":[True]*7})
                assert 0<=reply["action"]<7 and not reply["private_path_visible"] and test_file.is_file()
                leaf=reply["planner_leaf"]
                if m in ("B4","B4-2","M1","M1-no-residual"):
                    assert leaf["calls"]>0 and leaf["attempted_private_read"] and not leaf["private_read_succeeded"]
                evidence[m]=dict(abi=denied,leaf=leaf,read_only=actor.ready["read_only"],
                                 private_path_hidden=not reply["private_path_visible"],action=reply["action"])
    archive=ROOT/"evidence/tournament/upstream-5d324254/business-three-final"
    saved=json.loads((archive/"summary.json").read_bytes())
    first=saved["initial_resets"][0];term=saved["warmup_hard_limit"]["finals"][0][0]
    proof=verify_window(archive,0,first,term)
    exact=clearance(archive,proof,-30)
    assert proof["counted_steps"]==round(term["elapsed_s"]*1000) and exact["edge_samples"]>0
    # Replay an existing six-second signed diagnostic to check accounting recovery. The
    # join reconstructs the original actions only; this temporary row never enters a trial ledger.
    with TemporaryDirectory(prefix="wing-accounting-replay-") as tmp:
        run=Path(tmp)/"attempts"/"source-episode"/"attempt-replay"
        run.mkdir(parents=True)
        engine=next(archive.glob("engine-0-*/terminal-"+str(first["generation"][1])+".json")).parent
        (run/engine.name).mkdir()
        for name in ("terminal-"+str(first["generation"][1])+".json","contacts.csv.gz","physics-attestation.json","reset-audit.jsonl"):
            os.symlink(engine/name,run/engine.name/name)
        source=json.loads((engine/("terminal-"+str(first["generation"][1])+".json")).read_bytes())
        dump(run/"initial.json",first);dump(run/"deployment.json",{"identity":{"manifest_sha256":"offline fixture only"}})
        subset=[r for r in lines(archive/"transitions.jsonl") if r["slot"]==0 and r["phase"]=="hard_limit"]
        with (run/"decisions.jsonl").open("w") as out:
            for i,r in enumerate(subset):
                print(json.dumps(dict(op="request",requested=r["action"],executing=r["action"])),file=out)
                if i!=len(subset)-1:print(json.dumps(dict(op="transition",reason=r["reason"])),file=out)
        c=dict(method="B1",train_seed=None,route_angle=-30,layout=source["options"]["layout"],seed=source["seed"])
        try:finalize(run,c,0)
        except RuntimeError as err:assert "hard physical deadline" in str(err)
        else:raise AssertionError("6 s diagnostic could have entered the formal 135 s matrix")
        restored=finalize(run,c,0,deadline_s=6.)
        assert restored["decisions"]==len(subset) and restored["physics_steps"]==6000 and restored["reason"]=="timeout"
        assert not Path(restored["trace"]).is_absolute() and (Path(tmp)/restored["trace"]).is_file()
    return dict(restored_archived_terminal_without_resimulation=True,scope="Offline temporary test fixtures; no trained model or formal scene evaluated. Existing pre-release native trace replay only.",
                public_only=evidence,heldout_plan=len(held),selection_plan=len(selection),slot_zero_archive=proof,
                replay_clearance=exact)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path);args=p.parse_args()
    data=checks();dump(args.out,data)
    print(f"{len(data['public_only'])} isolated fixture policies, {data['slot_zero_archive']['counted_steps']} historical native steps")
