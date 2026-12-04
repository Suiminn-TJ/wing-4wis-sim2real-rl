"""Publish and verify deterministic deployment bundles, independent of physics and held-out rows."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from gate_b.evaluation import METHODS,ROOT,STATIC

ABI="public100-mask7"
HISTORY_ABI="public148-mask7"
PLANNERS={"B3","B4","B4-2","M1","M1-no-residual"}
PROTOCOL=ROOT/"evidence/tournament/protocol.json"
PROFILE=ROOT/"evidence/tournament/physics-manifest.json"
SELECTION=ROOT/"evidence/tournament/selection-protocol.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def beneath(base,relative):
    r=Path(relative)
    if r.is_absolute() or ".." in r.parts or not r.parts:
        raise ValueError("payload paths must stay in the bundle")
    target=(base/r).resolve(strict=True)
    target.relative_to(base.resolve())
    return target


def locate(bundles,method,train):
    return Path(bundles)/method/("static" if train is None else str(train))/"manifest.json"


def policy_kind(method):
    if method in ("B1","B2"):return "fixed"
    if method in PLANNERS:return "planning"
    return "onnx"


def verify(manifest,method,train,*,allow_probe=False):
    spec=json.loads(manifest.read_bytes())
    if spec.get("abi") not in ((ABI,HISTORY_ABI) if method=="M2" else (ABI,)):
        raise ValueError(f"invalid public ABI: {manifest}")
    mandatory=dict(method=method,train_seed=train,kind=policy_kind(method),protocol_sha256=sha(PROTOCOL),
                   profile_sha256=sha(PROFILE))
    if any(spec.get(k)!=v for k,v in mandatory.items()):raise ValueError(f"bundle identity differs: {manifest}")
    payload=spec["files"]
    if spec["kind"]=="fixed":
        if payload or spec["entry"] is not None:raise ValueError("fixed controller cannot carry weights")
    elif spec["entry"] not in payload:
        raise ValueError("missing entry from deployment files")
    for path,h in payload.items():
        if sha(beneath(manifest.parent,path))!=h:raise ValueError(f"deployment payload changed: {path}")
    if spec["kind"]=="planning":
        model=json.loads(beneath(manifest.parent,spec["entry"]).read_bytes())
        if (model.get("probe") or model.get("fixture")) and not allow_probe:
            raise ValueError("a diagnostic probe is not a tournament model")
        if (model["method"]!=method or model["train_seed"]!=train or model["abi"]!=ABI
                or any(payload.get(path)!=h for path,h in model["files"].items())):
            raise ValueError("planner payload metadata differs from release")
    return spec


def publish(bundles,method,train,model=None,*,allow_probe=False,registered_seeds=None,abi=ABI):
    seeds=json.loads(PROTOCOL.read_bytes())["training"]["seeds"] if registered_seeds is None else registered_seeds
    if method not in METHODS or (method in STATIC)!=(train is None) or train is not None and train not in seeds:
        raise ValueError("invalid published method/training seed")
    target=locate(bundles,method,train)
    target.parent.parent.mkdir(parents=True,exist_ok=True)
    kind=policy_kind(method)
    with TemporaryDirectory(dir=target.parent.parent,prefix=".bundle-") as d:
        folder=Path(d)/"payload"
        folder.mkdir()
        files={}
        entry=None
        if kind!="fixed":
            model=Path(model).resolve(strict=True)
            entry="model.json" if kind=="planning" else "actor.onnx"
            shutil.copyfile(model,folder/entry)
            files[entry]=sha(model)
            if kind=="planning":
                meta=json.loads(model.read_bytes())
                for name,h in meta["files"].items():
                    src=beneath(model.parent,name)
                    if sha(src)!=h:raise ValueError(f"invalid source hash {name}")
                    dst=folder/name
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(src,dst)
                    files[name]=h
        spec=dict(abi=abi,method=method,train_seed=train,kind=kind,entry=entry,files=files,
                  protocol_sha256=sha(PROTOCOL),profile_sha256=sha(PROFILE))
        staged=folder/"manifest.json"
        staged.write_text(json.dumps(spec,indent=2,sort_keys=True)+"\n")
        verify(staged,method,train,allow_probe=allow_probe)
        if target.exists():
            if target.read_bytes()!=staged.read_bytes():raise FileExistsError(f"frozen bundle already exists: {target}")
            verify(target,method,train,allow_probe=allow_probe)
        else:
            folder.rename(target.parent)
    return target


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundles",required=True,type=Path);p.add_argument("--method",required=True,choices=METHODS)
    p.add_argument("--train-seed",type=int);p.add_argument("--model",type=Path)
    args=p.parse_args()
    print(publish(args.bundles,args.method,args.train_seed,args.model))
