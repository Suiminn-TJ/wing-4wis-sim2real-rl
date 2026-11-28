"""Choose deployable artifacts using the six preassigned -30 degree validation episodes."""
import json
from pathlib import Path

from .evaluation import METHODS, STATIC
from .tournament import PROJECT, PROTOCOL, RELEASE, immutable_json, digest_file
from .tournament_eval.bundle import locate, publish, verify

BUNDLES={"B3":"b3","B4":"b4","B4-2":"b4-depth2","M1":"m1","M1-no-residual":"m1-no-residual"}
VARIANTS={"M2":"primary","M2-no-steer":"no-steering","M2-no-mask":"no-mask","M2-no-warmup":"no-warmstart"}


def candidates(root,method,seed):
    if method in ("B1","B2"):return {"final":None}
    if method in BUNDLES:
        parent=(root/"planning-models" if method in STATIC else root/"m1-models"/str(seed))
        fit=json.loads((parent/"fit.json").read_text())
        model=parent/BUNDLES[method]/"model.json"
        if fit["release_sha256"]!=digest_file(RELEASE) or fit["model_sha256"][BUNDLES[method]]!=digest_file(model):
            raise ValueError(f"planner differs from its calibrated artifact for {method}/{seed}")
        return {"final":model}
    group="b5" if method.startswith("B5") else "m2"
    variant=VARIANTS.get(method,"primary")
    parent=root/"learning"/group/variant/str(seed)
    meta=json.loads((parent/"training.json").read_text())
    if (meta["seed"]!=seed or meta["angle"]!=-30 or meta["variant"]!=variant or meta["source"]!="gazebo"
            or meta["registration_sha256"]!=digest_file(parent/"registration.json")
            or meta["ledger_sha256"]!=digest_file(parent/"episodes.jsonl")):
        raise ValueError(f"unexpected training provenance for {method}/{seed}")
    names=({"final":"bc"} if method=="B5-BC" else
           {"final":"dagger","earlier":"dagger-round-3"} if method=="B5" else
           {"final":"m2","earlier":"m2-750"})
    result={}
    for label,name in names.items():
        art=meta["artifacts"][name]
        path=parent/(name+".onnx")
        if art["onnx"]!=path.name or digest_file(path)!=art["onnx_sha256"]:
            raise ValueError(f"candidate {name} differs from its published training weights")
        result[label]=path
    return result


def outputs(root,training_seeds):
    for method in METHODS:
        for seed in [None] if method in STATIC else training_seeds:
            yield method,seed,candidates(root,method,seed)


def prepare(root,seeds):
    for method,seed,options in outputs(root,seeds):
        for label,source in options.items():
            publish(root/"candidates"/label,method,seed,source)


def selection_scores(ledger_path, method, seed):
    cases=json.loads((PROJECT/"evidence/tournament/selection-protocol.json").read_text())["cases"]
    expected={(case["seed"],case["layout"]) for case in cases}
    rows={}
    with ledger_path.open() as stream:
        for line in stream:
            row=json.loads(line)
            if row["method"]!=method or row["train_seed"]!=seed or row["reason"]=="infrastructure_error":continue
            key=(row["seed"],row["layout"])
            if key in rows or key not in expected or row["route_angle"]!=-30:
                raise ValueError("invalid validation episode allocation")
            rows[key]=row
    if rows.keys()!=expected:raise ValueError(f"validation incomplete {method}/{seed}")
    return dict(success=sum(r["reason"]=="success" for r in rows.values()),
                collision_fall=sum(r["reason"] in ("collision","off_wing") for r in rows.values()),
                capped_mean_s=sum(r["elapsed_s"] if r["reason"]=="success" else 135. for r in rows.values())/len(rows))


def choose(root,seeds):
    decisions=[]
    frozen=[]
    for method,seed,options in outputs(root,seeds):
        scores={k:selection_scores(root/"selection"/k/"ledger.jsonl",method,seed) for k in options}
        best=min(options,key=lambda k:(-scores[k]["success"],scores[k]["collision_fall"],scores[k]["capped_mean_s"],k!="final"))
        source=options[best]
        candidate=locate(root/"candidates"/best,method,seed)
        candidate_spec=verify(candidate,method,seed)
        if source and digest_file(source)!=candidate_spec["files"][candidate_spec["entry"]]:
            raise ValueError("model changed after validation")
        manifest=publish(root/"bundles",method,seed,source)
        decisions.append(dict(method=method,train_seed=seed,scores=scores,selected=best))
        frozen.append(dict(method=method,train_seed=seed,path=str(manifest.relative_to(root)),sha256=digest_file(manifest)))
    if len(frozen)!=45:raise RuntimeError("expected five static and forty trained deployment bundles")
    immutable_json(root/"selection-results.json",decisions)
    immutable_json(root/"model-freeze.json",dict(release_sha256=digest_file(RELEASE),
                   protocol_sha256=digest_file(PROTOCOL),selection_sha256=digest_file(root/"selection-results.json"),
                   holdout_open=True,bundles=frozen))


def verify_freeze(root):
    freeze=json.loads((root/"model-freeze.json").read_text())
    required={(method,seed) for method in METHODS for seed in ([None] if method in STATIC else json.loads(PROTOCOL.read_text())["training"]["seeds"])}
    observed=set()
    if not freeze["holdout_open"] or freeze["release_sha256"]!=digest_file(RELEASE) or freeze["protocol_sha256"]!=digest_file(PROTOCOL):
        raise ValueError("invalid held-out release")
    if freeze["selection_sha256"]!=digest_file(root/"selection-results.json"):
        raise ValueError("validation changed after freeze")
    for row in freeze["bundles"]:
        path=locate(root/"bundles",row["method"],row["train_seed"])
        if path!=root/row["path"] or digest_file(path)!=row["sha256"]:raise ValueError("frozen bundle changed")
        verify(path,row["method"],row["train_seed"])
        observed.add((row["method"],row["train_seed"]))
    if observed!=required or len(freeze["bundles"])!=len(required):raise ValueError("incomplete selected models")
