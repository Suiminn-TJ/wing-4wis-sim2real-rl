"""Append physical attempts and estimate stratified, seed-paired Gate B intervals."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np

from .reward import TERMINAL_BONUS

ROOT=Path(__file__).resolve().parents[1]
STATIC=("B1","B2","B3","B4","B4-2")
TRAINED=("B5","B5-BC","M1","M2","M2-no-steer","M2-no-mask","M2-no-warmup","M1-no-residual")
METHODS=STATIC+TRAINED
MEASURES=("capped_elapsed_s","success","min_clearance_m","tracking_excess_s","max_reference_jump_deg",
          "max_actual_jump_deg","mode_changes","extra_stops","shield_interventions")
COMPARISONS=(("M1","B1"),("M1","B2"),("M1","B3"),("M1","B4"),("M1","B5"),("M1","M2"),
             ("M2","B4"),("M2","B5"),("B4","B4-2"),("B5","B5-BC"),
             ("M1","M1-no-residual"),("M2","M2-no-steer"),("M2","M2-no-mask"),("M2","M2-no-warmup"))


def identity(row):
    return row["method"],row["train_seed"],row["route_angle"],row["layout"],row["seed"]


def validate(row):
    method,train,angle,layout,_=identity(row)
    if (method not in METHODS or (method in STATIC)!=(train is None)
            or angle not in (-30,-40) or layout not in ("parallel","diagonal")):
        raise ValueError("unknown method or incompatible seed, route, layout")
    if row.get("source")!="gazebo" or not row.get("trace"):
        raise ValueError("formal ledger requires a Gazebo source and relative evidence path")
    artifact=Path(row["trace"])
    if artifact.is_absolute() or ".." in artifact.parts:
        raise ValueError("artifact path must remain under the worktree")
    if row["reason"]=="infrastructure_error":
        if not row.get("error"):
            raise ValueError("infrastructure failures require a diagnostic")
        return
    if row["reason"] not in TERMINAL_BONUS:
        raise ValueError("unrecognized physical outcome")
    for k in (*MEASURES[2:],"elapsed_s","raw_comparable_intervals"):
        v=row[k]
        if not isinstance(v,(int,float)) or not math.isfinite(v) or (k!="min_clearance_m" and v<0):
            raise ValueError(f"invalid measured {k}")
    if row["elapsed_s"]<=0 or row["tracking_excess_s"]>row["elapsed_s"]+1e-6:
        raise ValueError("invalid physical time")
    raw=row["max_raw_request_jump_deg"]
    if (row["raw_comparable_intervals"]==0)!=(raw is None):
        raise ValueError("raw steering jump must match actual comparable-pair coverage")
    if raw is not None and (not math.isfinite(raw) or raw<0):
        raise ValueError("invalid raw request jump")


def append_attempt(path, row):
    """Concurrent workers append to one ledger; only failed infrastructure can be retried."""
    validate(row)
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+",encoding="utf8") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        attempts=0
        for line in f:
            previous=json.loads(line)
            if identity(previous)==identity(row):
                if previous["reason"]!="infrastructure_error":
                    raise ValueError("this physical outcome was already recorded")
                attempts+=1
        f.seek(0,os.SEEK_END)
        f.write(json.dumps({**row,"attempt":attempts+1},allow_nan=False,separators=(",",":"))+"\n")
        f.flush()
        os.fsync(f.fileno())


def expected(protocol):
    t=protocol["training"]
    return {(m,s,a,e["layout"],e["seed"]) for m in METHODS for a in t["routes"] for e in t["held_out"]
            for s in ([None] if m in STATIC else t["seeds"])}


def metric_values(row, limit):
    return (row["elapsed_s"] if row["reason"]=="success" else limit, row["reason"]=="success",
            *(row[n] for n in MEASURES[2:]))


def coverage(rows, protocol, *, artifact_root=None):
    targets=expected(protocol)
    records={}
    errors=Counter()
    for row in rows:
        validate(row)
        key=identity(row)
        if key not in targets:
            raise ValueError(f"extra evaluation condition {key}")
        if artifact_root is not None and not (artifact_root/row["trace"]).is_file():
            raise ValueError(f"missing physical trace {row['trace']}")
        if key in records:
            raise ValueError(f"attempt recorded after physical outcome {key}")
        if row["reason"]=="infrastructure_error":
            errors[row["method"]]+=1
            continue
        if row["elapsed_s"]>protocol["smdp"]["full_deadline_s"]+1e-6:
            raise ValueError("episode overshot the frozen time limit")
        if row["reason"]=="timeout" and abs(row["elapsed_s"]-protocol["smdp"]["full_deadline_s"])>1e-6:
            raise ValueError("early cutoff coded as timeout")
        records[key]=row
    expected_by_method=Counter(k[0] for k in targets)
    seen=Counter(k[0] for k in records)
    return records,{"planned":len(targets),"physical":len(records),"missing":len(targets)-len(records),
                    "complete":len(targets)==len(records),"infra_attempts":dict(errors),
                    "per_method":{m:{"planned":expected_by_method[m],"recorded":seen[m]} for m in METHODS}}


def evaluate(rows,protocol,*,artifact_root=None):
    from rliable import metrics
    from rliable.library import StratifiedBootstrap
    records,counts=coverage(rows,protocol,artifact_root=artifact_root)
    result={"coverage":counts}
    if not counts["complete"]:
        return result
    cfg=protocol["training"]
    train=cfg["seeds"]
    cases=cfg["held_out"]
    angles=cfg["routes"]
    cap=protocol["smdp"]["full_deadline_s"]
    tensor=np.empty((len(train),len(cases),len(angles),len(METHODS),len(MEASURES)))
    outcomes={}
    raw_coverage={}
    for j,m in enumerate(METHODS):
        these=[r for k,r in records.items() if k[0]==m]
        outcomes[m]=dict(Counter(r["reason"] for r in these))
        raw=[r["max_raw_request_jump_deg"] for r in these if r["raw_comparable_intervals"]>0]
        raw_coverage[m]={"episodes_with_measured_pairs":len(raw),
                         "total_comparable_intervals":sum(r["raw_comparable_intervals"] for r in these),
                         "absolute_peak_measured_deg":max(raw,default=None),
                         "iqm_measured_deg":float(metrics.aggregate_iqm(raw)) if raw else None}
        for i,s in enumerate(train):
            for k,e in enumerate(cases):
                for l,angle in enumerate(angles):
                    key=(m,None if m in STATIC else s,angle,e["layout"],e["seed"])
                    tensor[i,k,l,j]=metric_values(records[key],cap)

    class PairedBootstrap(StratifiedBootstrap):
        """Resample fit seeds and held-out seeds independently; share indices across methods/routes."""
        def __init__(self, values):
            self.draw=np.random.default_rng(cfg["bootstrap_seed"])
            super().__init__(values)
            layouts=np.array([c["layout"] for c in cases])
            self.groups=[np.flatnonzero(layouts==g) for g in sorted(set(layouts))]
        def update_indices(self):
            fit=self.draw.integers(0,len(train),len(train))
            case=np.arange(len(cases))
            for ids in self.groups:
                case[ids]=self.draw.choice(ids,size=len(ids),replace=True)
            return np.ix_(fit,case,np.arange(len(angles)),np.arange(len(METHODS)),np.arange(len(MEASURES)))

    # Compute IQMs over training replicate × held-out geometry for each method.
    # Stable baselines without fitted parameters are broadcast only within this estimator;
    # actual attempt counts stay physical and are never multiplied.
    def aggregate(x):
        point=np.empty((len(METHODS),len(MEASURES)))
        for m in range(len(METHODS)):
            for z,n in enumerate(MEASURES):
                sample=x[:,:,:,m,z]
                point[m,z]=np.mean(sample) if n=="success" else metrics.aggregate_iqm(sample)
        differences=np.stack([point[METHODS.index(a)]-point[METHODS.index(b)] for a,b in COMPARISONS])
        return np.concatenate((point,differences)).ravel()

    estimate=aggregate(tensor)
    bs=PairedBootstrap(tensor)
    ci=bs.conf_int(aggregate,reps=cfg["paired_resamples"],size=.95,method="percentile")
    names=list(METHODS)+[a+" minus "+b for a,b in COMPARISONS]
    result.update({"physical_outcomes":outcomes,"raw_request_jump":raw_coverage,
                   "repeat_count":cfg["paired_resamples"],"bootstrap_seed":cfg["bootstrap_seed"],
                   "estimators":"Success is a proportion. Other reported cells are IQMs; paired contrasts use the difference of IQMs or proportions.",
                   "seed_resampling":"independent fit and within-layout test-seed draws; shared over both route angles and all methods",
                   "estimates":{}})
    for i,k in enumerate(names):
        result["estimates"][k]={}
        for j,metric in enumerate(MEASURES):
            off=i*len(MEASURES)+j
            result["estimates"][k][metric]={"point":float(estimate[off]),"ci95":ci[:,off].tolist()}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger",type=Path)
    p.add_argument("--protocol",type=Path,default=ROOT/"evidence/gate-b/protocol.json")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.protocol.read_text())
    records=[json.loads(l) for l in args.ledger.read_text().splitlines() if l.strip()]
    data=evaluate(records,cfg,artifact_root=ROOT)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data["coverage"]))
    return 0 if data["coverage"]["complete"] else 2


if __name__=="__main__":
    raise SystemExit(main())
