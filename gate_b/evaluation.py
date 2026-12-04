"""Append physical attempts and estimate stratified, seed-paired Gate B intervals."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np

from gate_h16.receipt import canonical_reason

from .reward import TERMINAL_BONUS

ROOT=Path(__file__).resolve().parents[1]
STATIC=("B1","B2","B3","B4","B4-2")
TRAINED=("B5","B5-BC","M1","M2","M2-no-steer","M2-no-mask","M2-no-warmup","M1-no-residual")
METHODS=STATIC+TRAINED
WHEELS=("fl","fr","rl","rr")
MEASURES=("capped_elapsed_s","success","successful_elapsed_s","min_clearance_m","tracking_excess_s",
          *(f"tracking_excess_{w}_s" for w in WHEELS),"max_reference_jump_deg","max_actual_jump_deg",
          "max_raw_request_jump_deg","raw_pair_fraction","four_wheel_contact_fraction","mode_changes",
          "extra_stops","shield_interventions","public_guard_holds","public_caution_ticks",
          "collision","off_wing","timeout","handover_fsm_fault","early_finish","p5_protected_abort")
PROPORTIONS={"success","collision","off_wing","timeout","handover_fsm_fault","early_finish","p5_protected_abort"}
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
    if canonical_reason(row["reason"]) not in TERMINAL_BONUS:
        raise ValueError("unrecognized physical outcome")
    for k in (*[x for x in MEASURES[3:] if x!="max_raw_request_jump_deg" and x not in PROPORTIONS],
              "elapsed_s","raw_comparable_intervals","control_intervals"):
        v=row[k]
        if not isinstance(v,(int,float)) or not math.isfinite(v) or (k!="min_clearance_m" and v<0):
            raise ValueError(f"invalid measured {k}")
    if row["elapsed_s"]<=0 or row["tracking_excess_s"]>row["elapsed_s"]+1e-6:
        raise ValueError("invalid physical time")
    for w in WHEELS:
        if row[f"tracking_excess_{w}_s"]>row["tracking_excess_s"]+1e-6:
            raise ValueError("per-wheel tracking duration exceeds any-wheel duration")
    if (not 0<=row["four_wheel_contact_fraction"]<=1 or not 0<=row["raw_pair_fraction"]<=1
            or row["control_intervals"]<=0 or row["raw_comparable_intervals"]>row["control_intervals"]
            or not math.isclose(row["raw_pair_fraction"],row["raw_comparable_intervals"]/row["control_intervals"])):
        raise ValueError("invalid physical coverage")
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
    ok=row["reason"]=="success"
    return (row["elapsed_s"] if ok else limit,ok,row["elapsed_s"] if ok else np.nan,
            *(row[n] if row[n] is not None else np.nan for n in MEASURES[3:] if n not in PROPORTIONS),
            *(canonical_reason(row["reason"])==n for n in ("collision","off_wing","timeout","handover_fsm_fault","early_finish")),
            row.get("p5_exit_result")=="protected_abort")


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
    protections={}
    raw_coverage={}
    for j,m in enumerate(METHODS):
        these=[r for k,r in records.items() if k[0]==m]
        outcomes[m]={reason:sum(canonical_reason(r["reason"])==reason for r in these) for reason in TERMINAL_BONUS}
        protections[m]=dict(Counter(r.get("p5_exit_result","not_started") for r in these))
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

    names=list(METHODS)+[a+" minus "+b for a,b in COMPARISONS]
    contrast_pairs=np.asarray([(METHODS.index(a),METHODS.index(b)) for a,b in COMPARISONS])
    def aggregate(sample,reference=False):
        # Each column is one method/metric. Only successful times and measured raw
        # jumps can be absent. rliable trims exactly floor(N/4) from either end.
        # Deterministic methods have exactly one fitted replicate. Exclude the
        # broadcasts, which otherwise change integer trimming for conditional IQMs.
        unique=sample.copy()
        unique[1:,:,:,:len(STATIC),:]=np.nan
        v=unique.reshape((-1,len(METHODS),len(MEASURES)))
        if reference:
            out=np.full(v.shape[1:],np.nan)
            for m in range(len(METHODS)):
                for n,metric in enumerate(MEASURES):
                    values=v[:,m,n];values=values[np.isfinite(values)]
                    if len(values):out[m,n]=np.mean(values) if metric in PROPORTIONS else metrics.aggregate_iqm(values)
        else:
            ordered=np.sort(v,axis=0)
            count=np.isfinite(ordered).sum(axis=0)
            trim=count//4
            rank=np.arange(len(ordered))[:,None,None]
            central=(rank>=trim)&(rank<count-trim)
            with np.errstate(invalid="ignore",divide="ignore"):
                out=np.where(central,ordered,0.).sum(axis=0)/(count-2*trim)
            for metric in PROPORTIONS:
                j=MEASURES.index(metric)
                out[:,j]=np.nanmean(v[:,:,j],axis=0)
        return np.concatenate([out,out[contrast_pairs[:,0]]-out[contrast_pairs[:,1]]])
    scope={"pooled":(slice(None),slice(None))}
    for ai,angle in enumerate(angles):
        scope[f"route_{angle}"]=(slice(None),slice(ai,ai+1))
        for layout in sorted({case["layout"] for case in cases}):
            ids=np.flatnonzero([c["layout"]==layout for c in cases])
            scope[f"route_{angle}_{layout}"]=(ids,slice(ai,ai+1))
    point=aggregate(tensor,True)
    np.testing.assert_allclose(point,aggregate(tensor),rtol=1e-12,atol=1e-12,equal_nan=True)
    reps=cfg["paired_resamples"]
    draw=np.random.default_rng(cfg["bootstrap_seed"])
    groups=[np.asarray([i for i,e in enumerate(cases) if e["layout"]==g]) for g in sorted({e["layout"] for e in cases})]
    subgroup_points={key:aggregate(tensor[:,cas,ang],True) for key,(cas,ang) in scope.items() if key!="pooled"}
    boot=np.empty((reps,*point.shape))
    subs={key:np.empty_like(boot) for key in subgroup_points}
    for r in range(reps):
        fit=draw.integers(0,len(train),len(train))
        selected=np.arange(len(cases))
        for ids in groups:
            selected[ids]=draw.choice(ids,size=len(ids),replace=True)
        resampled=tensor[fit[:,None],selected[None,:]]
        boot[r]=aggregate(resampled)
        for key,(case,angle) in scope.items():
            if key!="pooled":
                subs[key][r]=aggregate(resampled[:,case,angle])
    def summarize(point,boot,names_of_metrics):
        estimates={}
        for i,name in enumerate(names):
            estimates[name]={}
            for j,metric in enumerate(names_of_metrics):
                values=boot[:,i,j]
                finite=values[np.isfinite(values)]
                estimates[name][metric]=dict(point=float(point[i,j]) if np.isfinite(point[i,j]) else None,
                    ci95=np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else None,defined_resamples=len(finite))
        return estimates
    estimates=summarize(point,boot,MEASURES)
    strata={}
    for key,values in subgroup_points.items():
        strata[key]=summarize(values,subs[key],MEASURES)
    result.update(physical_outcomes=outcomes,p5_protection=protections,raw_request_jump=raw_coverage,repeat_count=reps,
                  bootstrap_seed=cfg["bootstrap_seed"],estimates=estimates,stratified_estimates=strata,
                  estimators="rliable IQM for continuous measures; all outcome rates are proportions. Conditional time and raw-jump intervals disclose their finite resamples.",
                  seed_resampling="fit seeds and within-layout case seeds resampled independently; indices shared across both angles and all methods")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger",type=Path)
    p.add_argument("--protocol",type=Path,default=ROOT/"evidence/tournament/protocol.json")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.protocol.read_text())
    records=[json.loads(l) for l in args.ledger.read_text().splitlines() if l.strip()]
    data=evaluate(records,cfg,artifact_root=args.ledger.resolve().parent)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data["coverage"]))
    return 0 if data["coverage"]["complete"] else 2


if __name__=="__main__":
    raise SystemExit(main())
