"""Hierarchical paired target statistics. Scenarios and training initializations are the sampling units."""
import argparse
import csv
import json
from pathlib import Path
import warnings

import numpy as np
from rliable import metrics

from .gazebo_campaign import cases
from .gazebo_eval import PROTOCOL, STATIC
from .protocol import OUT, PROFILES, RUN

RATE = ("success","timeout","early_finish","collision","off_wing","h16_fault","centered_and_released")
MEASURES = (*RATE,"capped_elapsed_s","successful_elapsed_s","true_p5_mm","min_clearance_m",
            "tracking_excess_s",*(f"tracking_excess_{w}_s" for w in ("fl","fr","rl","rr")),
            "max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg","raw_pair_fraction",
            "mode_changes","extra_stops","four_wheel_contact_fraction")
CONTRASTS = (("M1","B4"),("M1","B5"),("M1","M1-no-residual"),("M2","B4"),("M2","B5"),
             ("M2","M2-no-steer"),("M2","M1"),("B5","B5-archived"))


def read_rows(root, protocol):
    data = {}
    for file in root.glob("*/*/attempts/*/attempt-*/sim2sim.json"):
        row = json.loads(file.read_text())
        key = (row["method"],row["train_seed"],row["seed"],row["condition"])
        if key in data:
            raise ValueError(f"duplicated sealed trial {key}")
        data[key] = row
    required = set(cases(protocol))
    if set(data) != required:
        raise ValueError(f"{len(set(data)&required)}/{len(required)} registered trials sealed, {len(set(data)-required)} unregistered")
    return data


def vector(r):
    out = []
    for field in MEASURES:
        if field == "success":
            score = r["reason"] == "success"
        elif field == "centered_and_released":
            score = r["p5_exit_result"] == field
        elif field in RATE:
            score = field == r["reason"]
        else:
            score = r[field]
        out.append(np.nan if score is None else score)
    return out


def fast_iqm(values):
    # Shape [bootstrap, pooled observations, ...]. Equal-tail trimming skips missing measurements.
    ordered = np.sort(values, axis=1)
    count = np.isfinite(ordered).sum(axis=1)
    cut = count // 4
    rank = np.arange(values.shape[1]).reshape((1,-1)+(1,)*(values.ndim-2))
    keep = (rank >= cut[:,None]) & (rank < (count-cut)[:,None])
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(keep,ordered,0.).sum(axis=1) / (count-2*cut)
        result[...,:len(RATE)] = np.mean(values[...,:len(RATE)],axis=1)
    return result


def draw_indices(rng, scenes, fits, n):
    sampled = np.tile(np.arange(len(scenes)), (n,1))
    cells = sorted({(s["angle"],s["layout"]) for s in scenes})
    for angle, layout in cells:
        ids = [i for i,s in enumerate(scenes) if (s["angle"],s["layout"]) == (angle,layout)]
        sampled[:,ids] = rng.choice(ids,size=(n,len(ids)),replace=True)
    return sampled, rng.integers(0,fits,size=(n,fits))


def aggregates(tensor, sampled_scenes, sampled_fits):
    # Each method has one or three fitted policies. Fixed controllers are never tripled.
    batch = len(sampled_scenes)
    fit = sampled_fits if tensor.shape[0] > 1 else np.zeros((batch,1),int)
    values = tensor[fit[:,:,None], sampled_scenes[:,None,:]]
    return fast_iqm(values.reshape(batch,-1,*tensor.shape[2:]))


def rliable_point(tensor, group):
    v = tensor[:,group].reshape(-1,*tensor.shape[2:])
    out = np.full(v.shape[1:],np.nan)
    for f in range(v.shape[1]):
        for j in range(v.shape[2]):
            col = v[:,f,j]
            valid = col[np.isfinite(col)]
            if len(valid):
                out[f,j] = np.mean(valid) if MEASURES[j] in RATE else metrics.aggregate_iqm(valid)
    return out


def ci_rows(point, samples, fields, prefix):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo,hi = np.nanpercentile(samples,[2.5,97.5],axis=0)
    result = []
    for i, field in enumerate(fields):
        for j, measure in enumerate(MEASURES):
            vals = [float(x[i,j]) if np.isfinite(x[i,j]) else None for x in (point,lo,hi)]
            result.append(dict(**prefix, condition=field, metric=measure, estimate=vals[0], low95=vals[1], high95=vals[2],
                               finite_resamples=int(np.isfinite(samples[:,i,j]).sum())))
    return result


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def summarize(root, output):
    p = json.loads(PROTOCOL.read_text())
    data = read_rows(root,p)
    scenes = p["scenarios"]
    fields = list(PROFILES)
    fits = p["fits"]
    methods = p["methods"]
    arrays = {}
    for method in methods:
        ids = [None] if method in STATIC or method=="B5-archived" else fits
        arrays[method] = np.asarray([[[vector(data[(method,i,s["seed"],f)]) for f in fields] for s in scenes] for i in ids],float)
    bs, bf = draw_indices(np.random.default_rng(p["bootstrap_seed"]),scenes,len(fits),p["bootstrap"])
    groups = {"overall":list(range(len(scenes)))}
    for a in sorted({s["angle"] for s in scenes}):
        subset = [i for i,s in enumerate(scenes) if s["angle"] == a]
        groups[f"route{a}"] = subset
        for layout in ("parallel","diagonal"):
            groups[f"route{a}_{layout}"] = [i for i in subset if scenes[i]["layout"] == layout]
    intervals = []
    for scope, group in groups.items():
        point, boots = {}, {}
        for method in methods:
            a = arrays[method]
            point[method] = rliable_point(a,group)
            explicit = np.arange(a.shape[0])[None]
            check = aggregates(a,np.asarray(group)[None],explicit)[0]
            np.testing.assert_allclose(check,point[method],rtol=1e-12,atol=1e-12,equal_nan=True)
            boots[method] = np.concatenate([aggregates(a,bs[start:start+96,group],bf[start:start+96])
                                             for start in range(0,len(bs),96)])
            intervals.extend(ci_rows(point[method],boots[method],fields,dict(scope=scope, statistic="method",method=method,reference=None)))
            intervals.extend(ci_rows(point[method][1:]-point[method][0],boots[method][:,1:]-boots[method][:,0:1],
                                     fields[1:],dict(scope=scope,statistic="minus_nominal",method=method,reference="nominal")))
        for m,b in CONTRASTS:
            intervals.extend(ci_rows(point[m]-point[b],boots[m]-boots[b],fields,
                                     dict(scope=scope,statistic="method_difference",method=m,reference=b)))
    output.mkdir(parents=True,exist_ok=True)
    rows = list(data.values())
    write_csv(output/"per-scenario.csv",rows)
    (output/"per-scenario.json").write_text(json.dumps(rows,allow_nan=False,indent=2)+"\n")
    write_csv(output/"iqm-paired-ci.csv",intervals)
    return intervals


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", default=RUN/"gazebo-target", type=Path)
    p.add_argument("--out", default=OUT/"target", type=Path)
    args = p.parse_args()
    summarize(args.run_root,args.out)
