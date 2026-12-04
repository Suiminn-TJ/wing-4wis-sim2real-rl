"""Compare signed policies on the preregistered four-route physical cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path

from gate_b.route_runner import route_config
from gate_b.tournament_eval.bundle import locate, sha
from wing_mj.protocol import OUT


def measure(jobs):
    from pytest import MonkeyPatch
    from tests.test_four_conditions import run_four_condition

    results=[]
    for task in jobs:
        method,engine,condition,model,fit,run,profile,slot,seed=task
        base=run/"B2" if method=="B2" else run
        existing=list((base/engine/condition).glob("*/result.json"))
        if existing:
            receipt,=existing
            result=json.loads(receipt.read_bytes())
            key=(seed,engine,condition,method,profile["fast_envelope"])
            saved=tuple(result[k] for k in ("seed","engine","condition","method","fast_envelope"))
            soft=profile["fast_envelope"] and profile.get("soft_switch",True)
            repo=Path(__file__).resolve().parents[1]
            sources=result.get("source_sha256",{})
            if (saved!=key or soft!=result["soft_switch"] or not sources or
                    any(sha(repo/name)!=digest for name,digest in sources.items()) or
                    result.get("manifest_sha256")!=sha(model) or not result.get("wheel_feedback")):
                raise ValueError(f"existing physical receipt differs from its assignment: {receipt}")
        else:
            with MonkeyPatch.context() as patch:
                patch.setenv("WING_SMOKE_ROOT",str(run))
                release=(model,fit) if model is not None else None
                receipt=run_four_condition(method,engine,condition,patch,release=release,
                                           allow_failures=True,slot_override=slot,seed=seed,inference_timing=True,**profile)
            result=json.loads(receipt.read_bytes())
        results.append(dict(receipt=str(receipt),**result))
        print(engine,condition,method,result["reason"],result["elapsed_s"],flush=True)
    return results


def evaluate(args):
    config=route_config()
    profile=config["profiles"][args.profile]
    args.output.mkdir(parents=True,exist_ok=False)
    cases=[]
    for method in args.method:
        static = method in {"B2","B3","B4"}
        fit=None if static else args.fit
        path=(locate(OUT.parent/"milestone3-final/bundles",method,fit) if static else
              locate(args.bundles or OUT/"fast-bundles",method,fit))
        cases.append((method,path,fit))
    if args.parallel_conditions:
        partitions=[(engine,(field,),slot) for slot,field in enumerate(config["smoke"]["conditions"])
                    for engine in ("mujoco","gazebo")]
    else:
        partitions=(("mujoco",("nominal","friction","steer","extreme"),None),
                    ("gazebo",("nominal","friction"),args.gazebo_slots[0]),
                    ("gazebo",("steer","extreme"),args.gazebo_slots[1]))
    groups=[]
    for engine,fields,slot in partitions:
        if args.engine and engine not in args.engine:
            continue
        group=[(m,engine,field,path,fit,args.output/str(seed)/m,profile,slot,seed) for seed in args.seed for m,path,fit in cases
               for field in fields if not args.condition or field in args.condition]
        if group:
            groups.append(group)
    with ProcessPoolExecutor(len(groups),mp_context=get_context("spawn")) as pool:
        results=[case for group in pool.map(measure,groups) for case in group]
    (args.output/"cohort.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


def closure(args):
    config=route_config()
    profiles=config["profiles"]
    fit=args.fit
    original=OUT/"fast-bundles"
    archived=OUT.parent/"milestone3-final/bundles"
    bundle=args.bundles
    anchor=config["smoke"]["seed"]
    inputs=[(m,m,locate(archived if m in ("B2","B3","B4") else original,m,
                        None if m in ("B2","B3","B4") else fit),
             None if m in ("B2","B3","B4") else fit,"fast",args.seed)
            for m in ("B2","B3","B4","B5")]
    inputs.append(("M1","M1",locate(bundle,"M1",fit),fit,"fast",args.seed))
    if anchor in args.seed:
        inputs.extend([(tag,method,locate(path,method,fit),fit,profile,[anchor])
                       for tag,method,path,profile in (
                           ("M1-old-hard","M1",original,"fast_hard_switch"),
                           ("M1-old-soft","M1",original,"fast"),
                           ("M1-no-residual","M1-no-residual",bundle,"fast"))])
    args.output.mkdir(parents=True,exist_ok=args.resume)
    engines=args.engine or ("gazebo","mujoco")
    groups=[[(method,engine,condition,path,train,args.output/str(seed)/tag,profiles[profile],slot,seed)
             for tag,method,path,train,profile,seeds in inputs for seed in seeds]
            for slot,condition in enumerate(config["smoke"]["conditions"]) for engine in engines]
    with ProcessPoolExecutor(len(groups),mp_context=get_context("spawn")) as pool:
        rows=[case for group in pool.map(measure,groups) for case in group]
    (args.output/"cohort.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


def compare(args):
    cfg=route_config()
    fit=args.fit
    target=locate(args.fast_bundles,"M1",fit)
    inputs=[("fast-fitted","M1",target,fit,cfg["profiles"]["fast"])]
    for method in ("M1","B2","B3","B4","B5"):
        static=method in ("B2","B3","B4")
        bundles=OUT.parent/"milestone3-final/bundles" if static else OUT/"fast-bundles"
        seed=None if static else fit
        inputs.append(("frozen-"+method,method,locate(bundles,method,seed),seed,cfg["profiles"]["frozen"]))
    args.output.mkdir(parents=True,exist_ok=False)
    groups=[]
    for slot,condition in enumerate(cfg["smoke"]["conditions"]):
        for engine in ("gazebo","mujoco"):
            groups.append([(m,engine,condition,path,fit_seed,args.output/label,profile,slot,cfg["smoke"]["seed"])
                           for label,m,path,fit_seed,profile in inputs])
    rows=[]
    with ProcessPoolExecutor(len(groups),mp_context=get_context("spawn")) as pool:
        for work in as_completed([pool.submit(measure,group) for group in groups]):
            rows.extend(work.result())
    refs={(r["engine"],r["condition"]):r for r in rows if r["method"]=="M1" and not r["fast_envelope"]}
    fast=[r for r in rows if r["fast_envelope"]]
    ratios=[]
    for case in fast:
        base=refs[case["engine"],case["condition"]]
        elapsed=case["elapsed_s"] if case["reason"]=="success" else case["timeout_s"]
        baseline=base["elapsed_s"] if base["reason"]=="success" else base["timeout_s"]
        ratios.append(dict(engine=case["engine"],condition=case["condition"],speedup=baseline/elapsed,
                           paired_finishes=case["reason"]==base["reason"]=="success"))
    result=dict(rows=rows,paired=ratios,complete=len(rows)==len(inputs)*8,
                safe_fast=all(r["observed_hits"]==0 and r["min_clearance_m"]>=.05 and
                              r["reason"] not in ("off_wing","collision","exam_interrupted") for r in fast),
                qualified_fast=sum(r["reason"]=="success" for r in fast))
    (args.output/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile",choices=("frozen","fast","fast_hard_switch"))
    cli.add_argument("--method",choices=("B2","B3","B4","B5","M1","M1-no-residual","M2"),nargs="+")
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--bundles",type=Path)
    cli.add_argument("--seed",type=int,nargs="+",default=[route_config()["smoke"]["seed"]])
    cli.add_argument("--fit",type=int,default=386761)
    cli.add_argument("--condition",choices=("nominal","friction","steer","extreme"),nargs="+")
    cli.add_argument("--engine",choices=("mujoco","gazebo"),nargs="+")
    cli.add_argument("--gazebo-slots",type=int,choices=range(5),nargs=2,default=(2,3))
    cli.add_argument("--parallel-conditions",action="store_true",help="use four independent Gazebo domains")
    cli.add_argument("--resume",action="store_true",help="reuse verified completed receipts in a closure cohort")
    cli.add_argument("--closure",action="store_true",help="evaluate the matched fast roster and the anchor-seed M1 ablations")
    cli.add_argument("--fast-bundles",type=Path,help="run the full comparison using this fitted M1 release")
    options=cli.parse_args()
    if len(set(options.gazebo_slots))!=2:
        cli.error("Gazebo slots must be distinct")
    if options.resume and not options.closure:
        cli.error("--resume requires --closure")
    if options.closure:
        if not options.bundles or len(set(options.seed))!=len(options.seed):
            cli.error("closure requires fitted M1 --bundles and unique seeds")
        closure(options)
    elif options.fast_bundles:
        compare(options)
    elif options.method and options.profile:
        evaluate(options)
    else:
        cli.error("supply --fast-bundles or both --profile and --method")
