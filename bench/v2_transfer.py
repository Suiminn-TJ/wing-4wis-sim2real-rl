"""Independent two-engine transfer of the produced policy, with a matched frozen control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import statistics

from gate_b.tournament_eval.bundle import locate, publish, sha
from wing_mj.protocol import OUT


def exercise(group):
    from pytest import MonkeyPatch
    from tests.test_four_conditions import run_four_condition

    results=[]
    for method,engine,condition,manifest,fit,area in group:
        with MonkeyPatch.context() as patch:
            patch.setenv("WING_SMOKE_ROOT", str(area))
            path=run_four_condition(method,engine,condition,patch,release=(manifest,fit),allow_failures=True)
        row=json.loads(path.read_bytes())
        row["receipt"]=str(path.relative_to(area.parent))
        results.append(row)
    return results


def evaluate(args):
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    baseline=locate(OUT/"fast-bundles","M2",args.seed)
    curriculum=args.curriculum.resolve()
    last=json.loads((curriculum/"native.json").read_bytes())["artifacts"]
    actor=curriculum/last["onnx"]
    if sha(actor)!=last["onnx_sha256"]:
        raise ValueError("the final vector/native checkpoint changed")
    candidate=publish(root/"bundles","M2",args.seed,actor,registered_seeds=[args.seed])
    labels={"archived":baseline,"candidate":candidate}
    groups=[]
    for engine,conditions in (("mujoco",("nominal","friction","steer","extreme")),
                              ("gazebo",("nominal","friction")),("gazebo",("steer","extreme"))):
        groups.append([("M2",engine,condition,path,args.seed,root/label)
                       for condition in conditions for label,path in labels.items()])
    with ProcessPoolExecutor(3,mp_context=get_context("spawn")) as pool:
        rows=[r for items in pool.map(exercise,groups) for r in items]
    results={}
    for label,path in labels.items():
        results[label]=[r for r in rows if r["manifest_sha256"]==sha(path)]
    comparisons={}
    for engine in ("mujoco","gazebo"):
        stats={}
        for label, list_rows in results.items():
            cases=[r for r in list_rows if r["engine"]==engine]
            if len(cases)!=4:
                raise ValueError("incomplete matched transfer cohort")
            times=sorted(r["elapsed_s"] if r["reason"]=="success" else 135. for r in cases)
            stats[label]=dict(successes=sum(r["reason"]=="success" for r in cases),
                              iqm_s=statistics.mean(times[1:3]),
                              min_clearance_m=min(r["min_clearance_m"] for r in cases),
                              safe=all(r["observed_hits"]==0 and r["min_clearance_m"]>=.05 and
                                       r["reason"] not in ("off_wing","collision","exam_interrupted") for r in cases))
        before,after=stats["archived"],stats["candidate"]
        comparisons[engine]=dict(**stats,passed=after["safe"] and after["successes"]>=before["successes"]
                                 and after["iqm_s"]<=before["iqm_s"])
    result=dict(passed=all(x["passed"] for x in comparisons.values()), comparisons=comparisons,routes=results)
    (root/"transfer.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result["passed"]


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--curriculum",type=Path,required=True)
    cli.add_argument("--seed",type=int,default=386761)
    raise SystemExit(0 if evaluate(cli.parse_args()) else 1)
