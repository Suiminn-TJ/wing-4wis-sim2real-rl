"""Continue completed source-domain fits under the registered convergence extension."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import math
import multiprocessing
from pathlib import Path
import tempfile

import numpy as np

from .collect import digest, write_json
from .protocol import FIT_SEEDS, OUT, RUN, TEACHER, seed_for, validation_cases
from .train import (held_gate, load_checkpoint, rank, read, run, source_parts, tasks,
                    validate, verify_artifacts)


def scores(point, method):
    if method == "M1":
        return [point["variants"][v] for v in ("m1", "m1-no-residual")]
    return [point if method == "B5" else point["validation"]]


def plateau(points, method, spec):
    rule = spec["plateau"]
    count = rule["checkpoints"]
    threshold = rule["eligible_minimum"][method]
    window = sorted((p for p in points if p["episodes"] >= threshold), key=lambda p: p["episodes"])[-count:]
    if len(window) < count:
        return False
    if any(b["episodes"] - a["episodes"] != spec["increment"] for a,b in zip(window,window[1:])):
        raise ValueError("convergence window has a missing registered checkpoint")
    for series in zip(*(scores(p, method) for p in window), strict=True):
        counts = [s["success"] for s in series]
        times = [s["capped_iqm_s"] for s in series]
        if (max(counts)-min(counts)>rule["maximum_success_span"] or
                max(times)-min(times)>rule["maximum_capped_iqm_span_s"]+1e-9):
            return False
        for left,right in zip(series,series[1:]):
            flips = sum((x=="success") != (y=="success")
                        for x,y in zip(left["terminal"],right["terminal"],strict=True))
            if flips > rule["maximum_adjacent_flips"]:
                return False
    return True


def selected_checkpoint(points, method):
    eligible = (p for p in points if p["episodes"] >= 500)
    return max(eligible, key=lambda p: (*rank(scores(p,method)[0]), -p["episodes"]))


def verify_validation(folder, score, model):
    """Pair outcomes by the registered seed identity before calculating flips or ranking."""
    from scipy.stats import trim_mean
    expected = validation_cases()
    model_hash = digest(model)
    rows = [read(folder/"episodes"/f"{i:05d}"/"episode.json") for i in range(len(expected))]
    for i,(r,case) in enumerate(zip(rows,expected,strict=True)):
        job = r["assignment"]
        if (job["case"]!=case or job["id"]!=i or job["mode"]!="validate"
                or job["policy_sha256"]!=model_hash or r["expert_calls"]!=0
                or r["success"]!=(r["reason"]=="success")
                or r["trajectory_sha256"]!=digest(folder/"episodes"/f"{i:05d}"/"trajectory.npz")):
            raise ValueError(f"unpaired source-validation receipt in {folder} at {i}")
    capped = [r["elapsed_s"] if r["success"] else 135. for r in rows]
    if (score["n"]!=len(rows) or score["success"]!=sum(r["success"] for r in rows)
            or score["terminal"]!=[r["reason"] for r in rows]
            or score["elapsed_s"]!=[r["elapsed_s"] for r in rows]
            or not math.isclose(score["capped_iqm_s"], float(trim_mean(capped,.25)), abs_tol=1e-8)):
        raise ValueError(f"source-validation metrics do not match receipts in {folder}")


def verify_point(out, fit, method, point):
    n=point["episodes"]
    if method=="M1":
        from gate_b.planning.policy import load_policy
        directory=out/f"fit-{n}"
        if Path(point["models"]).resolve()!=directory.resolve():
            raise ValueError("M1 selection references a different fit")
        result=read(directory/"fit.json")
        shared=result["network_sha256"]
        proof=read(directory/"head-parity.json")
        if (not result["same_data_value_and_weights"] or digest(directory/"networks.npz")!=shared
                or proof["rows"]!=32 or proof["network_sha256"]!=shared
                or digest(directory/"value-and-time.onnx")!=proof["onnx_sha256"]):
            raise ValueError(f"unverified M1 fit at {directory}")
        for v,score in zip(("m1","m1-no-residual"),scores(point,method),strict=True):
            model=directory/v/"model.json"
            meta=read(model)
            if (meta["method"]!=("M1" if v=="m1" else "M1-no-residual") or
                    meta["train_seed"]!=fit or meta["files"]["networks.npz"]!=shared):
                raise ValueError("M1 ablation must reuse the identical fitted value and residual payload")
            load_policy(model)
            verify_validation(directory/f"valid-{v}",score,model)
    else:
        art=point["artifacts"]
        verify_artifacts(out,art)
        proof=art["onnx_parity"]
        if proof["rows"]!=proof["identical_actions"] or proof["rows"]<32 or proof["illegal_nonzero_probabilities"]:
            raise ValueError(f"uncertified public export for {out} episode {n}")
        if method=="M2" and n>=500:
            opt=point["optimizer"]
            if opt["anchor_beta"]!=0. or opt["excluded_prefix"]!=0 or opt["optimizer_rows"]!=opt["decisions"]:
                raise ValueError(f"nonzero KL or expert prefix at {out} episode {n}")
        verify_validation(out/f"valid-{n}",scores(point,method)[0],out/art["onnx"])


def aggregate_rows(out, fit, method, count):
    """Read the original collection, including its mixed DAgger rounds, without re-dispatch."""
    from .protocol import training_case
    rows=[]
    for i in range(count):
        folder=out/"episodes"/f"{i:05d}"
        row=read(folder/"episode.json")
        job=row["assignment"]
        if (job["id"]!=i or job["case"]!=training_case(fit,method,i)
                or job["mode"]!=("dagger" if method=="B5" else "m1data")
                or job["no_steer"] or digest(folder/"trajectory.npz")!=row["trajectory_sha256"]):
            raise ValueError(f"source aggregation identity or payload changed at {folder}")
        if method=="B5":
            round_start=(i//100)*100
            mix=max(0.,1-round_start/400.)
            prior=None if not round_start else str(out/f"wave-{round_start}.onnx")
            if job["mix"]!=mix or job["policy"]!=prior:
                raise ValueError(f"unexpected DAgger collection policy at {folder}")
        rows.append(row)
    return rows


def neural_wave(pool, out, fit, method, n, step, previous, rows, no_steer, spec_hash):
    from gate_b.learning.training_job import bc_fit, ppo_fit, publish
    receipt=out/f"fit-{n}.json"
    pending=out/f"refine-update-{n}.json"
    previous_art=previous["artifacts"]
    previous_hash=previous_art["zip_sha256"]
    if receipt.exists():
        point=read(receipt)
    else:
        if pending.exists():
            point=read(pending)
        else:
            policy=load_checkpoint(out/previous_art["zip"],previous_art)
            if method=="B5":
                stat=dict(bc=bc_fit(policy,out,rows,seed_for("bc",fit,n),epochs=8))
            else:
                stat=dict(optimizer=ppo_fit(policy,out,rows,n,1000,seed_for("ppo",fit,n),progress=0.))
            art=publish(policy,out,f"wave-{n}",fit+n)
            point=dict(episodes=n,artifacts=art,previous_zip_sha256=previous_hash,
                       convergence_protocol_sha256=spec_hash,**stat)
            # Avoid overwriting a behavior checkpoint after validation has started.
            write_json(pending,point)
        if point.get("previous_zip_sha256")!=previous_hash or point.get("convergence_protocol_sha256")!=spec_hash:
            raise ValueError(f"partial source update belongs to another predecessor or protocol: {pending}")
        verify_artifacts(out,point["artifacts"])
        if n%step==0:
            score=validate(pool,out/f"valid-{n}",fit,method,out/point["artifacts"]["onnx"],no_steer)
            point.update(score if method=="B5" else {"validation":score})
        write_json(receipt,point)
    if (point["episodes"]!=n or point.get("previous_zip_sha256")!=previous_hash
            or point.get("convergence_protocol_sha256")!=spec_hash):
        raise ValueError(f"source update chain changed: {receipt}")
    verify_artifacts(out,point["artifacts"])
    return point


def m1_wave(pool,out,fit,n,rows,spec_hash):
    from gate_b.planning.fit import m1_train
    from .export_rollout import export
    target=out/f"fit-{n}"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=out) as temp:
            work=Path(temp)
            parts=source_parts(out,rows,fit)
            result=m1_train(work,parts,fit,TEACHER)
            v=parts["validation"]
            indices=np.linspace(0,len(v["x"])-1,32,dtype=int)
            result["onnx_heads"]=export(work,v["x"][indices],v["a"][indices])
            result["convergence_protocol_sha256"]=spec_hash
            write_json(work/"fit.json",result)
            work.rename(target)
    if read(target/"fit.json").get("convergence_protocol_sha256")!=spec_hash:
        raise ValueError(f"unregistered M1 extension fit in {target}")
    receipt=target/"validation.json"
    if receipt.exists():
        return read(receipt)
    checks={v:validate(pool,target/f"valid-{v}",fit,"M1",target/v/"model.json",False)
            for v in ("m1","m1-no-residual")}
    point=dict(episodes=n,models=str(target),variants=checks,convergence_protocol_sha256=spec_hash)
    write_json(receipt,point)
    return point


def refine_method(pool,out,fit,method,no_steer,spec,spec_hash):
    orig=read(out/"selected.json")
    if method=="B5":
        base=500
    elif method=="M1":
        base=600
    else:
        base=orig["trained_episodes"]
    increment=spec["increment"]
    wave=spec["ppo_wave_episodes"] if method=="M2" else increment
    threshold=spec["plateau"]["eligible_minimum"][method]
    points=[]
    for n in range(threshold,base+1,increment):
        path=out/f"fit-{n}"/"validation.json" if method=="M1" else out/f"fit-{n}.json"
        point=read(path)
        if point["episodes"]!=n:raise ValueError(f"wrong checkpoint at {path}")
        verify_point(out,fit,method,point)
        points.append(point)
    if not points or points[-1]["episodes"]!=base:
        raise ValueError(f"original training did not stop at a complete validation point: {out}")
    original_best=selected_checkpoint(points,method)
    if (original_best["episodes"]!=orig["episodes"] or
            (method!="M1" and orig["artifacts"]!=original_best["artifacts"]) or
            (method=="M1" and orig["variants"]!=original_best["variants"])):
        raise ValueError(f"unverified original selection at {out}")
    rows=[] if method=="M2" else aggregate_rows(out,fit,method,base)
    current=points[-1]
    n=base
    stable=plateau(points,method,spec)
    while not stable and n<spec["maximum_episodes"]:
        prev=n
        n+=wave
        if method=="M1":
            rows+=run(pool,tasks(out,fit,method,"m1data",range(prev,n)))
            current=m1_wave(pool,out,fit,n,rows,spec_hash)
        else:
            behavior=out/current["artifacts"]["onnx"]
            # A resumed worker verifies assignment and trajectory hashes for already committed IDs.
            added=run(pool,tasks(out,fit,method,"dagger" if method=="B5" else "ppo",range(prev,n),
                                 behavior,no_steer,mix=0.,prefix=0))
            if method=="B5": rows.extend(added)
            current=neural_wave(pool,out,fit,method,n,increment,current,
                                rows if method=="B5" else added,no_steer,spec_hash)
        if n%increment==0:
            verify_point(out,fit,method,current)
            points.append(current)
            stable=plateau(points,method,spec)
            print(f"Extended {out.name}/{fit} to {n}: {scores(current,method)[0]['success']}/16, plateau={stable}",
                  flush=True)
    best=selected_checkpoint(points,method)
    if digest(OUT/"convergence-extension.json")!=spec_hash:
        raise ValueError("source convergence protocol changed during extension")
    if method!="M1":
        load_checkpoint(out/best["artifacts"]["zip"],best["artifacts"])
    result=dict(best,trained_episodes=n,plateau=stable,convergence_protocol_sha256=spec_hash)
    if method=="M2":
        result["plateau_checks"]=spec["plateau"]["checkpoints"]
    receipt=out/"refined-selection.json"
    if receipt.exists() and read(receipt)!=result:
        raise ValueError(f"previous final source selection differs at {receipt}")
    if not receipt.exists():write_json(receipt,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    file=OUT/"convergence-extension.json"
    spec,spec_hash=read(file),digest(file)
    if (spec["version"]!=1 or spec["maximum_episodes"]!=1000 or spec["increment"]!=100
            or spec["ppo_wave_episodes"]!=20 or spec["ppo_extra_kl"]!=0 or spec["ppo_extra_prefix"]!=0
            or not spec["m1_plateau_requires_both"] or spec["plateau"]["checkpoints"]!=3
            or spec["plateau"]["source_validation_cases"]!=len(validation_cases())):
        raise ValueError("incompatible source extension protocol")
    if not 1<=args.workers<=read(OUT/"source-protocol.json")["max_workers"]:
        parser.error("worker count exceeds the signed resource budget")
    with (RUN/"scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        held_gate()
        target=OUT/"target-release.json"
        if target.exists():
            sealed=read(target)
            if sealed["convergence_protocol_sha256"]!=spec_hash:
                raise ValueError("sealed target has another source convergence protocol")
            for method in ("B5","M1","M1-no-residual","M2","M2-no-steer"):
                group="m1" if method.startswith("M1") else method.lower()
                for fit in FIT_SEEDS:
                    proof=RUN/str(fit)/group/"refined-selection.json"
                    if digest(proof)!=sealed["artifacts"][method][str(fit)]["selected_sha256"]:
                        raise ValueError(f"sealed source selection changed: {proof}")
            return
        methods=(("b5","B5",False),("m1","M1",False),("m2","M2",False),("m2-no-steer","M2",True))
        for fit in FIT_SEEDS:
            for name in ("b5-no-steer",*(item[0] for item in methods)):
                if not (RUN/str(fit)/name/"selected.json").is_file():
                    raise RuntimeError("all original source training must finish before the extension")
        import torch
        torch.set_num_threads(1)
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            for fit in FIT_SEEDS:
                for name,method,reduced in methods:
                    refine_method(pool,RUN/str(fit)/name,fit,method,reduced,spec,spec_hash)


if __name__=="__main__":
    main()
