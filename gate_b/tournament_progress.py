"""Read-only tournament accounting. Default output reads registered training receipts and command times only."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import time

from .tournament import DEFAULT_RUN,PREVIOUS_RUN,PROTOCOL,RELEASE,digest_file


def read(path):
    return json.loads(path.read_bytes())


def union_s(intervals):
    total=0
    last=None
    for start,end in sorted(intervals):
        if end<start:raise ValueError("negative wall-clock window")
        total+=max(0,end-max(start,last if last is not None else start))
        last=max(end,last if last is not None else end)
    return total/1e9


def train_label(tag,variant):
    if tag=="M2":
        return {"primary":"M2","no-steering":"M2-no-steer","no-mask":"M2-no-mask","no-warmstart":"M2-no-warmup"}[variant]
    return tag if variant=="primary" else tag+"/"+variant


def classify(label):
    if label.startswith("validation-"):
        parts=label.split("-",2)
        return "selection",parts[2] if len(parts)==3 else None
    if label=="heldout" or label.startswith("heldout-"):return "heldout",label[8:] or None
    if label in ("b4-calibration","fit-b4"):return "calibration","B4"
    for prefix,tag in (("b5-","B5"),("m2-","M2")):
        if label.startswith(prefix):
            variant=label[len(prefix):].rsplit("-",1)[0]
            if variant in ("primary","no-steering","no-mask","no-warmstart"):
                return "training",train_label(tag,variant)
    if re.fullmatch(r"(fit-)?m1-\d+",label):return "training","M1"
    return "other",None


def live_owner(start):
    try:
        pid=int(start["supervisor_pid"])
        if start["boot_id"]!=Path("/proc/sys/kernel/random/boot_id").read_text().strip():return False
        fields=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return fields[0] not in ("Z","X") and int(fields[19])==int(start["supervisor_start_ticks"])
    except (KeyError,FileNotFoundError,ProcessLookupError,PermissionError,ValueError):return False


def wall_clock(root,now_ns=None):
    now=time.time_ns() if now_ns is None else now_ns
    folder=root/"commands";records={}
    for path in sorted(folder.glob("*")):
        m=re.fullmatch(r"(\d+)-(.+?)(\.started\.json|\.json|-\d+\.log)",path.name)
        if not m:continue
        ns=int(m[1]);label=m[2];stage,method=classify(label)
        rec=records.setdefault((ns,label),dict(label=label,start_ns=ns,stage=stage,method=method,status="unclosed",files=[]))
        rec["files"].append(str(path.relative_to(root)))
        if path.suffix!=".json":continue
        obj=read(path)
        if obj["label"]!=label or obj["start_ns"]!=ns:raise ValueError(f"command identity mismatch: {path}")
        if m[3]==".started.json":
            rec["start_proof"]=obj
        else:
            duration=obj["wall_s"];codes=obj["exit_codes"]
            if not math.isfinite(duration) or duration<0:raise ValueError(f"bad command wall time: {path}")
            count=len(obj.get("command_arguments",codes))
            rec.update(end_ns=ns+round(duration*1e9),exit_codes=codes,
                       status="completed" if codes and all(c==0 for c in codes) and len(codes)==count else "failed")
    for r in records.values():
        proof=r.pop("start_proof",{})
        if r["status"]=="unclosed" and r["start_ns"]<=now and live_owner(proof):
            r.update(status="active",as_of_ns=now)
    attempts=sorted(records.values(),key=lambda r:r["start_ns"])
    def block(items):
        closed=[(r["start_ns"],r["end_ns"]) for r in items if "end_ns" in r]
        active=[(r["start_ns"],now) for r in items if r["status"]=="active"]
        return dict(completed_commands=sum(r["status"]=="completed" for r in items),
                    failed_commands=sum(r["status"]=="failed" for r in items),closed_union_s=union_s(closed),
                    active_commands=len(active),observed_union_s=union_s(closed+active),
                    unknown_end_commands=sum(r["status"]=="unclosed" for r in items))
    stages={s:block([r for r in attempts if r["stage"]==s]) for s in ("calibration","training","selection","heldout","other")}
    methods={m:block([r for r in attempts if r["method"]==m and r["stage"]==stage])
             for stage,m in {(r["stage"],r["method"]) for r in attempts if r["method"] and r["stage"] in ("training","calibration")}}
    eval_methods={f"{stage}/{m}":block([r for r in attempts if r["method"]==m and r["stage"]==stage])
                  for stage,m in {(r["stage"],r["method"]) for r in attempts if r["method"] and r["stage"] in ("selection","heldout")}}
    return dict(as_of_ns=now,stages=stages,training_including_calibration=block([r for r in attempts if r["stage"] in ("training","calibration")]),
                command_totals=block(attempts),method_commands=methods,evaluation_method_commands=eval_methods,attempts=attempts,
                scope="Subprocess command windows only. Closed windows include failed/restarted commands. Active union is provisional; unresolved tails, gaps, unwrapped QA, packing and reporting are unmeasured.")


def planning_receipts(path,fit=None):
    import numpy as np
    if not path.exists():return []
    rows=[]
    fitted={r["episode"]:r for r in read(fit)["episodes"]} if fit and fit.is_file() else {}
    for p in sorted(path.glob("[0-9][0-9][0-9][0-9].npz")):
        with np.load(p,allow_pickle=False) as f:meta=json.loads(str(f["meta"]))
        native=meta.get("native_sha256")
        if not native and meta["episode"] in fitted:
            old=fitted[meta["episode"]]
            if old["sha256"]!=digest_file(p) or old["sim_s"]!=meta["sim_s"]:
                raise ValueError(f"legacy calibration checksum mismatch {p}")
            native=old["native_sha256"]
        if (meta.get("physical_source")!="Gazebo GateBEnv full route" or int(p.stem)!=meta["episode"]
                or not native or not 0<meta["sim_s"]<=135.000001):
            raise ValueError(f"unverified planner episode {p}")
        rows.append((meta["episode"],float(meta["sim_s"])))
    return rows


def learning_receipts(path):
    # Wave ledger is atomically replaced. A slot can already have fsynced its
    # business result while its two siblings are still running.
    ledger=path/"episodes.jsonl"
    indexed={}
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            if not line:continue
            row=json.loads(line);key=row["assignment"]["id"]
            if key in indexed:raise ValueError(f"duplicate training assignment in {ledger}")
            indexed[key]=row
    for f in (path/"episodes").glob("*/episode.json"):
        key=int(f.parent.name)
        if key not in indexed:indexed[key]=read(f)
    observed=[]
    for key,row in indexed.items():
        if (row.get("source")!="gazebo" or row["assignment"]["id"]!=key or not row.get("native_sha256")
                or not 0<row["sim_s"]<=135.000001):raise ValueError(f"unverified training episode {path}/{key}")
        observed.append((key,float(row["sim_s"])))
    return observed


def evaluation_progress(root,reg,cfg,timing,baseline,stages=("selection","heldout")):
    from .evaluation import METHODS,STATIC,identity
    evaluation={}
    for stage in stages:
        folders=[root/"selection"/"final",root/"selection"/"earlier"] if stage=="selection" else [root/"heldout"]
        counters=defaultdict(list);windows=defaultdict(list);missing=defaultdict(int);errors=defaultdict(int)
        for folder in folders:
            ledger=folder/"ledger.jsonl"
            if not ledger.is_file():continue
            with ledger.open("rb") as stream:
                seen=set()
                for line in stream:
                    if not line.endswith(b"\n"):break
                    r=json.loads(line);m=r["method"]
                    if r["reason"]=="infrastructure_error":
                        errors[m]+=1
                        continue
                    key=identity(r)
                    if key in seen or r["source"]!="gazebo":raise ValueError("invalid evaluation receipt")
                    seen.add(key);counters[m].append(r["elapsed_s"])
                    a,b=r.get("case_wall_start_ns"),r.get("case_wall_end_ns")
                    if type(a) is int and type(b) is int and 0<a<=b:
                        windows[m].append((a,b))
                    else:missing[m]+=1
        for m in METHODS:
            k=len(cfg["held_out"])*len(cfg["routes"]) if stage=="heldout" else len(reg["selection_scenarios"])*(2 if m=="B5" or m.startswith("M2") else 1)
            planned=k*(1 if m in STATIC else len(reg["training_seeds"]))
            dur=counters[m];n=len(dur);wall=union_s(windows[m])
            if n>planned:raise ValueError("evaluation quota exceeded")
            key=f"{stage}/{m}";left=planned-n
            cmd=timing["evaluation_method_commands"].get(key)
            exact=cmd and not cmd["unknown_end_commands"]
            clock=cmd["observed_union_s"] if exact else wall
            effective=sum(dur)
            evaluation[key]=dict(phase=stage,planned=planned,sealed=n,effective_sim_s=effective,remaining=left,
                episode_window_union_s=wall,covered_case_windows=len(windows[m]),missing_case_windows=missing[m],
                infra_attempts=errors[m],method_command=cmd,
                eta_basis="method command interval union" if exact else "completed episode wall-clock window union including native scoring",
                rtf=effective/clock if n and clock and (exact or not missing[m]) else None,
                estimated_remaining_wall_s=0. if not left else left*clock/n if n and clock and (exact or not missing[m]) else None,
                physical_only_reference_s=[left*70./baseline,left*135./baseline] if left else None)
    return evaluation


def snapshot(root,*,include_eval=False,selection_only=False,now_ns=None):
    root=Path(root).resolve();reg=read(root/"registration.json")
    cfg=read(PROTOCOL)["training"];seeds=reg["training_seeds"]
    timing=wall_clock(root,now_ns)
    release=read(RELEASE);baseline=float(release["business_rtf"])
    jobs={}
    def add(name,target,rows,stage="training",shared=None,attribution=None):
        n=len(rows);sim=sum(s for _,s in rows)
        if n>target:raise ValueError(f"too many settled episodes for {name}")
        source=attribution or timing["method_commands"].get(name,{})
        wall=source.get("observed_union_s",0.)
        unknown=source.get("unknown_end_commands",0);left=target-n
        measured=n>0 and wall>0 and not unknown and not shared
        jobs[name]=dict(phase=stage,planned=target,sealed=n,remaining=left,effective_sim_s=sim,shared_with=shared,
            wall_s=wall,unknown_command_ends=unknown,rtf=sim/wall if measured else None,
            estimated_remaining_wall_s=(0. if not left else left*wall/n if measured else None),
            eta_basis="sealed real episodes / observed wall interval union" if measured else "unmeasured",
            physical_only_reference_s=[left*70./baseline,left*135./baseline] if left and not shared else None)
    calibration=planning_receipts(root/"calibration/episodes",root/"planning-models/fit.json")
    add("B4",len(reg["calibration_seeds"]),calibration,"calibration")
    for method in ("B3","B4-2"):add(method,len(reg["calibration_seeds"]),calibration,"shared calibration","B4")
    for algorithm,variants,per_seed in (
            ("B5",reg["b5_variants"],cfg["demonstrations"]+cfg["dagger_rounds"]*cfg["dagger_episodes_per_round"]),
            ("M2",reg["m2_variants"],cfg["m2_episodes"])):
        for variant in variants:
            key=train_label(algorithm,variant)
            receipts=[];bc=[]
            for seed in seeds:
                base=root/"learning"/algorithm.lower()/variant/str(seed)
                data=learning_receipts(base)
                receipts.extend(data);bc.extend(r for r in data if r[0]<cfg["demonstrations"])
            add(key,per_seed*len(seeds),receipts)
            if key=="B5":add("B5-BC",cfg["demonstrations"]*len(seeds),bc,"shared training","B5")
    model=[x for seed in seeds for x in planning_receipts(root/"m1-data"/str(seed)/"episodes")]
    add("M1",len(seeds)*cfg["m1_episodes"],model)
    add("M1-no-residual",len(seeds)*cfg["m1_episodes"],model,"shared training","M1")
    for name in ("B1","B2"):add(name,0,[],"fixed")
    evaluation=evaluation_progress(root,reg,cfg,timing,baseline,("selection",) if selection_only else ("selection","heldout")) if include_eval or selection_only else {}
    previous=read(PREVIOUS_RUN) if reg.get("prior_three_timeouts_separate") else None
    if previous and digest_file(PREVIOUS_RUN)!=reg["prior_training_receipt_sha256"]:raise ValueError("prior-run receipt changed")
    totals=[r for r in jobs.values() if r["phase"]=="training"]
    schedule=[([r["estimated_remaining_wall_s"]]*2 if r["estimated_remaining_wall_s"] is not None else r["physical_only_reference_s"]) for r in totals]
    aggregate_schedule=[sum(band[i] for band in schedule) for i in (0,1)]
    return dict(as_of_ns=timing["as_of_ns"],root=str(root),training=jobs,training_sealed=sum(r["sealed"] for r in totals),
        training_planned=sum(r["planned"] for r in totals),training_sim_s=sum(r["effective_sim_s"] for r in totals),
        serial_training_schedule_s=aggregate_schedule,
        training_families_using_baseline=sum(r["remaining"]>0 and r["estimated_remaining_wall_s"] is None for r in totals),
        evaluation=evaluation,eval_receipts_read=("selection+heldout" if include_eval else "selection" if selection_only else "none"),wall_clock=timing,baseline_rtf=baseline,
        baseline_reference="70–135 mean simulation s per remaining episode at the measured baseline RTF; planning scenario, excludes overhead, not a wall-clock bound.",
        prior_revision=dict(episodes=previous["registered_episode_count"],effective_sim_s=previous["total_sim_s"],budget_in_this_run=0,
                            source_sha256=reg["prior_training_receipt_sha256"]) if previous else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT_RUN);p.add_argument("--json",action="store_true")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--include-eval",action="store_true",help="also read selection and held-out evaluation ledgers")
    mode.add_argument("--selection-only",action="store_true",help="include only validation ledgers alongside training")
    a=p.parse_args();result=snapshot(a.root,include_eval=a.include_eval,selection_only=a.selection_only)
    if a.json:
        print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False));return
    print(f"训练已封存 {result['training_sealed']}/{result['training_planned']}，有效仿真 {result['training_sim_s']:.1f} s")
    print("任务\t已封存/计划\t有效仿真秒\t实测剩余墙钟估计")
    for m,r in (result["training"]|result["evaluation"]).items():
        eta=r["estimated_remaining_wall_s"]
        label="共享 "+r["shared_with"] if r.get("shared_with") else ("尚待测" if eta is None else f"{eta/3600:.2f} h")
        if eta is None and not r.get("shared_with") and r["physical_only_reference_s"]:
            lo,hi=r["physical_only_reference_s"]
            label+=f"（初步 {lo/3600:.1f}–{hi/3600:.1f} h）"
        print(f"{m}\t{r['sealed']}/{r['planned']}\t{r['effective_sim_s']:.1f}\t{label}")
    lo,hi=result["serial_training_schedule_s"]
    print(f"按现有串行方法排程，剩余训练估计 {lo/3600:.1f}–{hi/3600:.1f} h，其中 {result['training_families_using_baseline']} 个方法族尚引用底座。")
    print(f"初步物理参考仅用 {result['baseline_rtf']:.3f}×，假设每回合平均 70–135 仿真秒；JSON 含逐方法区间及墙钟缺段。")


if __name__=="__main__":main()
