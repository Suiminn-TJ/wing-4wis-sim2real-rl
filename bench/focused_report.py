"""Generate a Chinese focused tournament report from the sealed coverage and statistics."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def child(root, name):
    path = (root/name).resolve(strict=True)
    if Path(name).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"evidence escapes run directory: {name}")
    return path


def rel(path, out):
    return os.path.relpath(path, out)


def link(label, path, out):
    return f"[{label}]({quote(rel(path,out),safe='/._-')})"


def csvout(out, rows, columns):
    fields = list(dict.fromkeys([*columns, *(k for r in rows for k in r)]))
    with out.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def identical(path, expected):
    if digest(path)!=expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return expected


def case_id(r):
    seed=r["train_seed"]
    return r["method"], (int(seed) if seed not in ("",None) else None), int(r["route_angle"]), r["layout"], int(r["seed"])


def evidence(root, out, plan, coverage):
    area=root/"paired-evaluation"
    src=child(root,coverage["per_scenario_csv"])
    identical(src,coverage["per_scenario_csv_sha256"])
    identical(root/"evaluation-freeze.json", coverage["evaluation_freeze_sha256"])
    ledger=root/coverage["source_ledger"]
    if coverage["source_ledger_sha256"] is not None:
        identical(child(root,coverage["source_ledger"]),coverage["source_ledger_sha256"])
    elif coverage["physical"] or ledger.exists():
        raise ValueError("coverage refers to a missing or unsealed ledger")
    rows=list(csv.DictReader(io.StringIO(src.read_text())))
    expected={(m,s,a,e["layout"],e["seed"]) for m,s in plan["bundles"] for a in plan["routes"] for e in plan["scenarios"]}
    actual=[case_id(r) for r in rows]
    measured=[r for r in rows if r["status"]=="measured"]
    missing={case_id(r) for r in rows if r["status"]=="missing"}
    if (set(actual)!=expected or len(actual)!=len(expected) or len(measured)!=coverage["physical"]
            or len(expected)!=coverage["expected"] or missing!={case_id(r) for r in coverage["missing"]}
            or len(expected)!=len(measured)+len(missing) or coverage["complete"]!= (not missing)):
        raise ValueError("CSV/coverage disagrees with the registered split")
    percase=[]; failures=[]
    for r in measured:
        episode=child(area,r["trace"])
        proof=child(area,r["native_proof"])
        identical(episode,r["episode_sha256"]); identical(proof,r["native_proof_sha256"])
        native=read(proof)
        raw=child(proof.parent,native["source"])
        if native["source_sha256"]!=r["native_contact_sha256"]:
            raise ValueError("native source SHA does not match ledger")
        identical(raw,r["native_contact_sha256"])
        endpoint=native["clearance"]["terminal_p5"]
        if (not math.isfinite(float(r["true_p5_mm"])) or not math.isclose(float(r["true_p5_mm"]),endpoint["true_p5_mm"],abs_tol=1e-8)
                or endpoint["route_angle"]!=int(r["route_angle"]) or read(episode)["reason"]!=r["reason"]):
            raise ValueError("route, terminal score or outcome differs from seal")
        rec={k:r[k] for k in ("method","train_seed","route_angle","layout","seed","reason","true_p5_mm")}
        rec.update(episode=rel(episode,out),native_proof=rel(proof,out),contact_1ms=rel(raw,out),
                   native_contact_sha256=r["native_contact_sha256"],episode_sha256=r["episode_sha256"],
                   native_proof_sha256=r["native_proof_sha256"])
        rec.update(native_counted_steps=native["counted_steps"], native_missing_steps=native["missing_steps"],
                   native_four_wheel_steps=native["four_wheel_steps"],
                   native_body_wing_steps=native.get("contact_pairs_by_step",{}).get("chassis_on_wing"))
        if r["reason"]=="early_finish":
            match=[]
            for t in raw.parent.glob("terminal-*.json"):
                d=read(t)
                if (d["generation"]==native["epoch"] and d["seed"]==int(r["seed"]) and d["outcome"]==r["reason"]
                        and round(d["terminal_s"]*1e9)==native["end_inclusive_ns"]):
                    match.append((t,d))
            if len(match)!=1:raise ValueError("early finish lacks unique native terminal verdict")
            t,d=match[0]
            dst=out/"receipts"/"early-finish"/raw.parent.parent.parent.name/t.name
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(t,dst)
            rec.update(true_p1_reached=d["score"]["p1_reached"],p5_exit_result=r["p5_exit_result"],
                       early_terminal=rel(dst,out),early_terminal_sha256=identical(dst,digest(t)))
        if r["method"]=="B2":
            trace=child(area,r["steering_trace"]);identical(trace,r["steering_trace_sha256"])
            rec.update(steering_trace=rel(trace,out),steering_trace_sha256=r["steering_trace_sha256"])
        if r["reason"]!="success":
            trace=child(area,r["failure_trace"]);identical(trace,r["failure_trace_sha256"])
            rec.update(failure_trace=rel(trace,out),failure_trace_sha256=r["failure_trace_sha256"])
            failures.append(dict(**rec,category="physical"))
        percase.append(rec)
    for r in coverage["infrastructure_attempts"]:
        trace=child(area,r["trace"])
        failures.append({k:r[k] for k in ("method","train_seed","route_angle","layout","seed","reason","error","attempt")} |
                        dict(category="infrastructure",failure_trace=rel(trace,out),failure_trace_sha256=digest(trace)))
    shutil.copyfile(src,out/"per-scenario.csv")
    return measured,percase,failures


def models(root,out,plan):
    result=[]; frozen={}
    for method,seed in plan.get("bundles",[]):
        name=f"bundles/{method}/{seed or 'static'}/manifest.json"
        path=child(root,name); identical(path,plan["sha256"][name]); m=read(path)
        if (m["method"],m["train_seed"])!=(method,seed):
            raise ValueError(f"wrong bundle {path}")
        entry=m["entry"]; files=m["files"]
        local=out/name
        local.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,local);identical(local,plan["sha256"][name])
        for f,h in files.items():
            source=child(path.parent,f);identical(source,h)
            dest=local.parent/f;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest);identical(dest,h)
        record=dict(method=method,train_seed=seed,format=m["kind"],role="frozen",manifest=rel(local,out),
                    manifest_sha256=plan["sha256"][name],payload=rel(child(local.parent,entry),out) if entry else None,
                    payload_sha256=files.get(entry))
        result.append(record);frozen[method,seed]=record
    for p in sorted(root.glob("learning/*/*/*/training.json")):
        rec=read(p); method=rec["method"];variant=rec["variant"];seed=rec["seed"]
        if (method,variant,str(seed))!=p.relative_to(root).parts[1:4]:
            raise ValueError("mismatched learning receipt")
        final="dagger" if method=="b5" else "m2"
        label=("B5" if variant=="primary" else "B5-no-steer warm-up") if method=="b5" else ("M2" if variant=="primary" else "M2-no-steer")
        for name,a in rec["artifacts"].items():
            zipfile=child(p.parent,a["zip"]); actor=child(p.parent,a["onnx"])
            identical(zipfile,a["zip_sha256"]);identical(actor,a["onnx_sha256"])
            parity=a["onnx_parity"]; err=parity["max_abs_probability_error"]
            if (parity["inputs"]!=["public","masks"] or parity["rows"]!=127 or parity["identical_actions"]!=127
                    or parity["illegal_nonzero_probabilities"]!=0 or not 0.<=err<=4.000001e-6):
                raise ValueError(f"invalid ONNX parity receipt {p}")
            if name==final and (label,seed) in frozen:
                target=frozen[label,seed]
                if target["format"]!="onnx" or target["payload_sha256"]!=a["onnx_sha256"]:
                    raise ValueError("final trained ONNX differs from held-out model")
            else:
                target=dict(method=label,train_seed=seed,format="onnx",role="training candidate")
                result.append(target)
            target.update(variant=variant,candidate=name,training_receipt=rel(p,out),training_sha256=digest(p),
                checkpoint=rel(zipfile,out),zip_sha256=a["zip_sha256"],onnx=rel(actor,out),onnx_sha256=a["onnx_sha256"],
                rows=parity["rows"],identical_actions=parity["identical_actions"],max_probability_error=err,
                illegal_nonzero=parity["illegal_nonzero_probabilities"])
    if any(m["format"]=="onnx" and "rows" not in m for m in frozen.values()):
        raise ValueError("a frozen ONNX is missing its independent training/parity receipt")
    return result


def intervals(stats):
    result=[]
    if stats:
        for route,entry in stats["routes"].items():
            for layout,subset in (("all",entry),*entry["layouts"].items()):
                for key in ("methods","paired_differences"):
                    for method,metrics in subset[key].items():
                        for metric,values in metrics.items():
                            ci=values["ci95"]
                            if ci is not None and (len(ci)!=2 or not all(math.isfinite(v) for v in ci) or ci[0]>ci[1]):
                                raise ValueError("invalid sealed confidence interval")
                            if (ci is None)!=(values["defined_resamples"]==0):
                                raise ValueError("interval and defined resample counts disagree")
                            result.append(dict(route_angle=route,layout=layout,type=key,method=method,metric=metric,
                                estimator=values["estimator"],point=values["point"],low95=ci[0] if ci else None,
                                high95=ci[1] if ci else None,defined_resamples=values["defined_resamples"],
                                defined_episodes=values.get("defined_episodes"),physical_episodes=values.get("physical_episodes")))
    return result


def budget(root,out):
    rows=[]
    for started in sorted((root/"commands").glob("*.started.json")):
        end=started.with_name(started.name[:-len("started.json")]+"ended.json")
        a=read(started);b=read(end) if end.is_file() else {}
        lo=a["started_utc_ns"];hi=b.get("ended_utc_ns")
        if hi is not None and hi<lo:raise ValueError("negative command interval")
        rows.append(dict(stage=a["label"],start_ns=lo,end_ns=hi,wall_s=(hi-lo)/1e9 if hi else None,
            completed=b.get("completed"),recovered_after_crash=b.get("recovered_after_crash",False),
            start_receipt=rel(started,out),end_receipt=rel(end,out) if hi else None))
    spans=sorted((r["start_ns"],r["end_ns"]) for r in rows if r["end_ns"] is not None)
    total=0;last=0
    for lo,hi in spans:
        total+=max(0,hi-max(lo,last));last=max(last,hi)
    return rows,total/1e9


def plot(out,methods,routes,rows,stats):
    fig1,axes=plt.subplots(1,len(routes),figsize=(11,4.8),sharey=True,squeeze=False,layout="constrained")
    fig2,dots=plt.subplots(1,len(routes),figsize=(11,4.8),sharey=True,squeeze=False,layout="constrained")
    for col,angle in enumerate(routes):
        a=axes[0,col];b=dots[0,col]
        for i,m in enumerate(methods):
            data=[r for r in rows if r["method"]==m and int(r["route_angle"])==angle]
            if not data:continue
            ratio=sum(r["reason"]=="success" for r in data)/len(data)
            y=i
            if stats:
                est=stats["routes"][str(angle)]["methods"][m]["success"];ci=est["ci95"]
                a.hlines(y,ci[0],ci[1],color="#296379",lw=1.8)
                ratio=est["point"]
            a.scatter(ratio,y,color="#155969",s=28,zorder=3)
            for dy,r in zip(np.linspace(-.19,.19,len(data)),data):
                b.scatter(float(r["true_p5_mm"]),i+dy,color="#18795e" if r["reason"]=="success" else "#ae511c",
                          marker="o" if r["reason"]=="success" else "x",s=23)
        for ax in (a,b):
            ax.set_title(f"{angle} deg");ax.grid(axis="x",alpha=.23);ax.set_yticks(range(len(methods)),methods)
        a.set_xlim(-.04,1.04);a.set_xlabel("Completed / measured episodes")
        b.set_xscale("symlog",linthresh=50);b.set_xlabel("Terminal distance to P5 (mm)")
        b.axvline(50,color="#535353",ls="--",lw=1)
    axes[0,0].invert_yaxis();dots[0,0].invert_yaxis()
    fig1.savefig(out/"completion.png",dpi=165);fig2.savefig(out/"terminal-p5.png",dpi=165)
    plt.close(fig1);plt.close(fig2)


def value(x):
    return "—" if x is None else f"{float(x):.3g}"


def view(row):
    if not row or row["point"] is None:return "—"
    ci=row["ci95"]
    return value(row["point"])+(f" [{value(ci[0])}, {value(ci[1])}]" if ci is not None else "")


def hours(seconds):
    return f"{seconds/3600:.2f} h"


def union_seconds(spans):
    covered=last=0
    for lo,hi in sorted(spans):
        covered+=max(0,hi-max(lo,last))
        last=max(last,hi)
    return covered/1e9


def summarize_batch(rows, commands, wall, status, plan, cov):
    reasons=Counter(r["reason"] for r in rows)
    physical={}
    for method,_,angle,_,_ in sorted({case_id(r) for r in rows},key=str):
        key=f"{method}/{angle}"
        if key in physical:continue
        group=[r for r in rows if r["method"]==method and int(r["route_angle"])==angle]
        physical[key]=dict(episodes=len(group),success=sum(r["reason"]=="success" for r in group),
            below_50mm_clearance=sum(float(r["min_clearance_m"])<.05 for r in group),
            below_95pct_contact=sum(float(r["four_wheel_contact_fraction"])<.95 for r in group),
            minimum_clearance_m=min(float(r["min_clearance_m"]) for r in group),
            minimum_contact_fraction=min(float(r["four_wheel_contact_fraction"]) for r in group))
    b2=[r for r in rows if r["method"]=="B2"]
    jumps={k:max((float(r[k]) for r in b2 if r[k]!=""),default=None)
           for k in ("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg")}
    by_stage={}
    for label in ("train","evaluation"):
        spans=[(r["start_ns"],r["end_ns"]) for r in commands if r["end_ns"] is not None
               and (r["stage"]=="paired-evaluation")==(label=="evaluation")]
        by_stage[label]=union_seconds(spans)
    methods={}
    for method in dict.fromkeys(r["method"] for r in rows):
        group=[r for r in rows if r["method"]==method]
        methods[method]=dict(episodes=len(group),success=sum(r["reason"]=="success" for r in group),
            terminal_within_50mm=sum(float(r["true_p5_mm"])<=50. for r in group),
            p5_exit_not_started=sum(r["p5_exit_result"]=="not_started" for r in group))
    excess_keys=["tracking_excess_s",*(f"tracking_excess_{w}_s" for w in ("fl","fr","rl","rr"))]
    return dict(outcomes=dict(reasons),physical_episodes=len(rows),expected=cov.get("expected"),complete=cov.get("complete",False),
        training_initializations=plan.get("full_initializations",[]),methods=methods,method_routes=physical,
        below_50mm_clearance=sum(v["below_50mm_clearance"] for v in physical.values()),
        low_contact_by_route={str(a):sum(v["below_95pct_contact"] for k,v in physical.items() if k.endswith(f"/{a}"))
                              for a in sorted({int(r["route_angle"]) for r in rows})},
        minimum_four_wheel_contact_fraction=min((float(r["four_wheel_contact_fraction"]) for r in rows),default=None),
        max_tracking_excess_s={k:max((float(r[k]) for r in rows),default=None) for k in excess_keys},
        b2=dict(**jumps,raw_comparable_intervals=sum(int(r["raw_comparable_intervals"]) for r in b2),
                control_intervals=sum(int(r["control_intervals"]) for r in b2)),
        status_wall_s=status.get("total_elapsed_s"),command_union_wall_s=wall,stages_wall_s=by_stage)


def report_receipts(root,out,plan,cov,stats):
    names=["focus-protocol.json","teacher-release.json","clock.json","reproduction.json","execution-lock.json",
           "environment.lock","second-seed-decision.json","status.json","transfer-world-recovery.json"]
    if plan:names+=["evaluation-freeze.json"]
    if cov:
        names.append("evaluation-coverage.json")
        if cov["source_ledger_sha256"]:names.append(cov["source_ledger"])
    if stats:names.append("focused-statistics.json")
    receipts=[]
    for name in names:
        if not (root/name).is_file():continue
        source=child(root,name)
        destination=out/"receipts"/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination)
        identical(destination,digest(source))
        receipts.append(destination)
    return receipts


def reproduction(root,out):
    import shlex
    repo=Path(__file__).resolve().parents[1]
    run=read(root/"reproduction.json") if (root/"reproduction.json").is_file() else {}
    env=run.get("venv",str(Path.home()/".local/wing-rl"))
    setup=["set -e", "cd "+shlex.quote(str(repo)), "PY="+shlex.quote(env+"/bin/python"),
           'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1']
    render=[*setup,'RUN='+shlex.quote(str(root)), 'OUT="$RUN/report-replay-$(date +%Y%m%d-%H%M%S)"',
            '"$PY" -B -m bench.focused_training_evidence "$RUN" "$OUT-training.csv"',
            '"$PY" -B -m bench.focused_report "$RUN" "$OUT" --training-csv "$OUT-training.csv"']
    lines=["","### 复现命令","","从已封存回执重新生成报告和图表。","","```bash",*render,"```"]
    release=read(root/"teacher-release.json") if (root/"teacher-release.json").is_file() else {}
    if all(k in release for k in ("development_root","model","calibration")):
        commands=list(setup)
        for angle in (-30,-40):
            filename=f"build/gate-scene/gate-minus{abs(angle)}.world"
            commands.append(f'test -s {filename} || "$PY" -B -m gate_scene.world --angle {angle} --output {filename}')
        commands+=['NEW_RUN="$HOME/wing_tournament_runs/m2-focus8h-$(date +%Y%m%d-%H%M%S)"',
                   '"$PY" -B -m gate_b.learning.focus run "$NEW_RUN" --development '+shlex.quote(release["development_root"])
                   +" --model "+shlex.quote(release["model"])+" --calibration "+shlex.quote(release["calibration"])]
        lines+=["","在已构建的 WSL 仿真环境中开启独立复跑会占用三槽。首先补齐缺少的路线 world。","","```bash",*commands,"```"]
    return lines


def build(root,out,training_csv=None):
    root=root.resolve(strict=True);out=out.resolve()
    if out==root or out.exists() and any(out.iterdir()):
        raise ValueError("use an empty dedicated output directory")
    out.mkdir(parents=True,exist_ok=True)
    proto=read(root/"focus-protocol.json");status=read(root/"status.json")
    planfile=root/"evaluation-freeze.json";covfile=root/"evaluation-coverage.json";stfile=root/"focused-statistics.json"
    plan=read(planfile) if planfile.exists() else {}
    split=proto["paired_evaluation"]
    if plan and any(plan.get(k)!=v for k,v in split.items()):
        raise ValueError("frozen route or scenario differs from registration")
    cov=read(covfile) if plan and covfile.exists() else {}
    rows,percase,failures=(evidence(root,out,plan,cov) if cov else ([],[],[]))
    stats=None
    if cov.get("complete"):
        stats=read(stfile)
        if (stats["source_ledger_sha256"]!=cov["source_ledger_sha256"] or stats["evaluation_freeze_sha256"]!=cov["evaluation_freeze_sha256"]
                or stats["initializations"]!=plan["full_initializations"] or stats["repeats"]!=10000):
            raise ValueError("statistics are not bound to the same complete physical batch")
    elif plan and stfile.exists():
        raise ValueError("a complete statistics file contradicts incomplete coverage")
    fitted=models(root,out,plan)
    ci=intervals(stats)
    csvout(out/"intervals.csv",ci,["route_angle","layout","type","method","metric","point","low95","high95"])
    csvout(out/"models.csv",fitted,["method","train_seed","format","role","manifest","payload","onnx","checkpoint","rows","identical_actions"])
    csvout(out/"episode-evidence.csv",percase,["method","train_seed","route_angle","layout","seed","reason","true_p5_mm","episode","native_proof","contact_1ms","steering_trace"])
    csvout(out/"failures.csv",failures,["method","train_seed","route_angle","layout","seed","reason","category","true_p5_mm","failure_trace"])
    cmds,wall=budget(root,out)
    summary=summarize_batch(rows,cmds,wall,status,plan,cov)
    summary["native"]=dict(counted_steps=sum(r["native_counted_steps"] for r in percase),
        four_wheel_steps=sum(r["native_four_wheel_steps"] for r in percase),missing_steps=sum(r["native_missing_steps"] for r in percase),
        body_wing_steps=sum(r["native_body_wing_steps"] for r in percase) if percase and all(r["native_body_wing_steps"] is not None for r in percase) else None)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    csvout(out/"command-times.csv",cmds,["stage","start_ns","end_ns","wall_s","completed","start_receipt","end_receipt"])
    train=[]
    if training_csv:
        training_csv=training_csv.resolve(strict=True)
        train=list(csv.DictReader(io.StringIO(training_csv.read_text())))
        for r in train:
            if not math.isfinite(float(r["true_p5_mm"])) or float(r["true_p5_mm"])<0:raise ValueError("invalid training terminal distance")
        shutil.copyfile(training_csv,out/"training-episodes.csv")
    routes=split["routes"]
    methods=list(dict.fromkeys(m for m,s in plan.get("bundles",[]))) or proto["methods"]
    pairs=plan.get("bundles",[]);seeds=plan.get("full_initializations",[])
    scheduled=len(pairs)*len(routes)*len(split["scenarios"]) if plan else None
    title="完整" if stats else "部分覆盖" if cov else "尚无留出评分"
    lines=["# 里程碑 2 正式打擂验收报告","",f"**{title}。** 运行批次 `{root.name}`，调度状态 `{status.get('phase','未知')}`。"]
    if cov:
        lines.append(f"留出已封存 **{len(rows)}/{scheduled}** 个业务回合，缺 {len(cov['missing'])} 个，另记 {len(cov['infrastructure_attempts'])} 次基础设施中断。")
    else:lines.append("当前没有经覆盖清单核验的留出回合。")
    lines.extend(["",f"冻结完整训练初始化 {len(seeds)} 个（{', '.join(map(str,seeds)) or '无'}）。每条路线登记 {len(split['scenarios'])} 个共同场景。"
        f"训练使用 {proto['training_route']}°，{proto['transfer_only']}° 用于迁移评测。"])
    if rows:
        hist=summary["outcomes"]
        ok=hist.get("success",0)
        lines+=["",f"**{ok}/{len(rows)} 个业务回合完赛（{ok/len(rows):.1%}）**。超时 {hist.get('timeout',0)} 个，提前报到 {hist.get('early_finish',0)} 个，"
                f"碰撞和落翼终止分别为 {hist.get('collision',0)} 和 {hist.get('off_wing',0)} 个。"]
    if len(seeds)<2:
        lines.append("仅完成一个独立训练初始化。区间反映这些配对场景内的波动，不能估计换一个训练种子后的离散程度。" if len(seeds)==1 else "学习方法的独立初始化尚未完成。")
    terminal=proto.get("terminal_acceptance",{})
    if terminal:
        lines+=["",f"P1 真值门槛为 {1000*terminal['p1_true_position_m']:g} mm、{terminal['p1_true_heading_deg']:g}°，连续 {terminal['p1_true_dwell_s']:g} s 且轮速 ≤{terminal['p1_max_wheel_rpm']:g} RPM。"
                f"P5 公开定位门槛为 {1000*terminal['p5_public_position_m']:g} mm，独立真实验收为 {1000*terminal['p5_true_position_m']:g} mm、{terminal['p5_true_heading_deg']:g}°，连续 {terminal['p5_true_dwell_s']:g} s 且轮速 ≤{terminal['p5_max_wheel_rpm']:g} RPM，回正并释放控制。"]
    lines+=["","## 预算与模型","",f"预算 {proto['wall_limit_s']/3600:g} 小时，最多 {proto['maximum_slots']} 槽。已闭合命令的墙钟并集为 {wall/60:.1f} 分钟，另有 {sum(r['end_ns'] is None for r in cmds)} 个命令缺少结束回执。"
              +" [命令与分项墙钟](command-times.csv)"]
    if status.get("total_elapsed_s") is not None:
        lines+=["",f"从正式启动到结算共 {hours(status['total_elapsed_s'])}（{status['total_elapsed_s']:.1f} s）。按命令并集分列，训练及拟合 {hours(summary['stages_wall_s']['train'])}，评测含重试 {hours(summary['stages_wall_s']['evaluation'])}。其余时间包括调度及命令间隔。"]
    choice=root/"second-seed-decision.json"
    if choice.is_file():
        d=read(choice);margin=proto["second_seed_margin"];want=margin*d["first_wall_s"]+d["eval_reserve_s"]
        lines+=["",f"第二种子决策时剩余 {hours(d['remaining_s_at_decision'])}。按首轮墙钟 {hours(d['first_wall_s'])} × {margin:.2f}，再加留出预留 {hours(d['eval_reserve_s'])}，共需 {hours(want)}。"
                +("第二种子获准启动。" if d["admit"] else "预算门槛未达到，登记的第二种子未启动。")]
    recovery=root/"transfer-world-recovery.json"
    if cov and recovery.is_file():
        d=read(recovery); records={str(Path("paired-evaluation")/x["trace"]) for x in cov["infrastructure_attempts"]}
        if d["frozen_eval_sha256"]!=cov["evaluation_freeze_sha256"] or not set(d["infrastructure_records"]).issubset(records):
            raise ValueError("recovery receipt does not match the frozen split and attempt ledger")
        group=[x for x in cov["infrastructure_attempts"] if str(Path("paired-evaluation")/x["trace"]) in d["infrastructure_records"]]
        observed={case_id(r):r for r in rows}
        recovered=[x for x in group if case_id(x) in observed and int(observed[case_id(x)]["attempt"])>x["attempt"]]
        lines+=["",f"−40° 生成 world 缺失造成 {len(group)} 次启动失败。恢复后按相同方法、初角、路线及种子完成 {len(recovered)} 个重放，基础设施事件单列。"
                f"重放场景种子为 {', '.join(str(x['seed']) for x in recovered)}。 [恢复回执](receipts/transfer-world-recovery.json)"]
    if train:
        cnt=Counter((r["method"],r["variant"],r["train_seed"]) for r in train)
        lines+=["",f"训练端登记 {len(train)} 个已结算物理回合，合计 {sum(float(r['elapsed_s']) for r in train):.1f} 仿真秒。"
                +" [逐训练回合与真值回执](training-episodes.csv)","","| 方法 | 变体 | 初始化 | 已结算回合 |","|---|---|---:|---:|"]
        lines += [f"| {m} | {v} | {s} | {n} |" for (m,v,s),n in sorted(cnt.items())]
    else:lines+=["","本次成稿未载入训练逐回合 CSV。"]
    frozen_onnx=[m for m in fitted if m["format"]=="onnx" and m["role"]=="frozen"]
    lines+=["",f"登记模型中有 {len(frozen_onnx)} 个冻结 ONNX。索引列出原生检查点、部署载荷、SHA256 和 127 个非空动作掩码的一致性回执。"
              " 冻结部署包按原有层级随报告提供。固定控制器按动作标识登记，规划器按模型描述与载荷清单登记。 [模型与部署索引](models.csv)"]
    lines+=["","## 配对留出结果",""]
    if stats:
        lines+=["二元结果报告发生率，连续量报告 IQM。方括号为 10,000 次配对重采样的 95% 区间。"
                "训练初始化和各初始舵角布局内的场景分别有放回抽样。各方法、两条路线共用抽样索引，静态控制器每个物理场景只计一次。"
                "方法差取同一次抽样中两个统计量的差值。 [分路线、初角、两两差值与有效重采样数](intervals.csv)"]
    else:
        lines+=["下表只列目前实收的计数，缺测场景保持空缺。正式配对差值与区间须等注册矩阵完整。"]
    lines+=["","| 路线 | 方法 | 实收/登记 | 成功/实收 | 完赛率 [95% CI] | 仅成功耗时 s [95% CI] | 全尝试封顶时间 s [95% CI] | 真终距 mm [95% CI] |",
            "|---|---|---:|---:|---|---|---|---|"]
    for route in routes:
        for m in methods:
            obs=[r for r in rows if r["method"]==m and int(r["route_angle"])==route]
            n=len(obs);needed=sum(x[0]==m for x in pairs)*len(split["scenarios"]) if plan else None
            e=stats["routes"][str(route)]["methods"][m] if stats else {}
            lines.append(f"| {route}° | {m} | {n}/{needed if needed is not None else '—'} | {sum(r['reason']=='success' for r in obs)}/{n} | "
                         + " | ".join(view(e.get(k)) for k in ("success","successful_elapsed_s","capped_elapsed_s","true_p5_mm"))+" |")
    if rows:
        plot(out,methods,routes,rows,stats)
        lines+=["","![逐路线实收完赛率](completion.png)","","![各方法逐回合物理终距](terminal-p5.png)","",
                "终距图中每个点为一个真实物理终局。绿圆表示完成，橙叉表示其他终局，虚线标出 50 mm。横轴在 50 mm 外使用对数刻度。"]
    if stats:
        lines+=["","### 核心方法的同场景差值","",
                "| 路线 | 比较方向 | 完赛率差 [95% CI] | 封顶时间差 s [95% CI] | 真终距差 mm [95% CI] |",
                "|---|---|---|---|---|"]
        for angle in routes:
            for pair,measures in stats["routes"][str(angle)]["paired_differences"].items():
                if any(pair==f"{left} minus {right}" for left,right in (("M1","B4"),("M2","B4"),("M2","B5"),("M1","M1-no-residual"),("M2","M2-no-steer"),("M2","M1"))):
                    lines.append(f"| {angle}° | {pair.replace(' minus ',' − ')} | "+" | ".join(view(measures[k]) for k in ("success","capped_elapsed_s","true_p5_mm"))+" |")
    if cov:
        lines+=["","## 安全与失败","","| 路线 | 方法 | 超时 | 碰撞 | 落翼 | 提前完成 | H16 故障 | P5 保护中止 | 原始 / 下发 / 实测最大跳变 ° |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for angle in routes:
            for m in methods:
                obs=[r for r in rows if r["method"]==m and int(r["route_angle"])==angle]; hist=Counter(r["reason"] for r in obs)
                jumps=[max((float(r[k]) for r in obs if r[k]!=""),default=None) for k in ("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg")]
                lines.append(f"| {angle}° | {m} | "+" | ".join(str(hist[k]) if obs else "—" for k in ("timeout","collision","off_wing","early_finish","h16_fault"))
                             +f" | {sum(r['p5_exit_result']=='protected_abort' for r in obs) if obs else '—'} | "+" / ".join(map(value,jumps))+" |")
        lines+=["","三组跳变取已测回合的绝对峰值，单位为机械角度。原始请求只在相邻两拍均有效时计数。原始可比率、每轮与任一轮超过 0.15 rad 的累计秒数、最小净空、四轮接触率、模式切换与保护干预均可逐例核查。"
                " P5 保护是退出流程的附加标记，可与终止原因重合。 [逐情景原始量及缺测身份](per-scenario.csv) · [原生 1 ms 评分、B2 三组 20 ms 舵角轨迹](episode-evidence.csv) · [失败轨迹与基础设施回执](failures.csv)"]
    if stats:
        by_method=summary["methods"]
        comparisons=[]
        for m in ("B1","B2","B3","B4","B5","M1","M2","M1-no-residual","M2-no-steer"):
            v=by_method.get(m)
            if v:comparisons.append(f"{m} {v['success']}/{v['episodes']}")
        lines+=["","每种部署配置在各线上使用同一组登记场景。完赛数为 "+"，".join(comparisons)+"。"]
        lead=[]
        for a in routes:
            estimates=stats["routes"][str(a)]["paired_differences"]
            if all(k in estimates for k in ("M1 minus B4","M2 minus B4")):
                lead.append(f"{a}° 上 M1 和 M2 相对 B4 分别为 "
                            + "、".join(f"{estimates[k]['capped_elapsed_s']['point']:+.2f} s"
                                       for k in ("M1 minus B4","M2 minus B4")))
        if lead:
            lines+=["","按全尝试封顶耗时比较，"+"。".join(lead)+"。正差表示该组方法的 IQM 耗时更长，其中失败统一计 135 s。"]
        if all(m in by_method for m in ("M1","M2")):
            parts=[]
            for m in ("M1","M2"):
                v=by_method[m]
                parts.append(f"{m} 在 {v['terminal_within_50mm']}/{v['episodes']} 个终局距 P5 ≤50 mm，"
                             f"{v['p5_exit_not_started']}/{v['episodes']} 个终局尚未启动退出回正")
            lines+=["","。".join(parts)+"。这些计数可区分终点附近超时与停在远处的样本。"
                    "消融结果的适用范围是本次训练种子与共同场景。"]
    if cov and rows:
        lines+=["","### 换模、停车与物理安全","",
                "每行对应一法一路线。换模和多余停车取全尝试 IQM。净空和接触取组内最差值，舵角超差取任一轮单回合最长累计时长。各指标的配对区间见统计表。",
                "","| 路线 | 方法 | 换模 IQM（次） | 多余停车 IQM（次） | 最小净空 mm | 最低四轮接触率 | 最长超差 s |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for angle in routes:
            for m in methods:
                obs=[r for r in rows if r["method"]==m and int(r["route_angle"])==angle]
                e=stats["routes"][str(angle)]["methods"][m] if stats else {}
                fields=[value(e[k]["point"]) if e else "—" for k in ("mode_changes","extra_stops")]
                if obs:fields.extend([f"{1000*min(float(r['min_clearance_m']) for r in obs):.1f}",
                        f"{min(float(r['four_wheel_contact_fraction']) for r in obs):.3%}",
                        f"{max(float(r['tracking_excess_s']) for r in obs):.3f}"])
                else:fields.extend(["—","—","—"])
                lines.append(f"| {angle}° | {m} | "+" | ".join(fields)+" |")
        low=summary["low_contact_by_route"]
        lines+=["",f"独立评分查到 {summary['below_50mm_clearance']}/{len(rows)} 个回合的最小净空低于 50 mm 软阈值。"
                f"四轮同时接触率低于 95% 的共有 {sum(low.values())}/{len(rows)} 个回合（"
                + "，".join(f"{angle}° 为 {n} 个" for angle,n in low.items())+
                f"），单回合最低 {summary['minimum_four_wheel_contact_fraction']:.3%}。"]
        native=summary["native"]
        if native["counted_steps"]:
            lines+=["",f"逐毫秒共评分 {native['counted_steps']:,} 帧，缺 {native['missing_steps']:,} 帧。四轮同时接触 {native['four_wheel_steps']:,} 帧"
                    f"（{native['four_wheel_steps']/native['counted_steps']:.5%}）。"]
        if native["body_wing_steps"] is not None:
            touched=[f"{r['method']} {r['route_angle']}°/{r['seed']}（{r['native_body_wing_steps']/1000:.3f} s）"
                     for r in percase if r["native_body_wing_steps"]>0]
            lines+=["",f"业务碰撞终止共 {summary['outcomes'].get('collision',0)} 次。非轮系车体触翼累计 {native['body_wing_steps']/1000:.3f} s，"
                    +("涉及 "+"、".join(touched)+"。" if touched else "逐帧记录均为零。")]
        t=summary["max_tracking_excess_s"]
        if max(t.values())==0:
            lines+=["",f"{len(rows)} 个回合的 FL、FR、RL、RR 及任一轮 >0.15 rad 累计超差均为 0 s。"]
        b=summary["b2"]
        if b["control_intervals"]:
            j=[b[k] for k in ("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg")]
            lines+=["","B2 的原始 SDK 请求、下发参考、实测反馈最大相邻跳变分别为 "
                    +"、".join("缺测" if v is None else f"{v:.3f}°" for v in j)
                    +f"。原始请求有 {b['raw_comparable_intervals']:,}/{b['control_intervals']:,} 个可比相邻区间。"]
        early=[r for r in percase if r["reason"]=="early_finish"]
        if early:
            lines+=["","提前报到的原生终局为 "+"；".join(f"{r['method']} {r['route_angle']}°/{r['seed']} 终距 {float(r['true_p5_mm']):.3f} mm，"
                    f"P1 真值{'已通过' if r['true_p1_reached'] else '未通过'}，P5 {'已回正并释放控制' if r['p5_exit_result']=='centered_and_released' else r['p5_exit_result']}" for r in early).replace("；","。")+"。"
                    " 完赛要求同时满足进场和巡检终局。仅凭末帧接近 P5 无法通过该验收。"]
    lines+=["","## 复现与原始证据","",
            f"P5 终距按精确终止时刻的真实底盘水平位置到注册 P5 的欧氏距离计算，单位 mm。失败回合也记录实测终距，失败封顶时间记 135 s。"]
    receipts=report_receipts(root,out,plan,cov,stats)
    lines+=[""," · ".join(link(p.name,p,out) for p in receipts)+" · [验收摘要](summary.json) · [证据 SHA256](evidence-sha256.csv)"]
    lines+=reproduction(root,out)
    report=out/"REPORT.md"
    report.write_text("\n".join(lines),encoding="utf-8")
    files=sorted(p for p in out.rglob("*") if p.is_file())
    csvout(out/"evidence-sha256.csv",[dict(path=rel(p,out),bytes=p.stat().st_size,sha256=digest(p)) for p in files],["path","bytes","sha256"])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("output",type=Path);p.add_argument("--training-csv",type=Path)
    a=p.parse_args();print(build(a.run,a.output,a.training_csv))
