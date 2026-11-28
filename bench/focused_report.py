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
        for f,h in files.items():identical(child(path.parent,f),h)
        record=dict(method=method,train_seed=seed,format=m["kind"],role="frozen",manifest=rel(path,out),
                    manifest_sha256=plan["sha256"][name],payload=rel(child(path.parent,entry),out) if entry else None,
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
    if len(seeds)<2:lines.append("训练种子间方差尚无法估计。" if len(seeds)==1 else "学习方法的独立初始化尚未完成。")
    terminal=proto.get("terminal_acceptance",{})
    if terminal:
        lines+=["",f"P1 真值门槛为 {1000*terminal['p1_true_position_m']:g} mm、{terminal['p1_true_heading_deg']:g}°，连续 {terminal['p1_true_dwell_s']:g} s 且轮速 ≤{terminal['p1_max_wheel_rpm']:g} RPM。"
                f"P5 公开定位门槛为 {1000*terminal['p5_public_position_m']:g} mm，独立真实验收为 {1000*terminal['p5_true_position_m']:g} mm、{terminal['p5_true_heading_deg']:g}°，连续 {terminal['p5_true_dwell_s']:g} s 且轮速 ≤{terminal['p5_max_wheel_rpm']:g} RPM，回正并释放控制。"]
    lines+=["","## 预算与模型","",f"预算 {proto['wall_limit_s']/3600:g} 小时，最多 {proto['maximum_slots']} 槽。已闭合命令的墙钟并集为 {wall/60:.1f} 分钟，另有 {sum(r['end_ns'] is None for r in cmds)} 个命令缺少结束回执。"
              +" [命令与分项墙钟](command-times.csv)"]
    if train:
        cnt=Counter((r["method"],r["variant"],r["train_seed"]) for r in train)
        lines+=["",f"训练端登记 {len(train)} 个已结算物理回合，合计 {sum(float(r['elapsed_s']) for r in train):.1f} 仿真秒。"
                +" [逐训练回合与真值回执](training-episodes.csv)","","| 方法 | 变体 | 初始化 | 已结算回合 |","|---|---|---:|---:|"]
        lines += [f"| {m} | {v} | {s} | {n} |" for (m,v,s),n in sorted(cnt.items())]
    else:lines+=["","本次成稿未载入训练逐回合 CSV。"]
    frozen_onnx=[m for m in fitted if m["format"]=="onnx" and m["role"]=="frozen"]
    lines+=["",f"登记模型中有 {len(frozen_onnx)} 个冻结 ONNX。索引列出原生检查点、部署载荷、SHA256 和 127 个非空动作掩码的一致性回执。"
              " 固定控制器按动作标识登记，规划器按模型描述与载荷清单登记。 [模型与部署索引](models.csv)"]
    lines+=["","## 配对留出结果",""]
    if stats:
        lines+=["二元结果报告发生率，连续量报告 IQM。方括号为 10,000 次配对重采样的 95% 区间。"
                "训练初始化和各初始舵角布局内的场景分别有放回抽样。各方法、两条路线共用抽样索引，静态控制器每个物理场景只计一次。"
                "方法差取同一次抽样中两个统计量的差值。 [分路线、初角、两两差值与有效重采样数](intervals.csv)"]
    else:
        lines+=["下表只列目前实收的计数，缺测场景保持空缺。正式配对差值与区间须等注册矩阵完整。"]
    lines+=["","| 路线 | 方法 | 实收/登记 | 成功/实收 | 完赛率 [95% CI] | 全尝试封顶时间 s [95% CI] | 真终距 mm [95% CI] |",
            "|---|---|---:|---:|---|---|---|"]
    for route in routes:
        for m in methods:
            obs=[r for r in rows if r["method"]==m and int(r["route_angle"])==route]
            n=len(obs);needed=sum(x[0]==m for x in pairs)*len(split["scenarios"]) if plan else None
            e=stats["routes"][str(route)]["methods"][m] if stats else {}
            lines.append(f"| {route}° | {m} | {n}/{needed if needed is not None else '—'} | {sum(r['reason']=='success' for r in obs)}/{n} | "
                         + " | ".join(view(e.get(k)) for k in ("success","capped_elapsed_s","true_p5_mm"))+" |")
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
    lines+=["","## 复现与原始证据","",
            f"P5 终距按精确终止时刻的真实底盘水平位置到注册 P5 的欧氏距离计算，单位 mm。失败回合也记录实测终距，失败封顶时间记 135 s。"]
    keys=["focus-protocol.json","teacher-release.json","execution-lock.json","clock.json","status.json","second-seed-decision.json"]
    if plan:keys+=["evaluation-freeze.json"]
    if cov:
        keys+=["evaluation-coverage.json",cov["per_scenario_csv"]]
        if cov["source_ledger_sha256"]:keys.append(cov["source_ledger"])
    if stats:keys.append("focused-statistics.json")
    links=[(root/k) for k in keys if (root/k).is_file()]
    lines+=[""," · ".join(link(p.name,p,out) for p in links)+ " · [证据 SHA256](evidence-sha256.csv)",""]
    report=out/"REPORT.md"
    report.write_text("\n".join(lines),encoding="utf-8")
    files=[*links,*sorted(p for p in out.iterdir() if p.is_file())]
    csvout(out/"evidence-sha256.csv",[dict(path=rel(p,out),bytes=p.stat().st_size,sha256=digest(p)) for p in files],["path","bytes","sha256"])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("output",type=Path);p.add_argument("--training-csv",type=Path)
    a=p.parse_args();print(build(a.run,a.output,a.training_csv))
