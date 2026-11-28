"""Produce the final Chinese report only from a complete, frozen physical tournament."""
import csv
from collections import Counter
import math
import os
import json
from pathlib import Path

from .evaluation import COMPARISONS, METHODS, STATIC, WHEELS, coverage, identity
from .tournament import B5_VARIANTS, M2_VARIANTS, PROTOCOL, RELEASE, digest_file
from .tournament_selection import verify_freeze


def read(path):
    return json.loads(path.read_bytes())


def budget(root):
    cfg=read(PROTOCOL)
    groups=[]
    for seed in cfg["training"]["seeds"]:
        t=cfg["training"]
        n5=t["demonstrations"]+t["dagger_rounds"]*t["dagger_episodes_per_round"]
        for method,variants,expected in [("b5",B5_VARIANTS,n5),("m2",M2_VARIANTS,t["m2_episodes"])]:
            for variant in variants:
                base=root/"learning"/method/variant/str(seed)
                meta=read(base/"training.json")
                ledger=base/"episodes.jsonl"
                rows=[json.loads(line) for line in ledger.read_text().splitlines()]
                if (len(rows)!=expected or meta["method"]!=method or meta["source"]!="gazebo" or meta["angle"]!=-30 or meta["seed"]!=seed
                        or meta["variant"]!=variant or digest_file(ledger)!=meta["ledger_sha256"]):
                    raise ValueError(f"incomplete training budget at {base}")
                ids={r["assignment"]["id"] for r in rows}
                if ids!=set(range(expected)) or any(r["source"]!="gazebo" for r in rows):
                    raise ValueError("invalid physical episode registration")
                steps=sum(r["steps"] for r in rows)
                teacher=sum(r["teacher_steps"] for r in rows)
                if not 0<=teacher<=steps:raise ValueError(f"invalid expert step count in {ledger}")
                groups.append(dict(method=method,variant=variant,seed=seed,episodes=len(rows),steps=steps,
                                 sim_s=sum(r["sim_s"] for r in rows),
                                 expert_calls=steps if method=="b5" else teacher,expert_actions=teacher,
                                 ledger=str(ledger.relative_to(root)),sha256=digest_file(ledger)))
        fit=read(root/"m1-models"/str(seed)/"fit.json")
        rows=fit["episodes"]
        expected=t["m1_episodes"]
        if fit["kind"]!="m1" or fit["train_seed"]!=seed or len(rows)!=expected or {r["episode"] for r in rows}!=set(range(expected)):
            raise ValueError("incomplete M1 episode assignment")
        groups.append(dict(method="m1",variant="shared",seed=seed,episodes=len(rows),steps=sum(r["steps"] for r in rows),
                           sim_s=sum(r["sim_s"] for r in rows),expert_calls=sum(r["expert_calls"] for r in rows),
                           expert_actions=sum(r["expert_calls"] for r in rows),
                           ledger=f"m1-models/{seed}/fit.json",sha256=digest_file(root/f"m1-models/{seed}/fit.json")))
    if sum(r["episodes"] for r in groups)!=cfg["training_episode_budget"]:
        raise ValueError("wrong aggregate physical training budget")
    return groups


def show(estimate,scale=1.,digits=2,*,reps):
    point,ci,n=estimate["point"],estimate["ci95"],estimate["defined_resamples"]
    if type(n) is not int or not 0<=n<=reps:
        raise ValueError("invalid count of defined resamples")
    if point is None:
        if ci is not None or n:raise ValueError("undefined estimate has a confidence interval")
        return f"无样本（0/{reps}）"
    if not math.isfinite(point):raise ValueError("invalid point estimate")
    prefix=f"{scale*point:.{digits}f}"
    if not n:
        if ci is not None:raise ValueError("interval without finite resamples")
        return f"{prefix}（区间无样本）"
    if (not isinstance(ci,list) or len(ci)!=2 or not all(math.isfinite(v) for v in ci) or ci[0]>ci[1]):
        raise ValueError("invalid percentile interval")
    note="" if n==reps else f"（{n}/{reps}）"
    return f"{prefix} [{scale*ci[0]:.{digits}f}, {scale*ci[1]:.{digits}f}]{note}"


def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]+["---:"]*(len(headers)-1))+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])


def csv_file(path,headers,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=headers);w.writeheader();w.writerows(rows)


def chart(output, strata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axs=plt.subplots(1,2,figsize=(12,7),sharey=True,layout="constrained")
    for ax,metric,label,unit in zip(axs,("success","capped_elapsed_s"),("Completion","All-attempt cycle time"),("%","s")):
        for offset,angle,color in ((-.12,-30,"#0c7490"),(.12,-40,"#ab5528")):
            data=[strata[f"route_{angle}"][m][metric] for m in METHODS]
            v=np.array([d["point"] for d in data])
            limits=np.array([d["ci95"] for d in data]);scale=100 if unit=="%" else 1
            y=np.arange(len(METHODS))+offset
            ax.hlines(y,limits[:,0]*scale,limits[:,1]*scale,color=color,lw=1.7)
            ax.plot(v*scale,y,"o",color=color,ms=4,label=f"{angle} degrees")
        ax.set(xlabel=f"{label} ({unit})",yticks=np.arange(len(METHODS)),yticklabels=METHODS)
        ax.grid(axis="x",alpha=.25)
        ax.legend()
    axs[0].invert_yaxis()
    fig.savefig(output,dpi=180)
    plt.close(fig)



MOTION=("successful_elapsed_s","capped_elapsed_s","four_wheel_contact_fraction","min_clearance_m")
OUTCOME=("success","timeout","collision","off_wing","h16_fault","early_finish","p5_protected_abort")
STEER=("tracking_excess_s",*(f"tracking_excess_{w}_s" for w in WHEELS))
JUMPS=("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg","raw_pair_fraction")
INTERVENTION=("mode_changes","extra_stops","shield_interventions","public_guard_holds","public_caution_ticks")
OUTCOME_LABELS=("完赛","超时","碰撞","落翼","H16 故障","提前完成","P5 保护中止")


def relative_file(base,name):
    p=(base/name).resolve(strict=True)
    p.relative_to(base.resolve())
    if not p.is_file():raise ValueError(f"missing file {name}")
    return p


def verify_inputs(root,cfg,stats,rows):
    held=root/"heldout"
    ledger=[json.loads(line) for line in (held/"ledger.jsonl").read_text().splitlines() if line.strip()]
    physical,counts=coverage(ledger,cfg,artifact_root=held)
    registered={identity(r):r for r in rows}
    if (counts!=stats["coverage"] or not counts["complete"] or len(rows)!=cfg["official_test_episodes"]
            or len(registered)!=len(rows) or physical!=registered or stats["repeat_count"]!=cfg["training"]["paired_resamples"]
            or stats["bootstrap_seed"]!=cfg["training"]["bootstrap_seed"]):
        raise ValueError("physical ledger, scenario index, budget or bootstrap registration disagree")
    with (held/"per-scenario.csv").open(newline="") as f:
        keys=[(r["method"],int(r["train_seed"]) if r["train_seed"] else None,int(r["route_angle"]),r["layout"],int(r["seed"])) for r in csv.DictReader(f)]
    if len(keys)!=len(registered) or set(keys)!=set(registered):raise ValueError("per-scenario CSV does not match ledger")
    frozen={f"{r['method']}/{r['train_seed'] or 'static'}":r["sha256"] for r in read(root/"model-freeze.json")["bundles"]}
    signed=read(root/"deployment/verified.json")
    boundary=relative_file(root,signed["path"])
    isolation=read(boundary)
    if (digest_file(boundary)!=signed["sha256"] or isolation["passed"] is not True or isolation["models_sha256"]!=frozen):
        raise ValueError("per-model deployment evidence does not match frozen policy hashes")
    index=[]
    for row in rows:
        file=relative_file(held,row["trace"])
        if read(file)!={k:v for k,v in row.items() if k!="attempt"}:raise ValueError(f"episode archive disagrees with ledger {file}")
        proof=relative_file(held,row["native_proof"]);native=read(proof)
        data=relative_file(proof.parent,native["source"])
        denominator=native["counted_steps"]
        if (native["epoch"]!=row["generation"] or denominator!=row["physics_steps"] or native["missing_steps"]!=0
                or denominator!=round(row["elapsed_s"]*1000)
                or not math.isclose(native["four_wheel_steps"]/denominator,row["four_wheel_contact_fraction"])
                or row["manifest_sha256"]!=frozen[f"{row['method']}/{row['train_seed'] or 'static'}"]):
            raise ValueError(f"physical scoring window or actor mismatch {file}")
        failed=row["reason"]!="success"
        if failed!=bool(row["failure_trace"]):raise ValueError("outcome and failure trace disagree")
        stream=relative_file(held,row["failure_trace"]) if failed else None
        steer=relative_file(held,row["steering_trace"]) if row.get("steering_trace") else None
        if row["method"]=="B2" and steer is None:raise ValueError("B2 full 20 ms steering trace is missing")
        index.append(dict(method=row["method"],train_seed=row["train_seed"],route_angle=row["route_angle"],
                          layout=row["layout"],seed=row["seed"],reason=row["reason"],
                          summary=str(file.relative_to(root)),summary_sha256=digest_file(file),
                          native_proof=str(proof.relative_to(root)),native_proof_sha256=digest_file(proof),
                          native_data=str(data.relative_to(root)),native_archive_sha256=native["source_sha256"],
                          failure_decisions=str(stream.relative_to(root)) if failed else "",
                          steering_trace=str(steer.relative_to(root)) if steer else "",
                          steering_trace_sha256=digest_file(steer) if steer else ""))
    return index,boundary


def printable(d,keys,reps):
    return [show(d[k],100.,1,reps=reps) if k in OUTCOME or k in ("four_wheel_contact_fraction","raw_pair_fraction")
            else show(d[k],1.,3 if k=="min_clearance_m" else 2,reps=reps) for k in keys]


def detailed_tables(label,metrics,rows,reps):
    groups={m:[r for r in rows if r["method"]==m] for m in METHODS}
    if any(not data for data in groups.values()):raise ValueError("missing method in reporting stratum")
    sections=["## "+label]
    groupspec=[("物理回合与终局发生率（%）",OUTCOME,OUTCOME_LABELS),
               ("任务耗时、支承与净空",MOTION,("成功用时 s","全尝试用时 s","四轮支承 %","最小净空 m")),
               ("每回合舵角超差累计时长（s）",STEER,("任一轮","左前","右前","左后","右后")),
               ("每回合单拍最大机械跳变与原始请求覆盖",JUMPS,("原始 °","下发 °","实测 °","原始可比拍占比 %")),
               ("换模、停稳与公开保护",INTERVENTION,("换模次","额外停稳次","动作拦截次","保持停车拍","低速谨慎拍"))]
    for title,keys,labels in groupspec:
        counts=keys==OUTCOME
        head=["方法"]+(["实际回合"] if counts else [])+list(labels)
        body=[[m]+([len(groups[m])] if counts else [])+printable(metrics[m],keys,reps) for m in METHODS]
        sections.extend(["### "+title,table(head,body)])
    observed=[]
    for m,data in groups.items():
        raw=[r["max_raw_request_jump_deg"] for r in data if r["max_raw_request_jump_deg"] is not None]
        actual=sum(r["raw_comparable_intervals"] for r in data)
        total=sum(r["control_intervals"] for r in data)
        observed.append([m,f"{len(raw)}/{len(data)}",f"{actual}/{total}",f"{actual/total:.1%}",
                         f"{max(raw):.3f}" if raw else "无可比拍",
                         f"{max(r['max_reference_jump_deg'] for r in data):.3f}",
                         f"{max(r['max_actual_jump_deg'] for r in data):.3f}"])
    sections.extend(["### 实测覆盖计数与样本峰值",
                     table(("方法","有原始对的回合","原始对/控制拍","拍覆盖率","原始峰值 °","下发峰值 °","机械实测峰值 °"),observed)])
    return sections


def interval_csv(stats):
    reps=stats["repeat_count"]
    output=[]
    scopes={"pooled":stats["estimates"],**stats["stratified_estimates"]}
    for scope,series in scopes.items():
        for label,data in series.items():
            for metric,v in data.items():
                show(v,reps=reps)
                low,high=v["ci95"] or (None,None)
                output.append(dict(scope=scope,method_or_contrast=label,metric=metric,point=v["point"],
                                   low95=low,high95=high,defined_resamples=v["defined_resamples"],total_resamples=reps))
    return output


def write_report(root):
    root=Path(root).resolve()
    verify_freeze(root)
    cfg=read(PROTOCOL)
    stats=read(root/"heldout/statistics.json");rows=read(root/"heldout/per-scenario.json")
    groups=budget(root)
    proof,boundary=verify_inputs(root,cfg,stats,rows)
    reps=stats["repeat_count"]
    out=root/"report";out.mkdir(exist_ok=True)
    csv_file(out/"training-budget.csv",list(groups[0]),groups)
    csv_file(out/"physical-evidence.csv",list(proof[0]),proof)
    intervals=interval_csv(stats)
    csv_file(out/"paired-intervals.csv",list(intervals[0]),intervals)
    strata=stats["stratified_estimates"]
    chart(out/"paired-results.png",strata)
    b=read(RELEASE)
    infra=sum(stats["coverage"]["infra_attempts"].values())
    base=read(root/"registration.json")
    scenarios=cfg["training"]["held_out"]
    seeds=cfg["training"]["seeds"]
    choices=read(root/"selection-results.json")
    selected=sum(len(r["scores"]) for r in choices)*len(base["selection_scenarios"])
    cal=read(root/"planning-models/fit.json")
    train_rows=[[method,variant,sum(g["episodes"] for g in groups if (g["method"],g["variant"])==(method,variant)),
                 f"{sum(g['sim_s'] for g in groups if (g['method'],g['variant'])==(method,variant)):,.1f}",
                 sum(g["steps"] for g in groups if (g["method"],g["variant"])==(method,variant)),
                 sum(g["expert_calls"] for g in groups if (g["method"],g["variant"])==(method,variant)),
                 sum(g["expert_actions"] for g in groups if (g["method"],g["variant"])==(method,variant))]
                for method,variant in dict.fromkeys((g["method"],g["variant"]) for g in groups)]
    train_rows.append(["合计","",sum(g["episodes"] for g in groups),f"{sum(g['sim_s'] for g in groups):,.1f}",
                       sum(g["steps"] for g in groups),sum(g["expert_calls"] for g in groups),sum(g["expert_actions"] for g in groups)])
    sections=["# 门禁 B 联合验收报告",
        f"已完成 {len(METHODS)} 个方法配置、{len(rows):,} 个配对物理回合，正式留出使用 45 份冻结发布物。签署底座为 {base['baseline']}，SDK 为 {b['sdk_release'][:8]}。三槽底座 RTF 实测为 {b['business_rtf']:.3f}×。",
        "![两条路线的完赛率和全尝试用时](paired-results.png)",
        "## 采集与训练预算",
        f"训练均在 −30° 进行。{len(seeds)} 个初始化共采集 {sum(g['episodes'] for g in groups):,} 个物理训练回合。B4 的 {len(cal['episodes'])} 个标定回合单列；六个固定选型情景累计运行 {selected} 个候选回合。B5-BC 复用已采示范，M1 耗时代理消融复用同一个训练集。正式留出覆盖 {len(scenarios)} 组场景种子及其登记初角，在两条路线上重复。留出另记录 {infra} 次基础设施失败，逐次保留原始记录。",
        table(["训练方法","变体","实际回合","仿真秒","决策次数","专家查询次数","实际执行专家动作次数"],train_rows),
        "各种子明细包含实际回合、专家查询/执行及输入台账摘要。[训练预算明细](training-budget.csv) · [独立选型结果](../selection-results.json) · [模型冻结清单](../model-freeze.json) · [部署负测](../deployment/verified.json)",
        "## 统计口径",
        f"每种方法的完赛、超时、碰撞、落翼、H16 故障和提前完成按互斥的真实终局计数。P5 保护中止是可与终局重叠的独立标志，分母为全部物理尝试。成功用时只覆盖完赛回合；全尝试用时将业务失败记为 135 s。其余有效连续量使用 rliable IQM。",
        f"共 {reps:,} 次配对 bootstrap，随机种子 {stats['bootstrap_seed']}。每次先抽训练初始化，再按登记初角在各层内抽场景种子。抽样索引在各方法及两条路线间共享。静态方法每组场景只计一次。区间采用 2.5% 和 97.5% 分位数；条件指标出现缺测时，单元格给出有定义的重采样数。表中的 95% 区间为逐项区间，未校正多重比较。[各估计及有效重复数](paired-intervals.csv)",
        "每轮按 20 ms 控制拍累计实际舵角与该拍下发参考相差严格超过 0.15 rad 的时长；任一轮按时间并集累计。原始请求跳变只使用连续两拍都有 SDK 原始目标的区间，真实机械角和下发角按相邻控制拍计算。B2 每个回合的 steering_trace 保留每 20 ms 四轮原始请求、生效参考与机械实测角，可逐拍重算。四轮同时支承以 1 ms 原生物理步为分母。最小净空取柱体几何距离与离散翼缘保守下界的较小值。[原生取证与失败轨迹索引](physical-evidence.csv)"]
    extra=["# 逐路线、逐初角的终局与机械安全指标",
           "各单元格为点估计与 95% 配对重采样区间。连续量用 IQM，发生率用比例。每回合先取单拍峰值，再计算组间 IQM。单列的所有观察峰值和覆盖计数列出实际观察值。"]
    for angle in cfg["training"]["routes"]:
        key=f"route_{angle}";title=f"{angle}° "+("主路线" if angle==-30 else "迁移路线")
        data=[r for r in rows if r["route_angle"]==angle]
        metrics=strata[key]
        sections+=["## "+title,table(("方法","物理回合","完赛 %","碰撞 %","落翼 %","成功用时 s","全尝试用时 s"),
                  [[m,sum(r["method"]==m for r in data),*printable(metrics[m],("success","collision","off_wing",
                                                               "successful_elapsed_s","capped_elapsed_s"),reps)] for m in METHODS])]
        sections+=["### 预登记配对差值",
            table(("左侧方法 − 右侧方法","完赛率差（百分点）","全尝试用时差（秒）"),
                  [[f"{a} − {other}",*printable(metrics[f"{a} minus {other}"],("success","capped_elapsed_s"),reps)]
                   for a,other in COMPARISONS])]
        extra+=detailed_tables(title,metrics,data,reps)
        for layout,word in (("parallel","平行初角"),("diagonal","对角初角")):
            extra+=detailed_tables(title+"，"+word,strata[f"{key}_{layout}"],[r for r in data if r["layout"]==layout],reps)
    support=[]
    for angle in cfg["training"]["routes"]:
        for layout,label in (("parallel","平行"),("diagonal","对角")):
            for method in ("M1","M2"):
                diff=strata[f"route_{angle}_{layout}"][method+" minus B4"]
                def interpretation(key,larger_better):
                    ci=diff[key]["ci95"]
                    if ci is None or diff[key]["defined_resamples"]!=reps:return "有效配对不足"
                    if ci[0]>0:return "主法较优" if larger_better else "B4 较优"
                    if ci[1]<0:return "B4 较优" if larger_better else "主法较优"
                    return "区间含零"
                support.append([angle,label,method,show(diff["success"],100.,1,reps=reps),interpretation("success",True),
                                show(diff["capped_elapsed_s"],reps=reps),interpretation("capped_elapsed_s",False)])
    sections+=["## 相对三步标定搜索的支持范围",
               "下表限于实际评测的两条路线、两种初角和登记种子。完赛率越高越好，全尝试用时越低越好。零位于区间内时，这一层的配对数据不足以确定优劣。",
               table(("路线 °","初角","主法","完赛率差（百分点）","方向","全尝试用时差 s","方向"),support)]
    failures=Counter(r["reason"] for r in rows)
    p5=Counter(r["p5_exit_result"] for r in rows)
    sections+=["## 终局与复核",
        table(("真实终局","物理回合"),[(name,failures[name]) for name in ("success","timeout","collision","off_wing","h16_fault","early_finish")]),
        table(("P5 自动退出情况","物理回合"),sorted(p5.items())),
        "[各路线与初角的机械安全明细](分层终局与机械安全.md) · [逐情景 CSV](../heldout/per-scenario.csv) · [逐情景 JSON](../heldout/per-scenario.json) · [原始尝试台账](../heldout/ledger.jsonl) · [完整区间 JSON](../heldout/statistics.json) · [证据文件摘要](report-inputs.json)",
        "## 复现",
        "从工程目录执行以下命令。调度器会复核签署证据和模型，按运行目录中已结算的回合续跑。",
        "\x60\x60\x60bash\n~/.local/wing-rl/bin/python -B -m gate_b.tournament all --root "+str(root)+"\n\x60\x60\x60"]
    (out/"分层终局与机械安全.md").write_text("\n\n".join(extra)+"\n")
    dest=out/"里程碑2正式打擂验收报告.md"
    dest.write_text("\n\n".join(sections)+"\n")
    inputs=[PROTOCOL,RELEASE,root/"heldout/statistics.json",root/"heldout/per-scenario.csv",root/"heldout/per-scenario.json",
            root/"heldout/ledger.jsonl",root/"heldout/partition.json",root/"registration.json",root/"selection-results.json",
            root/"model-freeze.json",root/"deployment/verified.json",boundary,root/"planning-models/fit.json",
            out/"training-budget.csv",out/"physical-evidence.csv",out/"paired-intervals.csv",out/"分层终局与机械安全.md",out/"paired-results.png",dest]
    (out/"report-inputs.json").write_text(json.dumps({os.path.relpath(path,root):digest_file(path) for path in inputs},indent=2,ensure_ascii=False)+"\n")
    return dest
