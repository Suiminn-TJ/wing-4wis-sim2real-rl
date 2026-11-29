"""Report only preregistered, physically completed Gazebo episodes and their paired contrasts."""
import argparse
import csv
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from rliable import metrics

from gate_b.evaluation import MEASURES, PROPORTIONS, identity, metric_values, validate
from gate_b.learning.focus_eval import interval, trimmed

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("B2", "B3", "B4", "B5", "M1", "M1-no-residual", "M2")
PROFILES = ("nominal", "friction", "steer", "delay", "extreme")
LABELS = dict(nominal="标称", friction="摩擦折减", steer="带载降舵速", delay="通信与观测延迟", extreme="极端组合")
MEASURE_NAMES = (*MEASURES, "true_p5_mm")
BOOT = 10000
REPORT = "里程碑3 Sim2Real扰动与最终验收报告.md"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_csv(path, rows, fields):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict,list)) else v
                             for k,v in row.items()})


def load_data(root, out):
    raw_plan = (root / "registration.json").read_bytes()
    plan = json.loads(raw_plan)
    if plan.get("stage") != "m3" or plan["bootstrap_repetitions"] != BOOT or plan["failure_cost_s"] != 135:
        raise ValueError("wrong registration or statistical budget")
    sc = [tuple(v) for v in plan["scenarios"]]
    layers = Counter((a,l) for a,l,_ in sc)
    if (len({seed for _,_,seed in sc}) != 8 or
        layers != {(a,l):2 for a in (-30,-40) for l in ("parallel","diagonal")}):
        raise ValueError("expected 2 fresh scenarios in each route x layout stratum")
    expected = {(area, identity(c)) for area,c in plan["jobs"]}
    design = {(p,m,a,l,seed) for p in PROFILES for m in METHODS for a,l,seed in sc}
    actual = {(p,m,a,l,seed) for p,(m,_,a,l,seed) in expected}
    if actual != design or len(plan["jobs"]) != 280 or len(expected) != 280:
        raise ValueError("incomplete or duplicated official registration")
    out.mkdir(parents=True, exist_ok=True)
    ledgers = out / "ledgers"
    ledgers.mkdir(exist_ok=True)
    (out/"registration.json").write_bytes(raw_plan)
    results = {}
    infrastructure = []
    checksums = {}
    for profile in PROFILES:
        file = root/profile/"ledger.jsonl"
        data = file.read_bytes() if file.is_file() else b""
        if data and not data.endswith(b"\n"):
            raise ValueError(f"torn ledger row: {file}")
        (ledgers/f"{profile}.jsonl").write_bytes(data)
        checksums[profile] = sha(data)
        for line in data.splitlines():
            row = json.loads(line)
            validate(row)
            method, _, angle, layout, seed = identity(row)
            key = (profile,method,angle,layout,seed)
            if (profile,identity(row)) not in expected or key in results:
                raise ValueError(f"unregistered or repeated attempt after physical outcome: {key}")
            if row["reason"] == "infrastructure_error":
                infrastructure.append({"profile":profile,**row})
                continue
            if (not np.isfinite(row["true_p5_mm"]) or row["true_p5_mm"] < 0 or
                    not 0 < row["elapsed_s"] <= 135+1e-6 or
                    row["reason"] == "timeout" and abs(row["elapsed_s"]-135)>1e-6):
                raise ValueError(f"invalid endpoint/time: {key}")
            settings = plan["conditions"][profile][str(seed)]
            cost=row["elapsed_s"] if row["reason"]=="success" else 135.
            if not np.isclose(row["capped_elapsed_s"],cost,rtol=0.,atol=1e-8):
                raise ValueError(f"ledger and preregistered all-attempt cost differ: {key}")
            results[key] = dict(**row,profile=profile,friction_mu=settings[0],steer_rpm=settings[1],
                one_way_delay_ms=settings[2],raw_area=str(root/profile))
    provenance = dict(registration_sha256=sha(raw_plan), ledger_sha256=checksums,
                      raw_root=str(root), registered=280, recorded=len(results),
                      infrastructure_attempts=len(infrastructure), missing=280-len(results))
    return plan,sc,results,infrastructure,provenance


def ranking(estimates):
    def key(m):
        return (-estimates[m]["success"]["point"],estimates[m]["capped_elapsed_s"]["point"])
    ordered = sorted(METHODS,key=key)
    groups = []
    for method in ordered:
        if not groups or key(groups[-1][0]) != key(method):
            groups.append([])
        groups[-1].append(method)
    return groups


def swaps(nominal, perturbed):
    before = {m:i for i,g in enumerate(nominal) for m in g}
    after = {m:i for i,g in enumerate(perturbed) for m in g}
    flipped, tied = [], []
    for a,b in combinations(METHODS,2):
        delta0 = before[a]-before[b]
        delta1 = after[a]-after[b]
        if delta0*delta1<0:
            flipped.append([a,b] if delta1<0 else [b,a])
        if (delta0==0)!=(delta1==0):
            tied.append([a,b])
    return {"reversed_pairs_winner_first":flipped, "ties_changed":tied}


def estimate(plan, sc, results):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = np.empty((BOOT,len(sc)), dtype=int)
    for angle in (-30,-40):
        for layout in ("parallel","diagonal"):
            ids = [i for i,(a,l,_) in enumerate(sc) if a==angle and l==layout]
            draws[:,ids] = rng.choice(ids,(BOOT,len(ids)))
    scopes = {"all":range(8), **{str(a):[i for i,s in enumerate(sc) if s[0]==a] for a in (-30,-40)}}
    cells = [(p,m) for p in PROFILES for m in METHODS]
    data = {}
    for p,m in cells:
        matrix = np.full((len(sc),len(MEASURE_NAMES)),np.nan)
        for i,s in enumerate(sc):
            row = results.get((p,m,*s))
            if row:
                matrix[i] = [*metric_values(row,135.),row["true_p5_mm"]]
        data[p,m] = matrix
    contrasts = [(p,m,p,other,"method") for p in PROFILES for m in ("M1","M2")
                 for other in ("B4","B5","M1-no-residual")]
    contrasts += [(p,"B4",p,"B2","leader_check") for p in PROFILES]
    contrasts += [(p,m,"nominal",m,"disturbance") for p in PROFILES[1:] for m in METHODS]
    by_scope = {}
    for scope,indices in scopes.items():
        indices = list(indices)
        samples = draws[:,indices]
        book = {p:{m:{} for m in METHODS} for p in PROFILES}
        differences = []
        complete = [(p,m) for p,m in cells if np.all(np.isfinite(data[p,m][indices,0]))]
        for j,name in enumerate(MEASURE_NAMES):
            bins = {}
            prop = name in PROPORTIONS
            for p,m in complete:
                xs = data[p,m][:,j]
                observed = xs[indices]
                observed = observed[np.isfinite(observed)]
                estimator = "proportion" if prop else "rliable_iqm"
                point = ((np.mean(observed) if prop else metrics.aggregate_iqm(observed))
                         if len(observed) else np.nan)
                resampled = xs[samples]
                boot = resampled.mean(axis=1) if prop else trimmed(resampled)
                bins[p,m] = (point,boot)
                book[p][m][name] = {**interval(point,boot,estimator),"defined_episodes":len(observed),
                                    "planned_episodes":len(indices)}
            for p,m,q,n,kind in contrasts:
                if (p,m) not in bins or (q,n) not in bins:
                    continue
                point,boot = bins[p,m]
                ref,refboot = bins[q,n]
                differences.append(dict(metric=name,lhs_profile=p,lhs_method=m,rhs_profile=q,rhs_method=n,
                    kind=kind,**interval(point-ref,boot-refboot,"difference_of_proportions" if prop else "difference_of_iqms")))
        ranks = {p:ranking(book[p]) for p in PROFILES if all(book[p][m] for m in METHODS)}
        inversions = {p:swaps(ranks["nominal"],ranks[p]) for p in PROFILES[1:] if "nominal" in ranks and p in ranks}
        by_scope[scope]=dict(estimates=book,paired_differences=differences,rankings=ranks,rank_changes=inversions)
    return dict(scopes=by_scope,bootstrap_seed=plan["bootstrap_seed"],repetitions=BOOT,
                shared_scenario_indices_sha256=sha(draws.astype("<i8").tobytes()),
                initialization_ids=sorted({r["train_seed"] for r in results.values() if r["train_seed"] is not None}))

def dose_summaries(plan,sc,results):
    """The two doses use disjoint seeds; pair each only to its own nominal block."""
    records=[]
    for profile,component in (("friction",0),("steer",1),("delay",2)):
        doses=plan["conditions"][profile]
        for value in sorted({x[component] for x in doses.values()}):
            cases=[s for s in sc if doses[str(s[2])][component]==value]
            if len(cases)!=4 or len({s[:2] for s in cases})!=4:
                raise ValueError("single-factor dose is not balanced across route x layout")
            for m in METHODS:
                pairs=[(results.get((profile,m,*s)),results.get(("nominal",m,*s))) for s in cases]
                paired=[(a,b) for a,b in pairs if a is not None and b is not None]
                record=dict(profile=profile,method=m,dose=value,seeds=[s[2] for s in cases],
                            planned=4,matched=len(paired),success_delta_pp=None,capped_iqm_delta_s=None)
                if len(paired)==4:
                    rates=[[float(r["reason"]=="success") for r in side] for side in zip(*paired)]
                    times=[[r["capped_elapsed_s"] for r in side] for side in zip(*paired)]
                    record.update(success_delta_pp=100*(np.mean(rates[0])-np.mean(rates[1])),
                                  capped_iqm_delta_s=float(metrics.aggregate_iqm(np.array(times[0]))-
                                                           metrics.aggregate_iqm(np.array(times[1]))))
                records.append(record)
    return records


def number(value, places=2, scale=1):
    return "—" if value is None else f"{scale*value:.{places}f}"


def cell(estimate, places=2, scale=1):
    if not estimate or estimate["point"] is None:
        return "—"
    point=number(estimate["point"],places,scale)
    ci=estimate["ci95"]
    return f"{point} [{number(ci[0],places,scale)}, {number(ci[1],places,scale)}]" if ci else point


def report(root, out, plan, sc, rows, errors, meta, stats):
    overall = stats["scopes"]["all"]
    counts = { (p,m):Counter(r["reason"] for r in rows.values() if r["profile"]==p and r["method"]==m)
               for p in PROFILES for m in METHODS }
    text = ["# 里程碑 3 Sim2Real 扰动与最终验收报告",""]
    def paragraph(s):
        text.extend([s,""])
    def title(s):
        paragraph(f"## {s}")
    def table(headers):
        text.append("| "+" | ".join(headers)+" |")
        text.append("|"+"|".join("---" for _ in headers)+"|")
    def row(*args):
        text.append("| "+" | ".join(str(v) for v in args)+" |")
    n=len(rows)
    paragraph(f"已归档 **{n}/280 个正式 Gazebo 回合**，基础设施失败尝试 {len(errors)} 次，"
              f"在线域适应训练 {plan['adaptation_episodes']} 回合。")
    finish=sorted((root/"commands").glob("*-m3.ended.json"))
    if finish:
        ending=json.loads(finish[-1].read_bytes())
        start=min(json.loads(q.read_bytes())["started_utc_ns"] for q in (root/"commands").glob("*-m3.started.json"))
        civil_seconds=(ending["ended_utc_ns"]-start)/1e9
        # The WSL realtime and monotonic clocks can drift during long runs.
        # The watchdog checks both. Use actual monotonic elapsed for throughput.
        seconds=ending["wall_s"] if len(finish)==1 else civil_seconds
        charged=start/1e9-plan["clock"]["charged_from_utc_s"]+max(civil_seconds,seconds)
        sim=sum(r["elapsed_s"] for r in rows.values())
        paragraph(f"正式评测按调度器单调时钟计 {seconds/3600:.3f} h，有效仿真 {sim:,.2f} s，三槽端到端总 RTF {sim/seconds:.3f}×。"
                  f"从预先记账起点至正式评测结束按两时钟较长者计 {charged/3600:.3f} h，含名义收口和新夹具校准。")
        dump(out/"run-accounting.json",dict(formal_wall_s=seconds,utc_interval_s=civil_seconds,simulated_s=sim,aggregate_rtf=sim/seconds,
             charged_through_evaluation_s=charged,clock=plan["clock"],formal_start_utc_ns=start,
             formal_end_utc_ns=ending["ended_utc_ns"],coordinator_reported_complete=ending["completed"]))
    if n<280:
        paragraph(f"**本次为部分结果。** 缺 {280-n} 个注册终态。下列置信区间只覆盖方法在相应总体上齐备的配对样本。"
                  "完整七法名次须有同工况全部七法的对应终态。")
    title("进场对位的延迟边界")
    paragraph("命令与观测链路分别增加表内的单向延迟。P1 转段取公开控制器进入巡检阶段的记录，P5 完赛取独立真值及回正验收。")
    table(["工况","单向附加延迟","独立种子数","实跑","P1 转段","合格完赛","超时"])
    for profile,lag in (("delay",40),("delay",80),("extreme",80)):
        members=[r for r in rows.values() if r["profile"]==profile and plan["conditions"][profile][str(r["seed"])][2]==lag]
        row(LABELS[profile],f"{lag} ms",len({r["seed"] for r in members}),len(members),
            sum(r["p1_reached"] for r in members),sum(r["success"] for r in members),sum(r["reason"]=="timeout" for r in members))
    text.append("")
    paragraph("各单因素剂量占四个种子，七种方法重复同一批场景。两个已测时延之间的转折位置仍未测定。"
              "在 P1 之前已超时的场景，终局无法比较 P4 的避障策略或 P5 末端残差收益。")
    diagnostic=out/"p1-timing.json"
    if diagnostic.is_file():
        timing=json.loads(diagnostic.read_bytes())
        if timing["registration_sha256"] != meta["registration_sha256"]:
            raise ValueError("P1 timing replay is from a different scenario register")
        group=timing["groups"]["delay_80ms"]
        upper=group["inclusive_upper_ms_in_measured_window"]["max"]
        far=group["terminal_true_p1_mm_without_transition"]["max"]
        paragraph(f"80 ms 单因素组的 {group['cases']} 场均出现过几何、轮速和标签新鲜度同时达标的公开决策拍；"
                  f"终局距 P1 最远 {far:.2f} mm。相机以 10 Hz 采样，板端按 20 ms 控制拍接收，"
                  "P1 要求标签采集龄不超过 220 ms，连续驻留 500 ms。用原种子和原采集时钟重放，"
                  f"即使每帧都识别成功，80 ms 档实际时基上连续满足新鲜度的首末采样时刻最多相距 {upper} ms。"
                  "这条时间约束已足以解释 P1 停滞。单拍几何合格仍需通过连续驻留。"
                  "[逐场 P1 证据与零丢检反事实](p1-timing.json)")
    phys=out/"physical-summary.json"
    if phys.is_file():
        audit=json.loads(phys.read_bytes())
        if audit["verified"]>n or audit["registered"]!=280:
            raise ValueError("physical summary disagrees with campaign denominator")
        paragraph(f"已独立核验 {audit['verified']}/{n} 个归档终态，覆盖 {audit['steps']:,} 个 1 ms 物理步，"
                  f"缺步 {audit['missing_steps']} 个，收到 {audit['command_packets']:,} 个命令和 "
                  f"{audit['observation_packets']:,} 个板端观测包。[物理核验记录](physical-summary.json)")
        if audit["calibration"]:
            table(["标定参数 μ / RPM","实测牵引系数","四轮舵速 P95 范围 RPM","四轮承载比例","通过"])
            for cal in audit["calibration"]:
                rates=[w["p95_rpm"] for w in cal["steering"].values()]
                row(f"{cal['wheel_mu']:g} / {cal['physical_rpm']:g}",f"{cal['measured_traction_mu']:.3f}",
                    f"{min(rates):.2f}–{max(rates):.2f}",f"{cal['four_tire_ground_fraction']:.1%}",
                    "是" if cal["checks_passed"] else "否")
            text.append("")
    else:
        paragraph("独立物理核验记录尚未归档，当前结果只完成逐场业务台账的统计。")
    if set(overall["rankings"])==set(PROFILES):
        top=overall["rankings"]
        paragraph("按冻结规则，标称、单独降低摩擦、单独降低舵速及单独增加链路延迟的样本首位依次为 "
                  +"、".join(" = ".join(top[g][0]) for g in PROFILES[:-1])+"。")
        if all(counts["extreme",m]["timeout"]==8 for m in METHODS):
            paragraph("极端组合的 56 场均在 P1 转段前超时，七法封顶节拍 IQM 均为 135 s。"
                      "M1、M2 相对 B4、B5 的完赛率差和封顶节拍差均为零，95% 区间也退化为 [0, 0]。"
                      "本次零适配实验未观察到残差代理或 PPO 在该工况下获胜。此前四个工况的比较见下表。")
    title("同一批未见种子的七法对照")
    conditions=plan["conditions"]
    for p in PROFILES:
        levels=sorted({tuple(v) for v in conditions[p].values()})
        specs="、".join(f"μ={mu:g}，{rpm:g} RPM，单向 +{ms:g} ms" for mu,rpm,ms in levels)
        paragraph(f"**{LABELS[p]}**　{specs}。")
    paragraph("每个单因素的两个档位在路线与初始舵角布局的四个分层内平衡分配。"
              "表中每个单因素结果汇总两个离散档位，极端组同时改变三个物理量。"
              "这些工况只界定本次仿真已测的性能范围。")
    paragraph("P1 的独立对位线为 30 mm / 3° / 0.5 s，P5 的公开停车半径为 8 mm，"
              "独立终点真距容差为 50 mm，终向容差为 3°，成功回合均需完成回正交权。")
    paragraph("每种算法在 −30°、−40° 各遇到四个情景，每路含两个同向和两个对角初态。"
              "下表按完赛比例降序、全尝试节拍 IQM 升序排名。耗时单位为秒，业务失败统一计 135 秒。"
              "符号 = 表示两个排序指标均相同，方括号表示 95% 配对分层自助区间。")
    table(["工况","名次（由前至后）","相对标称的严格名次互换"])
    for p in PROFILES:
        rank=overall["rankings"].get(p)
        reversal=overall["rank_changes"].get(p,{})
        flipped=reversal.get("reversed_pairs_winner_first",[])
        swaptext="、".join(f"{a} 超过 {b}" for a,b in flipped) or "0 对"
        if p=="nominal": swaptext="参照"
        elif not reversal: swaptext="数据未齐"
        row(LABELS[p]," → ".join(" = ".join(group) for group in rank) if rank else "数据未齐",swaptext)
    text.append("")
    paragraph("左图按完赛率着色，每格标出合格数与实跑数。右图给出极端组合的封顶节拍 IQM 配对差，"
              "负值表示前一方法用时更短，横线表示 95% 区间。")
    paragraph("![七种方法在五类工况下的完赛数，以及极端工况的配对节拍差](robustness.png)")
    title("扰动下的完赛、节拍与物理安全")
    paragraph("表中列出实际成功数和已跑数。成功节拍仅取完赛回合。终点真距对每个实际终态按末拍读取，"
              "完整逐场精确值保存在原始逐情景表中。表内连续量均为 IQM。")
    table(["工况","方法","完赛/已跑","超时/提前报到/碰撞/落翼/H16 故障数","全尝试节拍 s [95% CI]",
           "成功节拍 s","P5 真距 mm"])
    def val(ests,name,k=2,scale=1):
        return number(ests[name]["point"],k,scale) if name in ests else "—"
    for p in PROFILES:
        for m in METHODS:
            e=overall["estimates"][p][m]
            c=counts[p,m]
            row(LABELS[p],m,f"{c['success']}/{sum(c.values())}",
                "/".join(str(c[k]) for k in ("timeout","early_finish","collision","off_wing","h16_fault")),
                cell(e.get("capped_elapsed_s")),val(e,"successful_elapsed_s"),val(e,"true_p5_mm"))
    text.append("")
    table(["工况","方法","换模/多余停车","回正保护次数","最小真值净空 mm","四轮支承 %",
           "任一轮超差 s","原始/下发/实测单拍最大跳变 °"])
    for p in PROFILES:
        for m in METHODS:
            e=overall["estimates"][p][m]
            jumps="/".join(val(e,x) for x in ("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg"))
            protected=sum(r["p5_exit_result"]=="protected_abort" for r in rows.values() if r["profile"]==p and r["method"]==m)
            row(LABELS[p],m,val(e,"mode_changes")+"/"+val(e,"extra_stops"),protected,
                val(e,"min_clearance_m",1,1000),val(e,"four_wheel_contact_fraction",2,100),val(e,"tracking_excess_s",3),jumps)
    text.append("")
    if phys.is_file() and "profiles" in audit:
        title("舵角超差与四轮支承的实测边界")
        paragraph("下表的超差阈值为严格大于 0.15 rad。分轮累计取各回合相应轮的超差秒数之和。"
                  "B2 三项跳变分别取该工况各回合的单拍最大值，其峰值可能出现在不同控制拍。")
        table(["工况","超差回合/实跑","任一轮超差最长单局 s","FL/FR/RL/RR 累计超差 s",
               "支承率低于 95% 回合","最低支承率","B2 原始/下发/实测跳变峰值 °"])
        for group,values in audit["profiles"].items():
            n=values["episodes"]
            wheels=values["tracking_excess_s_wheel"]
            jumps=values["b2_max_jumps"]
            row(LABELS[group],f"{values['tracking_excess_episodes']}/{n}", number(values["peak_tracking_excess_s"],2),
                "/".join(number(wheels[k],2) for k in ("fl","fr","rl","rr")), values["four_wheel_below_95"],
                number(values["minimum_four_wheel_fraction"],1,100)+"%",
                "/".join(number(jumps[k],2) for k in ("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg")))
        text.append("")
    title("各方法相对自身标称值的退化")
    paragraph("正的节拍差表示同一方法在扰动下用时增加，负的完赛率差表示成功比例下降。"
              "下表来自相同场景索引的配对差值，百分比差单位为百分点。")
    ds={(v["lhs_profile"],v["lhs_method"],v["rhs_profile"],v["rhs_method"],v["metric"]):v
        for v in overall["paired_differences"]}
    table(["方法","扰动","完赛率差 pp [95% CI]","全尝试节拍差 s [95% CI]"])
    for m in METHODS:
        for p in PROFILES[1:]:
            row(m,LABELS[p],cell(ds.get((p,m,"nominal",m,"success")),1,100),
                cell(ds.get((p,m,"nominal",m,"capped_elapsed_s"))))
    text.append("")
    paragraph("每个单因素档位与这四个种子各自的标称回合的配对差见[档位分解](dose-summary.csv)。"
              "单档在每个路线与布局分层只剩一个种子，表中列出实测差值，各档位没有独立的分层区间。")
    lead=[v for v in overall["paired_differences"] if v["kind"]=="leader_check"
          and v["metric"]=="capped_elapsed_s" and v["lhs_profile"] in ("nominal","delay")]
    if lead:
        paragraph("补充核对 B4 与 B2 的样本名次。B4 减 B2 的配对封顶节拍 IQM 差为 "
                  +"，".join(f"{LABELS[v['lhs_profile']]} {cell(v)} s" for v in lead)
                  +"。方括号给出逐对 95% 区间。")
    title("M1、M2 相对 B4、B5 与去残差的配对证据")
    paragraph("下表取左方减去对照。证据列采用逐对的 95% 区间，当完赛差区间排除零时报告其方向，"
              "完赛率差区间含零时另查节拍差是否排除零。"
              "同一方法可能在完赛和节拍上呈现不同差异，二者的区间均完整列出。")
    table(["工况","对照","完赛率差 pp [95% CI]","全尝试节拍差 s [95% CI]","区间显示的差异"])
    for p in PROFILES:
        for m in ("M1","M2"):
            for other in ("B4","B5","M1-no-residual"):
                rate=ds.get((p,m,p,other,"success"))
                timing=ds.get((p,m,p,other,"capped_elapsed_s"))
                conclusion="配对未齐"
                if rate and timing:
                    if rate["ci95"][0]>0: conclusion=f"{m} 完赛率更高"
                    elif rate["ci95"][1]<0: conclusion=f"{m} 完赛率更低"
                    elif timing["ci95"][1]<0: conclusion=f"{m} 节拍更短"
                    elif timing["ci95"][0]>0: conclusion=f"{m} 节拍更长"
                    else: conclusion="两项区间均含零"
                row(LABELS[p],f"{m} − {other}",cell(rate,1,100),cell(timing),conclusion)
    text.append("")
    title("路线与外推范围")
    table(["工况","方法","−30° 完赛/已跑","−30° 节拍 s [95% CI]","−40° 完赛/已跑","−40° 节拍 s [95% CI]"])
    for p in PROFILES:
        for m in METHODS:
            vals=[]
            for a in (-30,-40):
                r=[v for v in rows.values() if v["profile"]==p and v["method"]==m and v["route_angle"]==a]
                e=stats["scopes"][str(a)]["estimates"][p][m]
                vals.extend([f"{sum(x['reason']=='success' for x in r)}/{len(r)}",cell(e.get("capped_elapsed_s"))])
            row(LABELS[p],m,*vals)
    text.append("")
    paragraph(f"自助采样种子为 {stats['bootstrap_seed']}，10,000 次。每次在四个路线×布局分层中各有放回抽两例，"
              "七种方法与五个工况共享同一组索引。比例取均值，连续量的点估计调用 rliable.aggregate_iqm，"
              "差值先分别计算每个配对重采样的估计再相减。仅成功耗时和有效原始舵跳的缺测规则保留在数据中。")
    paragraph("每层只有两个未见种子，学习方法只覆盖一个冻结训练初始化。"
              "区间反映本组情景内的不确定性，对其他初始化、真实湿滑材料或现场通信链路的误差仍需单独验证。"
              "各工况的次序互换是样本名次，报告中的区间是逐对区间，未作多重比较校正。")
    title("复现与原始证据")
    paragraph("[运行环境、六小时预算和复现命令](REPRODUCE.md) · [平板标定与档位核验](calibration-order.json)")
    paragraph(f"注册 SHA-256 为 `{meta['registration_sha256']}`。每次重采样的完整索引摘要为 "
              f"`{stats['shared_scenario_indices_sha256']}`。各次基础设施失败及对应重试均保留在原始 JSONL。")
    paragraph("注册种子、物参与冻结权重见[官方注册](registration.json)，逐场终态、文件路径与精确真距见"
              "[逐情景 CSV](per-scenario.csv)，逐指标区间见[估计表](estimates.csv)与[配对差值表](paired-differences.csv)。"
              "所有原始尝试见[分工况 JSONL 目录](ledgers/)，统计结果和缺口见[完整统计](statistics.json)。")
    paragraph(f"Gazebo 原始轨迹根目录为 `{root}`。在仓库根目录执行以下离线命令可重生报告。")
    text.extend(["```bash",f"~/.local/wing-rl/bin/python -B -m bench.m3_final_report --root '{root}' --out '{out}'","```",""])
    (out/REPORT).write_text("\n".join(text))


def generate(root,out):
    plan,sc,rows,errors,provenance=load_data(root,out)
    stats=estimate(plan,sc,rows)
    stats["coverage"]=provenance
    dose=dose_summaries(plan,sc,rows)
    save_csv(out/"dose-summary.csv", dose, list(dose[0]))
    stats["missing_conditions"]=[{"profile":p,**c} for p,c in plan["jobs"]
        if (p,c["method"],c["route_angle"],c["layout"],c["seed"]) not in rows]
    dump(out/"statistics.json",stats)
    available=sorted({k for r in rows.values() for k in r})
    first=["profile","method","train_seed","route_angle","layout","seed","reason","elapsed_s","capped_elapsed_s","true_p5_mm"]
    raw_fields=first+[x for x in available if x not in first]
    ordered=[rows[k] for k in sorted(rows)]
    save_csv(out/"per-scenario.csv",ordered,raw_fields)
    dump(out/"per-scenario.json",ordered)
    estimates=[]
    paired=[]
    for scope, data in stats["scopes"].items():
        for p,methods in data["estimates"].items():
            for m,measures in methods.items():
                estimates.extend(dict(scope=scope,profile=p,method=m,metric=name,**v) for name,v in measures.items())
        paired.extend(dict(scope=scope,**v) for v in data["paired_differences"])
    save_csv(out/"estimates.csv",estimates,["scope","profile","method","metric","point","ci95","estimator",
                                            "defined_resamples","defined_episodes","planned_episodes"])
    save_csv(out/"paired-differences.csv",paired,["scope","kind","lhs_profile","lhs_method","rhs_profile","rhs_method",
                                                 "metric","point","ci95","estimator","defined_resamples"])
    from bench.m3_final_figure import render
    render(out)
    report(root,out,plan,sc,rows,errors,provenance,stats)
    return provenance


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.home()/"wing_tournament_runs/m3-dr-final")
    parser.add_argument("--out",type=Path,default=ROOT/"evidence/milestone3-final")
    args=parser.parse_args()
    print(json.dumps(generate(args.root.resolve(),args.out.resolve()),indent=2))
