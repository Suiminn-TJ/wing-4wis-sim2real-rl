"""Generate the archival and seed-paired experimental route tables."""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

from gate_b.route_runner import route_config

METHODS=("M1","B2","B3","B4","B5")
ENGINES=("gazebo","mujoco")
CONDITIONS=tuple(route_config()["smoke"]["conditions"])
ANCHOR=route_config()["smoke"]["seed"]
CASES=list(product(ENGINES,CONDITIONS))
CAP=135.


def read(path):
    return json.loads(path.read_bytes())


def index(rows, keys):
    result={tuple(row[key] for key in keys):row for row in rows}
    if len(rows)!=len(result):
        raise ValueError(f"duplicate physical outcomes for {keys}")
    return result


def capped(row):
    if row["timeout_s"]!=CAP or row.get("clearance_floor_m")!=.05:
        raise ValueError("attempt differs from the registered time and clearance limits")
    if not row.get("wheel_feedback") or row.get("wheel_feedback_error"):
        raise ValueError("attempt is missing verified timestamped wheel feedback")
    if row["reason"]=="success" and (row["true_p5_mm"]>50 or
            not all(row.get("native_dwells",{}).get(gate,{}).get("qualified") for gate in ("P1","P5"))):
        raise ValueError("unqualified finish in physical receipt")
    return row["elapsed_s"] if row["reason"]=="success" else CAP


def iqm(values):
    a=np.sort(values,axis=-1)
    n=a.shape[-1]
    j=np.arange(n)
    # Exact empirical central mass, including fractional endpoints for small n.
    w=np.minimum(j+1,.75*n)-np.maximum(j,.25*n)
    return np.sum(a*np.maximum(w,0.),axis=-1)/(.5*n)


def safe(row):
    return (row["observed_hits"]==0 and row["min_clearance_m"]>=.05
            and row["reason"] not in ("off_wing","collision","exam_interrupted"))


def stats(rows):
    times=[r["elapsed_s"] for r in rows if r["reason"]=="success"]
    p5=[r["true_p5_mm"] for r in rows]
    success=f"{iqm(times):.3f}" if times else "—"
    return (f"{len(times)}/{len(rows)} | {iqm([capped(r) for r in rows]):.3f} | {success} | "
            f"{1000*min(r['min_clearance_m'] for r in rows):.3f} | {median(p5):.3f} / {max(p5):.3f} | "
            f"{sum(map(safe,rows))}/{len(rows)}")


def cases(root):
    return [dict(receipt=str(p),**read(p)) for p in root.rglob("result.json")]


def complete(rows, seeds):
    by_case=index(rows,("seed","engine","condition"))
    expected=list(product(seeds,ENGINES,CONDITIONS))
    if set(expected)!=set(by_case):
        raise ValueError(f"expected {len(expected)} paired cells, saw {len(by_case)}")
    return [[by_case[(s,*case)] for case in CASES] for s in seeds]


def interval(treatment,baseline,draw):
    a,b=(np.array([[capped(row) for row in group] for group in arm]) for arm in (treatment,baseline))
    r=lambda values:iqm(values.reshape(len(draw),-1))
    point=iqm(b.ravel())-iqm(a.ravel())
    bounds=np.quantile(r(b[draw])-r(a[draw]),(.025,.975))
    return (point,*bounds)


def inference(rows):
    ns=[]
    for r in rows:
        path=Path(r["receipt"]).with_name("decisions.jsonl")
        for row in map(json.loads,path.read_text().splitlines()):
            if row["op"]=="request":
                ns.append(row["inference_ns"])
    p50,p95=np.quantile(ns,(.5,.95))/1e6
    return f"{len(ns)} | {p50:.3f} | {p95:.3f}"


HEADER="完赛 | 封顶 IQM (s) | 成功 IQM (s) | 最低净空 (mm) | P5 中位 / 最大 (mm) | 安全且未触停"


def table(lines, groups, headings):
    lines.extend(("",f"| {headings} | {HEADER} |",
                  "| "+" | ".join(["---"]*(len(headings.split(" | "))+6))+" |"))
    lines.extend(f"| {label} | {stats(rows)} |" for label,rows in groups)


def archival(rows):
    lookup=index(rows,("method","fast_envelope","engine","condition"))
    inputs=[(m,False) for m in METHODS]+[("M1",True)]
    expected={(m,fast,*case) for (m,fast),case in product(inputs,CASES)}
    if set(lookup)!=expected or any(r["seed"]!=ANCHOR for r in rows):
        raise ValueError("archive does not contain the sealed 48 attempts")
    lines=["## 冻结与快速包络的 48 场归档","",
           "唯一归档场景种子为 4832991。每格一场。失败统一计 135 s，P5 真距含失败。"]
    table(lines,[(f"{m} | {'快速' if fast else '冻结'} | {e} | {c}",[lookup[m,fast,e,c]])
                 for (m,fast),(e,c) in product(inputs,CASES)],"方法 | 包络 | 引擎 | 工况")
    table(lines,[(f"{m} | {'快速' if fast else '冻结'}",[lookup[(m,fast,*case)] for case in CASES])
                 for m,fast in inputs],"方法 | 包络")
    lines.append("\n归档中 B2–B5 使用冻结包络。同快速包络的比较使用下列新增配对回放。")
    return lines


def experiments(rows, seeds):
    holdout=[s for s in seeds if s!=ANCHOR]
    full={}
    ablations={}
    for r in rows:
        tag=next(p.name for p in Path(r["receipt"]).parents if p.parent.name==str(r["seed"]))
        (full if tag in METHODS else ablations).setdefault(tag,[]).append(r)
    groups={m:complete(full[m],seeds) for m in METHODS}
    fields=("angle","layout","mu","steer_rpm","delay_ms","route_guard","independent_exam","soft_switch","source_sha256")
    for method in METHODS:
        for reference,rows_m in zip(groups["M1"],groups[method],strict=True):
            for a,b in zip(reference,rows_m,strict=True):
                if not b["fast_envelope"] or any(a[k]!=b[k] for k in fields):
                    raise ValueError(f"{method} does not share the fast evaluation configuration")
    lines=["## 同快速包络的配对对照","",
           f"登记种子 {seeds}。所有方法使用相同的安全监护。置信区间排除开发种子 {ANCHOR}，按 {len(holdout)} 个留出种子成簇重采样，每簇保留两个引擎和四工况。"]
    table(lines,[(f"{m} | {e} | {c}",[group[i] for group in groups[m]])
                 for m in METHODS for i,(e,c) in enumerate(CASES)],"方法 | 引擎 | 工况")
    table(lines,[(m,sum(groups[m],[])) for m in METHODS],"方法")
    rng=np.random.default_rng(386761)
    draw=rng.integers(len(holdout),size=(20_000,len(holdout)))
    paired={m:complete([r for r in full[m] if r["seed"] in holdout],holdout) for m in METHODS}
    lines.extend(["","| 比较 | 封顶 IQM 节省 (s) | 配对 95% CI (s) |","|---|---:|---:|"])
    for baseline in METHODS[1:]:
        delta,lo,hi=interval(paired["M1"],paired[baseline],draw)
        lines.append(f"| M1 相对 {baseline} | {delta:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines.append("\n正值表示 M1 更快。区间为逐比较的百分位区间，小样本仅覆盖这一条路线的公开传感种子变动。")
    return lines,groups,ablations


def ablation_tables(lines,archive,groups,arms,seeds,short,long):
    final=groups["M1"][seeds.index(ANCHOR)]
    short,long=(complete(cases(root),[ANCHOR])[0] for root in (short,long))
    lines.extend(["","## 消融 A · 残差代理"])
    nores=complete(arms["M1-no-residual"],[ANCHOR])[0]
    table(lines,[(f"{e} | {c} | {name}",[arm[i]]) for i,(e,c) in enumerate(CASES)
                 for name,arm in (("完整 M1",final),("去残差 M1",nores))],"引擎 | 工况 | 方法")
    lines.extend(["","## 消融 B · 速度来源"])
    ladder=[("冻结原权重",[r for r in archive if r["method"]=="M1" and not r["fast_envelope"]]),
            ("快速包络 + 原权重",complete(arms["M1-old-hard"],[ANCHOR])[0]),
            ("加连续换模",complete(arms["M1-old-soft"],[ANCHOR])[0]),("加重训权重",final)]
    table(lines,ladder,"配置")
    times=[float(iqm([capped(r) for r in arm])) for _,arm in ladder]
    lines.append("\n相邻层封顶 IQM 的节省量（s）为 "+" / ".join(f"{x-y:+.3f}" for x,y in zip(times,times[1:]))+
                 "。各项为依次开启的条件效应。")
    lines.extend(["","## 消融 C · M2 训练预算"])
    roster=[(m,groups[m][seeds.index(ANCHOR)]) for m in METHODS]+[("M2 2,850",short),("M2 50,000 + 285",long)]
    table(lines,roster,"方法")
    table(lines,[(f"{name} | {e} | {c}",[arm[i]]) for name,arm in roster[-2:]
                 for i,(e,c) in enumerate(CASES)],"方法 | 引擎 | 工况")
    lines.extend(["","| 方法 | 决策数 | 单步 IPC + 推理 P50 (ms) | P95 (ms) |","|---|---:|---:|---:|"])
    lines.extend(f"| {name} | {inference(arm)} |" for name,arm in roster)


def training_table(root):
    lines=["## M2 训练成本","",
           "| 预算 | 预训局数 / 完赛 | 宏决策 | 预训 PPO 墙钟 (s) | 3D 局数 / 完赛 | 3D 墙钟 (s) | 两段合计 (s) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for budget,wanted in ((2850,2565),(50000,50000)):
        run=root/f"m2-{budget}"
        vec,native=(read(run/f"{stage}.json") for stage in ("vector","native"))
        waves=native["waves"]
        trained=sum(w["episodes"] for w in waves)
        if (vec["episodes"],vec["history_length"],vec["warm"],trained)!=(wanted,6,False,285):
            raise ValueError(f"training receipt does not match registered M2 budget {budget}")
        native_ok=sum(w["successes"] for w in waves)
        lines.append(f"| {budget:,} | {wanted:,} / {int(vec['termination_counts'][1]):,} | "
                     f"{vec['macro_steps']:,} | {vec['wall_s']:.3f} | {trained} / {native_ok} | "
                     f"{native['wall_s']:.3f} | {vec['wall_s']+native['wall_s']:.3f} |")
    lines.append("\n两段墙钟采用训练循环实测，GPU 初始化、预训导出和两段之间的排队单独计。部署完赛和单步延迟以独立物理评测为准。")
    return lines


def regression_table(root, loc):
    receipt=read(root/"regression.json")
    if not receipt["stage_1_tests_passed"]:
        raise ValueError("final full regression did not pass")
    loc_receipt=read(loc)
    if loc_receipt["total"]>15_612:
        raise ValueError("final maintenance LOC gate did not pass")
    if receipt["head"]!=loc_receipt["tree"]:
        raise ValueError("regression and LOC refer to different code revisions")
    samples=sorted((root/"golden").glob("*/trajectory-regression.json"))
    if len(samples)!=2:
        raise ValueError("exactly two independent cold starts are required")
    lines=["## 最终回归与维护门禁","",
           f"受试提交为 `{receipt['head'][:12]}`。"
           f"正式回归 {receipt['collected']}/{receipt['registered']} 通过，"
           f"冻结 M1 烟测 {receipt['route_gate']['completed']}/8 安全完赛。"
           f"维护源码 {loc_receipt['total']:,} 行，上限 15,612 行。","",
           "| 冷启动 | 同宏拍 | RMS (mm) | 末差 (mm) |","|---:|---:|---:|---:|"]
    for p in samples:
        replay=read(p)["replay"]
        lines.append(f"| {read(p)['restart']} | {replay['common_ticks']} | {replay['rms_mm']!r} | {replay['endpoint_mm']!r} |")
    return lines


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--new",type=Path,nargs="+")
    cli.add_argument("--seeds",type=Path)
    cli.add_argument("--short",type=Path)
    cli.add_argument("--long",type=Path)
    cli.add_argument("--training",type=Path)
    cli.add_argument("--regression",type=Path)
    cli.add_argument("--loc",type=Path)
    args=cli.parse_args()
    archive=read(args.archive)["rows"]
    lines=archival(archive)
    if args.new:
        if not all((args.seeds,args.short,args.long)):
            cli.error("full report requires --seeds, --short and --long")
        seeds=read(args.seeds)
        new,groups,arms=experiments(sum((cases(root) for root in args.new),[]),seeds)
        lines+=["",*new]
        ablation_tables(lines,archive,groups,arms,seeds,args.short,args.long)
    if args.training:
        lines+=["",*training_table(args.training)]
    if args.regression:
        if not args.loc:
            cli.error("--regression requires --loc")
        lines+=["",*regression_table(args.regression,args.loc)]
    print("\n".join(lines))

