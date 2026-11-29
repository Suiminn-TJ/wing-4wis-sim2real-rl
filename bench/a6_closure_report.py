"""Merge sealed nominal retests with the 72-row archive and score distinct fresh M2 cases."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import shutil

from bench.focused_report import csvout, digest, identical, p1_qualification, read
from gate_b.evaluation import identity, validate
from gate_b.learning.focus_eval import evidence, statistics
from gate_b.tournament_eval.bundle import beneath


ARCHIVE=Path(__file__).resolve().parents[1]/"evidence/milestone2-focus-tournament/m2-focus8h-02"


def business_rows(area):
    rows={}
    errors=[]
    for line in (area/"ledger.jsonl").read_text().splitlines():
        row=json.loads(line)
        validate(row)
        key=identity(row)
        if row["reason"]=="infrastructure_error":
            errors.append(row)
            continue
        if key in rows:
            raise ValueError(f"duplicate physical endpoint {key}")
        rows[key]=row
    return rows,errors


def native_yaw(area,row):
    p=beneath(area,row["native_proof"])
    proof=read(p)
    step=proof["last_physical_step"]
    if step["sim_ns"]!=proof["end_inclusive_ns"]:
        raise ValueError("wrong native terminal millisecond")
    # Native plugin epoch and H16 control generation are separate counters.
    needle=f',{step["step"]},{step["sim_ns"]},'.encode()
    endpoint=proof["clearance"]["terminal_p5"]["native_xy_m"]
    matches=[]
    with gzip.open(beneath(p.parent,proof["source"]),"rb") as stream:
        header=stream.readline().rstrip().split(b",")
        for line in stream:
            if needle not in line[:52]:
                continue
            fields=dict(zip(header,line.rstrip().split(b","),strict=True))
            if (int(fields[b"sim_ns"])==step["sim_ns"] and int(fields[b"step"])==step["step"]
                    and [float(fields[b"x"]),float(fields[b"y"])]==endpoint):
                matches.append(float(fields[b"yaw"]))
    if len(matches)!=1:
        raise ValueError("terminal yaw missing or ambiguous in the 1 ms physics trace")
    return abs(math.degrees(math.remainder(math.radians(row["route_angle"])-matches[0],math.tau)))


def audit(area,row,new):
    episode=beneath(area,row["trace"])
    physical=read(episode)
    if any(row.get(k)!=v for k,v in physical.items()):
        raise ValueError("episode differs from ledger")
    hashes=evidence(area,row)
    yaw=native_yaw(area,row)
    facts=read(episode.parent/"terminal.json")["physics"]
    handoff=bool(facts["p5_exit_in_progress"] and facts["h16_centered"] and not facts["owner_present"])
    if (row["p5_exit_result"]=="centered_and_released")!=handoff:
        raise ValueError("terminal H16 receipt disagrees with reported handoff")
    qualified=row["true_p5_mm"]<=50. and yaw<=3. and handoff
    if row["success"] and not qualified:
        raise ValueError(f"success outside P5 terminal limits {identity(row)}")
    journal=episode.parent/"decisions.jsonl"
    latest_public_distance=None
    total=idle=permitted_idle=0
    for line in journal.read_bytes().splitlines():
        q=json.loads(line)
        if q["op"]!="request":
            continue
        x,m=q["public"],q["masks"]
        if x[27]>.5 and x[34:36]==x[36:38]:
            latest_public_distance=8000*math.hypot(x[34],x[35])
        if q["requested"]==6:
            total+=1
            idle+=bool(x[19]>.5 and any(m[:6]))
        permitted_idle+=bool(x[19]>.5 and any(m[:6]) and m[6])
    if new and (idle or permitted_idle):
        raise ValueError("new physical trace allowed settled A6 alongside legal motion")
    p1={}
    if row["reason"]=="early_finish":
        source=beneath(area,row["native_proof"])
        proof=read(source)
        p1=p1_qualification(area,row|hashes,proof,beneath(source.parent,proof["source"]))
    return dict(**hashes,**p1,terminal_true_yaw_deg=yaw,physical_handoff=handoff,
                true_p5_geometry_and_handoff=qualified,A6_requests=total,settled_A6_with_motion=idle,
                settled_frames_A6_legal_with_motion=permitted_idle,
                last_P5_decision_public_mm=latest_public_distance,decisions_sha256=digest(journal))


def verify_selection(old,reg,fresh,registration):
    jobs=registration["jobs"]
    expected_reg={k for k,r in old.items() if k[0]=="M2" or k[0] in {"M1","B4"} and not r["success"]}
    registered=lambda group:{identity(c) for area,c in jobs if area==group}
    if (len(old)!=72 or len(reg)!=12 or len(fresh)!=8 or set(reg)!=expected_reg or
            set(reg)!=registered("regression") or set(fresh)!=registered("fresh") or len(jobs)!=20 or
            any(k[0]!="M2" for k in fresh) or {k[4] for k in fresh}&{k[4] for k in old}):
        raise ValueError("incomplete or unexpected retest cohort")
    for r in (-30,-40):
        if Counter(k[3] for k in fresh if k[2]==r)!={"diagonal":2,"parallel":2}:
            raise ValueError("fresh route lacks both paired layouts")


def snapshot(view,out,provenance,areas,models):
    records=[]
    for key,row in sorted(view.items()):
        label=provenance[key]
        area=areas[label]
        if label!="archived" and row["manifest_sha256"]!=models[row["method"]]["rebound"]:
            raise ValueError("frozen controller manifest differs from registration")
        data=audit(area,row,label!="archived")
        records.append({**row,**data,"evidence_group":label,"source_root":os.path.relpath(area,out)})
    return records


def summary_table(rows):
    lines=["| 方法 | 实测替换 / 沿用 | 完赛 / 场数 | 超时 | 碰撞 / 落翼 | 提前报到 | 完成回正交权 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for method in dict.fromkeys(r["method"] for r in rows):
        group=[r for r in rows if r["method"]==method]
        tally=Counter(r["reason"] for r in group)
        n=sum(r["evidence_group"]!="archived" for r in group)
        h=sum(r["physical_handoff"] for r in group)
        lines.append(f"| {method} | {n} / {len(group)-n} | {tally['success']} / {len(group)} | "
                     f"{tally['timeout']} | {tally['collision']} / {tally['off_wing']} | {tally['early_finish']} | {h} |")
    return lines


def timeout_notes(out):
    lines=["## M2 超时终段",""]
    source=[]
    for table in ("per-scenario.csv","fresh-m2.csv"):
        with (out/table).open() as f:
            source.extend(r for r in csv.DictReader(f) if r["method"]=="M2" and r["reason"]=="timeout")
    if not source:
        lines.append("两组 M2 均无超时。")
    for r in source:
        journal=(out/r["source_root"]/r["trace"]).parent/"decisions.jsonl"
        identical(journal,r["decisions_sha256"])
        requests=[q for line in journal.read_text().splitlines() if (q:=json.loads(line))["op"]=="request"]
        tail=requests[-20:]
        counts=Counter((q["requested"],q["public"][19]>.5) for q in tail)
        pattern="、".join(f"已停稳 A{a} × {n}" if stopped else f"运动中 A{a} × {n}"
                         for (a,stopped),n in sorted(counts.items()))
        alternating=all(q["requested"]!=prev["requested"] for prev,q in zip(tail,tail[1:]))
        final=tail[-1]["public"]
        at_p5=final[27]>.5 and final[34:36]==final[36:38]
        position=(f"P5 公开距 {8000*math.hypot(final[34],final[35]):.3f} mm" if at_p5 else
                  ("尚在进场 P1" if final[27]<.5 else "尚在巡检中间段"))
        lines.append(f"- {r['route_angle']}° / {r['seed']}，{position}，终点真距 {float(r['true_p5_mm']):.3f} mm。"
                     f"回正状态为 {r['p5_exit_result']}。末 {len(tail)} 拍分别为 {pattern}。"
                     +("这段记录中相邻动作每次交替。" if alternating and len(counts)==2 else ""))
    return lines+[""]


def write_stats(out,plan,final,fresh):
    # The new nominal test uses different scenario seeds on the two routes.
    configs=[("regression",plan,final)]
    for angle in (-30,-40):
        subset={k:r for k,r in fresh.items() if k[2]==angle}
        scenarios=sorted((dict(seed=k[4],layout=k[3]) for k in subset),key=lambda c:c["seed"])
        configs.append(("fresh",dict(routes=[angle],scenarios=scenarios,bundles=[["M2",7321]],
                                     full_initializations=[7321]),subset))
    rows=[]
    for cohort,cfg,data in configs:
        routes=statistics(cfg,data)["routes"]
        for angle,result in routes.items():
            for scope,group in [("all",result),*result["layouts"].items()]:
                for kind in ("methods","paired_differences"):
                    for name,metrics in group[kind].items():
                        for metric,info in metrics.items():
                            ci=info["ci95"] or [None,None]
                            rows.append(dict(cohort=cohort,route=angle,layout=scope,comparison=kind,
                                method=name,metric=metric,estimator=info["estimator"],point=info["point"],
                                low95=ci[0],high95=ci[1],defined_resamples=info["defined_resamples"]))
    csvout(out/"intervals.csv",rows,[])


def archived_policy_replay(prior,rows):
    """Replay the deployed actors on matched observations without integrating new dynamics."""
    import numpy as np
    import onnxruntime as ort
    from gate_b.actions import actor_progress_mask
    from gate_b.tournament_eval.server import resident

    model=prior/"bundles/M2/7321/actor.onnx"
    settings=ort.SessionOptions()
    settings.intra_op_num_threads=settings.inter_op_num_threads=1
    actor=ort.InferenceSession(str(model),settings,providers=["CPUExecutionProvider"])
    fixed={m:resident(m,"fixed") for m in ("B1","B2")}
    counts=Counter()
    for row in rows.values():
        method=row["method"]
        if method not in ("M2",*fixed):
            continue
        path=beneath(prior/"paired-evaluation",row["trace"]).parent/"decisions.jsonl"
        selected=[]
        for line in path.read_bytes().splitlines():
            q=json.loads(line)
            if q["op"]!="request":
                continue
            x=np.asarray(q["public"],np.float32)
            mask=np.asarray(q["masks"],bool)
            if method=="M2":
                if q["requested"]==6 and x[19]>.5 and mask[:6].any():
                    selected.append((x,mask))
            else:
                mask[:6] &= np.arange(6)==(0 if method=="B1" else 5)
                assert fixed[method](x,actor_progress_mask(x,mask))==q["requested"]
                counts[method+"_archived_actions_unchanged"]+=1
        if not selected:
            continue
        x,masks=map(np.stack,zip(*selected))
        new=np.stack([actor_progress_mask(xi,mi) for xi,mi in selected])
        old_actions=actor.run(None,{"public":x,"masks":masks})[1]
        replacements=actor.run(None,{"public":x,"masks":new})[1]
        if not (old_actions==6).all() or not (replacements==5).all():
            raise ValueError("deployed frozen actor did not reproduce the matched 6-to-5 switch")
        counts["M2_same_observation_A6_to_A5"]+=len(x)
    assert counts["M2_same_observation_A6_to_A5"]==712
    return dict(**counts,M2_actor_sha256=digest(model))


def build(prior,root,out):
    out.mkdir(parents=True,exist_ok=True)
    areas=dict(archived=prior/"paired-evaluation",regression=root/"regression",fresh=root/"fresh")
    baseline=read(ARCHIVE/"receipts/evaluation-coverage.json")
    identical(areas["archived"]/"ledger.jsonl",baseline["source_ledger_sha256"])
    plan=read(ARCHIVE/"receipts/evaluation-freeze.json")
    registration=read(root/"registration.json")
    old,_=business_rows(areas["archived"])
    reg,reg_errors=business_rows(areas["regression"])
    fresh,fresh_errors=business_rows(areas["fresh"])
    verify_selection(old,reg,fresh,registration)
    counterfactual=archived_policy_replay(prior,old)
    final=old|reg
    origin={k:("regression" if k in reg else "archived") for k in final}
    regression=snapshot(final,out,origin,areas,registration["models"])
    independent=snapshot(fresh,out,dict.fromkeys(fresh,"fresh"),areas,registration["models"])
    for name,records in [("per-scenario",regression),("fresh-m2",independent)]:
        csvout(out/f"{name}.csv",records,["method","train_seed","route_angle","layout","seed","evidence_group"])
    pairs=[dict(method=r["method"],route=r["route_angle"],layout=r["layout"],seed=r["seed"],
                previous=old[identity(r)]["reason"],current=r["reason"],previous_s=old[identity(r)]["elapsed_s"],
                current_s=r["elapsed_s"],previous_true_p5_mm=old[identity(r)]["true_p5_mm"],current_true_p5_mm=r["true_p5_mm"],
                yaw_deg=r["terminal_true_yaw_deg"],handoff=r["physical_handoff"],
                archive_native=old[identity(r)]["native_proof"],new_native=r["native_proof"]) for r in regression
           if r["evidence_group"]=="regression"]
    csvout(out/"retest-pairs.csv",pairs,[])
    write_stats(out,plan,final,fresh)
    shutil.copyfile(root/"registration.json",out/"registration.json")
    idle=sum(r["settled_A6_with_motion"] for r in regression+independent if r["method"]=="M2")
    hashes={name:digest(area/"ledger.jsonl") for name,area in areas.items()}
    discarded=root.with_name("m2-a6-source-window-diagnostic")/"regression"
    discarded_rows,_=business_rows(discarded) if (discarded/"ledger.jsonl").is_file() else ({},[])
    excluded={"path":str(discarded),"completed":len(discarded_rows),
              "counts":dict(Counter(row["reason"] for row in discarded_rows.values()))}
    summary=dict(excluded_source_window=excluded,ledgers=hashes,registration_sha256=digest(root/"registration.json"),merged_rows=len(regression),
                 frozen_actor_replay=counterfactual,archived=60,targeted_retests=12,new_m2=len(independent),infrastructure=dict(regression=reg_errors,fresh=fresh_errors),
                 M2_settled_A6_with_motion_after=idle,methods={m:dict(Counter(r["reason"] for r in regression
                    if r["method"]==m)) for m in sorted({r["method"] for r in regression})},
                 fresh_m2=dict(Counter(r["reason"] for r in independent)))
    (out/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    lines=["# 里程碑 2 名义条件最终验收表","",
       "同一训练初始化 7321，冻结权重。回归表覆盖原协议的 72 个方法–情景组合，其中 12 个重跑、60 个沿用 7c61210。"
       "B4 与 M1 专门重跑旧失败，因此这两行的合并率只能用于跟踪问题收口。另测的 8 个新情景仅运行 M2，按独立样本单列。","",
       f"首次调度与运行时源码写入时间重叠，整批剔除，其中已有 {excluded['completed']} 个封存终局。"
       "以下复测均按同一预注册清单和全批运行时哈希从头执行。","",
       *summary_table(regression),"","## M2 未见名义情景","",
       "| 路线 | 初角 | 种子 | 结局 | 节拍 s | P5 真距 mm | 终向误差 ° | 回正并交权 | 停稳且可行进时请求 A6 |",
       "|---:|---|---:|---|---:|---:|---:|---|---:|"]
    for r in independent:
        lines.append(f"| {r['route_angle']}° | {r['layout']} | {r['seed']} | {r['reason']} | {r['elapsed_s']:.2f} | "
                     f"{r['true_p5_mm']:.3f} | {r['terminal_true_yaw_deg']:.3f} | {'是' if r['physical_handoff'] else '否'} | {r['settled_A6_with_motion']} |")
    new_m2=[r for r in regression if r["method"]=="M2"]
    lines+=["","## M2 原八个回归情景","",
            "| 路线 | 初角 | 种子 | 原结局 → 复测结局 | 节拍 s | P5 真距 mm | 终向误差 ° | 回正并交权 |",
            "|---:|---|---:|---|---:|---:|---:|---|"]
    for r in new_m2:
        lines.append(f"| {r['route_angle']}° | {r['layout']} | {r['seed']} | {old[identity(r)]['reason']} → "
                     f"{r['reason']} | {r['elapsed_s']:.2f} | {r['true_p5_mm']:.3f} | {r['terminal_true_yaw_deg']:.3f} | "
                     f"{'是' if r['physical_handoff'] else '否'} |")
    early=[r for r in new_m2+independent if r["reason"]=="early_finish"]
    if early:
        lines+=["","## M2 提前报到复核","",
                "| 组 | 路线 | 种子 | P1 复核 | P1 驻留真距范围 mm | P1 奖励 | P5 真距 mm | P5 终向误差 ° | 回正交权 |",
                "|---|---:|---:|---|---:|---:|---:|---:|---|"]
        for r in early:
            window=(f"{r['p1_min_distance_mm']:.3f}–{r['p1_max_distance_mm']:.3f}"
                    if "p1_min_distance_mm" in r else "未定")
            lines.append(f"| {r['evidence_group']} | {r['route_angle']}° | {r['seed']} | {r['p1_true_verdict']} | {window} | "
                         f"{r.get('p1_awarded_bonus','未定')} | {r['true_p5_mm']:.3f} | {r['terminal_true_yaw_deg']:.3f} | "
                         f"{'是' if r['physical_handoff'] else '否'} |")
    fresh_ok=sum(r["success"] for r in independent)
    lines+=["",f"原 8 个 M2 情景从 0/8 完赛变为 {sum(r['success'] for r in new_m2)}/8，未见组为 {fresh_ok}/8。"
            f"新测的两组 M2 共 16 场，停稳且仍有其他合法动作时请求 A6 合计 {idle} 次。"
            "旧日志中的 712 次均位于 P5 公开估距 8–23 mm。固定同一批观测重放冻结 ONNX，712 次全部从 A6 变为 A5。","",
            f"固定模式基线逐帧回放覆盖原 B1 的 {counterfactual['B1_archived_actions_unchanged']} 个请求和 B2 的 "
            f"{counterfactual['B2_archived_actions_unchanged']} 个请求。新掩码下两法每次仍选择原动作。","",
            "P5 真距和 3° 终向来自最后一个有效物理毫秒的 CAD 路线终点与仿真刚体位姿。"
            "回正交权另核 H16 已进入回正、已居中、控制权已释放三个终局字段。P1 采用既有业务验收器，"
            "公开 P5 驻留半径 8 mm，P5 独立真距容差 50 mm。逐例表保留所有物理结局及任一轮和分轮舵角超差时长。","",
            "发生率取比例，连续指标取 rliable IQM。95% 区间使用 10,000 次按初角分层重采样。共同情景比较共享抽样索引。"
            "仅有一个训练初始化，区间仅覆盖本批情景变动。独立 M2 两条路线分别抽样。失败节拍按 135 s 计。","",
            "[原顺序配对与真距](retest-pairs.csv) · [72 行最终表](per-scenario.csv) · [未见 M2 八场](fresh-m2.csv) · "
            "[分指标区间](intervals.csv) · [注册清单](registration.json) · [台账摘要与 SHA-256](summary.json)","",
            "复现命令（WSL 工作区根目录）","","```bash",
            "~/.local/wing-rl/bin/python -m bench.a6_closure_report --prior ~/wing_tournament_runs/m2-focus8h-02 "
            "--run ~/wing_tournament_runs/m2-a6-final --out evidence/m2-a6-closure","```",""]
    lines+=timeout_notes(out)
    (out/"REPORT.md").write_text("\n".join(lines).rstrip()+"\n")
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ("prior","run","out"):
        ap.add_argument("--"+flag,required=True,type=Path)
    a=ap.parse_args()
    print(json.dumps(build(a.prior.resolve(),a.run.resolve(),a.out.resolve()),ensure_ascii=False))
