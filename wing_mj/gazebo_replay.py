"""Rebuild macro tables and same-input ablations from private post-run Gazebo evidence."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np

from gate_b.planning.model import estimate_time, option
from gate_b.tournament_eval.bundle import locate
from gate_b.tournament_eval.deployment import TournamentActor
from .gazebo_eval import ARCHIVED
from .gazebo_release import BUNDLES
from .gazebo_stats import write_csv

WHEEL = ("fl","fr","rl","rr")


def read_trial(root,row):
    with gzip.open(root/row["controls"],"rt") as f:
        ticks = [json.loads(line) for line in f]
    events = [json.loads(s) for s in (root/row["decisions_log"]).read_text().splitlines()]
    requests = [e for e in events if e["op"] == "request"]
    ends = [e for e in events if e["op"] == "transition"]
    if not len(requests)==len(ends)==row["decisions"] or not ticks or len(ticks)!=row["control_intervals"]:
        raise ValueError("decision or control tape differs from the sealed episode count")
    if any(abs(a["end_s"]-b["start_s"])>1e-7 for a,b in zip(ticks,ticks[1:])):
        raise ValueError("representative control tape contains a gap")
    if abs(sum(e["tau"] for e in ends)-row["elapsed_s"])>1e-6:
        raise ValueError("representative decision durations do not cover the complete episode")
    return ticks,requests,ends


def tick_flags(t):
    d = t["delivered"]
    if d is None:
        return False,False
    before = t["selection_before"]
    pivot = d["pivot"] if d["mode"] == 4 else None
    target = [d["mode"],pivot]
    exiting = d["exiting"]
    return (not exiting and (before != target or t["phase_before"] != "drive"
                              or t["phase_after"] != "drive")), exiting


def ablated(x):
    stripped = np.asarray(x,dtype=np.float32).copy()
    stripped[:8] = 0.
    for start in (52,68,84):
        stripped[start:start+4] = 0.
    return stripped


def decisions(root,row):
    ticks, requests, ends = read_trial(root,row)
    local, at_wire = defaultdict(list), defaultdict(list)
    for t in ticks:
        local[t["serial"]].append(t)
        if t["delivered"] is not None:
            at_wire[t["delivered"]["serial"]].append(t)
    start = requests[0]["sim_t"]
    records = []
    for serial,(req,end) in enumerate(zip(requests,ends,strict=True),1):
        slab, wire = local[serial],at_wire[serial]
        initial = slab[0]
        if req["requested"] != end["requested"] or abs(end["tau"] - (slab[-1]["end_s"]-initial["start_s"])) > 1e-7:
            raise ValueError("decision interval and native control trace disagree")
        intervals = [(t["end_s"]-t["start_s"], *tick_flags(t), t["active"]) for t in wire]
        durations = {field:sum(h for h,sw,ex,act in intervals if flag(sw,ex,act)) for field,flag in (
            ("switch_s",lambda sw,ex,act:sw),("exit_s",lambda sw,ex,act:ex),("active_s",lambda sw,ex,act:act))}
        angle = np.rad2deg(initial["public_steer_before"])
        pivots = sorted(set(tuple(t["delivered"]["pivot"]) for t in wire))
        rec = dict(serial=serial,start_s=req["sim_t"]-start,end_s=end["sim_t"]-start,
                   leg_before=initial["leg"],leg_after=slab[-1]["leg"],settled=initial["public_settled_before"],
                   **{f"{w}_deg":float(v) for w,v in zip(WHEEL,angle)},
                   legal_mask="".join("1" if v else "0" for v in req["masks"]),
                   requested=req["requested"],executed=req["executing"],wire_actions=sorted(set(t["delivered"]["action"] for t in wire)),
                   modes=sorted(set(t["delivered"]["mode"] for t in wire)),pivots=pivots,
                   tau_s=end["tau"],**durations, clearance_min_20ms_m=min(t["true_clearance_m"] for t in slab))
        first_wire = wire[0] if wire else None
        rec["wire_first_s"] = first_wire["end_s"]-start if first_wire else None
        rec["wire_first_settled"] = first_wire["settled"] if first_wire else None
        rec["wire_first_clearance_m"] = first_wire["true_clearance_m"] if first_wire else None
        for i,w in enumerate(WHEEL):
            rec[f"wire_{w}_deg"] = (float(np.rad2deg(first_wire["measured_steer_rad"][i]))
                                    if first_wire else None)
        records.append(rec)
    return ticks,requests,records


def alternative_choices(root,row,requests,records):
    primary,fit = row["method"],row["train_seed"]
    variant = {"M1":"M1-no-residual","M2":"M2-no-steer"}[primary]
    timing = np.asarray(json.loads((ARCHIVED/"B4/static/timing.json").read_text())["coefficients"])
    with TournamentActor(locate(BUNDLES,variant,fit),variant,fit) as ablate, \
         TournamentActor(locate(BUNDLES,primary,fit),primary,fit) as exact:
        for req, r in zip(requests,records,strict=True):
            common = np.asarray(req["public"],dtype=np.float32)
            masks = np.asarray(req["masks"],dtype=bool)
            if exact.act(common,masks) != r["requested"]:
                raise ValueError("frozen full policy failed deterministic same-input replay")
            x = ablated(common) if primary == "M2" else common
            a = ablate.act(x,masks)
            r["counterfactual_method"] = variant
            r["counterfactual_action"] = int(a)
            r["counterfactual_changed"] = int(a) != r["requested"]
            r["whitebox_requested_option_s"] = estimate_time(option(common,r["requested"]),timing)
            r["whitebox_alternative_option_s"] = estimate_time(option(common,int(a)),timing)


def save_table(folder,name,row,replay):
    _,requests,records = replay
    alternative_choices(folder,row,requests,records)
    write_csv(folder/f"{name}-decisions.csv",records)
    header = ["时刻 s","所处段","舵角 FL/FR/RL/RR °","已停稳","A0→A6 掩码","请求 / 执行",
              "模式/支点","选项 s","H16 换模 s","主动执行 s","回正交权 s","净空 mm","同状态消融"]
    lines = [f"# {row['method']} · {row['condition']} · seed {row['seed']}",
             "",f"源域选定初始化 {row['train_seed']}。控制拍为 20 ms。换模、主动执行及退出耗时按到达底盘的命令所属选项累计；选项总历时按决策起止。净空取该选项内 20 ms 评分采样的最小值，原始逐毫秒全局最小值为 {row['min_clearance_m']*1000:.1f} mm。","",
             "|"+"|".join(header)+"|","|"+"|".join(["---"]*len(header))+"|"]
    for r in records:
        angle="/".join(f"{r[w+'_deg']:.1f}" for w in WHEEL)
        cells=[f"{r['start_s']:.2f}",f"→P{r['leg_before']+1}",angle,"是" if r["settled"] else "否",r["legal_mask"],
               f"A{r['requested']} / A{r['executed']}",f"{r['modes']} / {r['pivots']}",f"{r['tau_s']:.2f}",
               f"{r['switch_s']:.2f}",f"{r['active_s']:.2f}",f"{r['exit_s']:.2f}",
               f"{1000*r['clearance_min_20ms_m']:.1f}",f"A{r['counterfactual_action']}"]
        lines.append("|"+"|".join(cells)+"|")
    lines += ["","## 同公共输入的反事实",""]
    changed = [r for r in records if r["counterfactual_changed"]]
    candidates = changed or records
    picks = []
    for key in (lambda r:r["clearance_min_20ms_m"],lambda r:-abs(r["whitebox_alternative_option_s"]-r["whitebox_requested_option_s"]),lambda r:-r["end_s"]):
        unseen = [r for r in candidates if r not in picks]
        if unseen:
            picks.append(min(unseen,key=key))
    lines.append(f"冻结主策略原决策回放 {len(records)}/{len(records)} 一致。消融重放保持掩码和配对初始化一致，{len(changed)}/{len(records)} 个时刻改选了动作。")
    for r in picks:
        lines.extend(["",f"- {r['start_s']:.2f} s，前往 P{r['leg_before']+1}。主策略 A{r['requested']}，{r['counterfactual_method']} A{r['counterfactual_action']}。"
            f"同一公开状态下，B4 标定模型预测两项历时分别为 {r['whitebox_requested_option_s']:.2f} s 和 {r['whitebox_alternative_option_s']:.2f} s。主动作实测 {r['tau_s']:.2f} s，20 ms 评分最低净空 {r['clearance_min_20ms_m']*1000:.1f} mm。"
            "替代动作的实际轨迹与净空在这次回放中未采集。"])
    (folder/f"{name}-decisions.md").write_text("\n".join(lines)+"\n")
