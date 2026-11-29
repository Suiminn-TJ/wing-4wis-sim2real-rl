"""Generate the final target results and a self-contained target section for the joint report."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .gazebo_figures import render
from .gazebo_release import RELEASE
from .gazebo_stats import CONTRASTS, read_rows, summarize
from .protocol import OUT, PROFILES, RUN


LABELS={"nominal":"标称","friction":"低摩擦","steer":"降舵速","delay":"加延迟","extreme":"极端组合"}


def show(x, scale=1., digits=2):
    if x["estimate"] is None: return "缺测"
    def f(v):return "缺测" if v is None else f"{scale*v:.{digits}f}"
    return f"{f(x['estimate'])} [{f(x['low95'])}, {f(x['high95'])}]"


def report(root,folder):
    rows=summarize(root,folder)
    render(root,folder)
    protocol=json.loads((OUT/"target-protocol.json").read_text())
    data=read_rows(root,protocol)
    stats={(r["statistic"],r["method"],r["reference"],r["condition"],r["metric"]):r for r in rows if r["scope"]=="overall"}
    model=json.loads(RELEASE.read_text())
    count=len(data)
    lines=["# Gazebo 零样本终审结果","",
           f"真实 Gazebo 使用原始 C919 碰撞网格与 440×32 雷达，完成注册的 {count} 场零样本测试。三个 MuJoCo 训练初始化共用 8 个新场景，覆盖两条路线和两类初始舵角。每个基线在同一组场景各运行一次。","",
           "连续量报告 IQM，发生率报告全尝试比例。95% 区间使用 10,000 次配对分层重采样，在路线及初始舵角层内重采样场景，同时重采样学习策略初始化。静态基线每个场景仅贡献一次。模型选择、提前停止和可视化代表初始化均已在源域冻结。失败节拍统一记为 135 s。",""]
    for field in PROFILES:
        lines += [f"## {LABELS[field]}","","|方法|合格 / 尝试|完赛率 % [95% CI]|全尝试节拍 s [95% CI]|成功节拍 s [95% CI]|最小净空 mm [95% CI]|",
                  "|---|---:|---:|---:|---:|---:|"]
        for method in protocol["methods"]:
            subset=[r for (m,_,_,c),r in data.items() if m==method and c==field]
            rate=lambda k:stats["method",method,None,field,k]
            lines.append(f"|{method}|{sum(r['success'] for r in subset)}/{len(subset)}|{show(rate('success'),100,1)}|"
                         f"{show(rate('capped_elapsed_s'))}|{show(rate('successful_elapsed_s'))}|{show(rate('min_clearance_m'),1000,1)}|")
        lines.extend(["","|方法|超时|提前报到|碰撞|落翼|H16 保护|P5 真距 IQM mm|超差 IQM s|最大原始 / 下发 / 实测跳变 °|",
                       "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
        for method in protocol["methods"]:
            subset=[r for (m,_,_,c),r in data.items() if m==method and c==field]
            n=Counter(r["reason"] for r in subset)
            def peak(key):
                valid=[r[key] for r in subset if r[key] is not None]
                return f"{max(valid):.2f}" if valid else "缺测"
            lines.append(f"|{method}|{n['timeout']}|{n['early_finish']}|{n['collision']}|{n['off_wing']}|{n['h16_fault']}|"
                         f"{show(stats['method',method,None,field,'true_p5_mm'])}|{show(stats['method',method,None,field,'tracking_excess_s'])}|"
                         f"{peak('max_raw_request_jump_deg')} / {peak('max_reference_jump_deg')} / {peak('max_actual_jump_deg')}|")
        lines.append("")
    lines.extend(["## 退化边界与排名变化","",
                  "与标称工况的配对差值按实际施加的摩擦、舵速及延迟记录。单因素工况包含本轮注册的具体剂量；相同工况名称下的剂量分配详见逐场表。","",
                  "|方法|工况|完赛率变化，百分点 [95% CI]|全尝试节拍变化 s [95% CI]|","|---|---|---:|---:|"])
    for m in protocol["methods"]:
        for f in PROFILES[1:]:
            d=lambda k:stats["minus_nominal",m,"nominal",f,k]
            lines.append(f"|{m}|{LABELS[f]}|{show(d('success'),100,1)}|{show(d('capped_elapsed_s'))}|")
    lines+=["","## 残差与强化学习的配对比较","",
            "负的节拍差表示左侧方法更快，正的完赛率差表示左侧方法合格更多。表中分别列示名义顺序、扰动顺序和配对区间。","",
            "|方法 − 参照|工况|完赛率差，百分点 [95% CI]|节拍差 s [95% CI]|相对标称节拍顺序|","|---|---|---:|---:|---|"]
    for m,b in CONTRASTS:
        for f in PROFILES:
            q=lambda k:stats["method_difference",m,b,f,k]
            base=stats["method_difference",m,b,"nominal","capped_elapsed_s"]
            cur=q("capped_elapsed_s")
            def sign(v):return 1 if v>0 else (-1 if v<0 else 0)
            def resolved(v):return v["low95"]>0 or v["high95"]<0
            status="标称参考"
            if f!="nominal":
                flip=sign(base["estimate"])*sign(cur["estimate"])<0
                status=("两工况各自的配对区间均排除 0" if resolved(base) and resolved(cur) else "两工况至少一侧区间含 0") if flip else "顺序未反转或点估计并列"
                if flip: status="点估计反转，"+status
            lines.append(f"|{m} − {b}|{LABELS[f]}|{show(q('success'),100,1)}|{show(cur)}|{status}|")
    lines+=["","## 决策证据","",
            f"代表 M1 初始化 {model['selected_on_source']['M1']}、M2 初始化 {model['selected_on_source']['M2']} 均在目标评测前按源域合格数及节拍选出。以下为同一注册场景，包含标称工况和低摩擦工况。",""]
    for method in ("M1","M2"):
        for field in ("nominal","friction"):
            n=f"{method}-{field}"
            lines += [f"![{n} 地面投影](trajectory-{n}.png)","",
                      f"[{method} {LABELS[field]} 逐决策回放]({n}-decisions.md) · [完整 CSV]({n}-decisions.csv)",""]
    lines+=["![同场景模式与节拍](timeline-friction.png)","","![源域验证曲线](source-validation.png)","",
            "[逐情景 CSV](per-scenario.csv) · [逐情景 JSON](per-scenario.json) · [全指标、分路线与初角区间](iqm-paired-ci.csv)"]
    (folder/"Gazebo零样本终审结果.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-root",default=RUN/"gazebo-target",type=Path)
    p.add_argument("--out",default=OUT/"target",type=Path)
    a=p.parse_args();report(a.run_root,a.out)
