"""Report the selected cohort's gate results and the untouched downstream baselines."""
import argparse
import json
import os
from pathlib import Path

from .v2_regression import ROOT, candidates, evidence_digests


def read(p):
    return json.loads(p.read_bytes())


def report(run):
    receipt = read(run/"regression.json")
    same = read(run/"sources.json") == candidates()
    manifest = run/"native-sha256.json"
    valid = manifest.is_file() and read(manifest) == evidence_digests(run)
    routes = receipt["routes"]
    full = receipt["eight_route_receipts"]
    official = receipt["stage_1_tests_passed"] and full and same and valid
    passed = sum(c["reason"]=="success" and all(w["qualified"] for w in (c.get("native_dwells") or {}).values())
                 and bool(c.get("native_dwells")) for c in routes)
    result = "通过" if official else "未通过"
    lines = ["# V2 工程验收", "", f"实测提交 `{receipt['head']}`，证据目录 `{run}`。",
             f"登记回执 {len(routes)}/8。源码指纹{'一致' if same else '有差异'}，"
             f"原生证据哈希{'已核对' if valid else '未核准'}。", "",
             "| 目标 | 归档基线 | 本批实测 |", "|---|---|---|",
             f"| 黄金回归和不变量 | 483 拍，RMS ≤15.04 mm，末差 ≤2.88 mm | 阶段一{result}。"
             f"测试 {receipt['collected']} 项，失败或跳过 {len(receipt['failed_or_skipped'])} 项。B2 完赛 {passed}/{len(routes)} |",
             "| 维护 LOC | 重构前初估 24,091 行，正式分母待按用途复核 | 阶段二未启动，尚无验收降幅 |",
             "| 训练 | 2,850 局，1,585,238 次有效决策，313,004.1 仿真秒，累计 51.7762 工人小时 | "
             "阶段三未启动。200 局切片、2,565 局向量化、285 局原生 3D、同质量收敛及端到端耗时均待实测 |",
             "| 路线速度 | 原 M1 的逐工况全尝试 IQM 见下表 | 阶段四未启动。M1 耗时倍率、冻结与快速包络的物理下界均待实测或计算 |"]
    for p in sorted((run/"golden").glob("*/trajectory-regression.json")):
        pair = read(p)
        for k,label in (("archive_common_window","归档"),("replay","本批")):
            a = pair[k]
            lines += ["", f"{label}共同轨迹 {a['common_ticks']} 拍，RMS {a['rms_mm']:.8f} mm，末差 {a['endpoint_mm']:.8f} mm。"]
    for p in sorted((run/"golden").glob("*/h16-intervals-ns.json")):
        for engine,times in read(p).items():
            ms = [times[k]/1e6 for k in ("fast","switch_while_moving","exit_center")]
            lines.append(f"{engine} 实测 H16 快切、运动换模、退出交权分别为 {ms[0]:g}、{ms[1]:g}、{ms[2]:g} ms。")
    for p in sorted((run/"golden").glob("*/original-delayed-rpm.json")):
        n = sum(c["native_window"] is not None for c in read(p))
        lines += ["",f"原始延迟 P5 证据已恢复 {n}/6，已验证的新增轨迹另列在终端诊断中。"]
    lines += ["","## B2 同源码八场烟测","","| 引擎 | 工况 | 结局 | 耗时 s | 原生毫秒 | 最小净空 mm | P5 真距 mm |",
              "|---|---|---|---:|---:|---:|---:|"]
    for c in sorted(routes,key=lambda r:(r["engine"],list(("nominal","friction","steer","extreme")).index(r["condition"]))):
        lines.append(f"| {c['engine']} | {c['condition']} | {c['reason']} | {c['elapsed_s']:.3f} | "
                     f"{c['native_steps']} | {1000*c['min_clearance_m']:.3f} | {c['true_p5_mm']:.3f} |")
    if routes:
        safe = sum(c["observed_hits"]==0 and c["min_clearance_m"]>=.050 for c in routes)
        preferred = sum(c["preferred_clearance_pass"] for c in routes)
        lines += ["",f"零原生接触事件且最低净空 ≥50 mm 为 {safe}/{len(routes)}，"
                  f"≥70 mm 为 {preferred}/{len(routes)}。净空最小值已按冻结柱体和翼缘评分复算。"]
    original = read(ROOT/"evidence/sim2sim/fast/per-scenario.json")
    lines += ["","## 归档 M1 路线基线","","| 工况 | 完赛 | 全尝试 IQM s | 最小净空 mm | P5 真距范围 mm |",
              "|---|---:|---:|---:|---:|"]
    for condition in ("nominal","friction","steer","extreme"):
        trials = [r for r in original if r["method"]=="M1" and r["condition"]==condition]
        times = sorted(r["capped_elapsed_s"] for r in trials)
        if len(times)!=8:
            raise ValueError("wrong frozen M1 cohort")
        iqm = sum(times[2:6])/4
        distances = [r["true_p5_mm"] for r in trials]
        lines.append(f"| {condition} | {sum(r['success'] for r in trials)}/8 | {iqm:g} | "
                     f"{min(r['min_clearance_m'] for r in trials)*1000:.3f} | {min(distances):.3f}–{max(distances):.3f} |")
    if receipt["failed_or_skipped"]:
        lines += ["","## 未通过的测试","",*["- `"+item+"`" for item in receipt["failed_or_skipped"]]]
    lines += ["","归档 M1 与本次 B2 对应不同策略和样本，路线提速倍率留待阶段四同场配对。"
              "不变量逐条判定及复现命令见仓库 `docs/invariants_report.md`。"]
    path = run/"acceptance.md"
    path.write_text("\n".join(lines)+"\n")
    print(path)
    return {"regression":"passed" if official else "failed","loc":"pending","training":"pending","speed":"pending"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path,nargs="?")
    args = cli.parse_args()
    base = Path(os.environ.get("V2_RUN_ROOT",Path.home()/"wing_mujoco_runs/v2-fast-minimal-verified"))
    run = args.run
    if run is None:
        attempts = sorted(base.glob("regression.*"),key=lambda p:p.stat().st_mtime_ns)
        if not attempts:
            cli.exit(2,"尚无本分支回归批次。先执行 make regression。\n")
        run = attempts[-1]
    if not (run/"regression.json").is_file():
        cli.exit(2,f"所选批次缺少完整回执 {run}\n")
    gates = report(run)
    (run/"gates.json").write_text(json.dumps(gates,indent=2)+"\n")
    if any(v!="passed" for v in gates.values()):
        cli.exit(1,"四阶段总验收尚未通过。\n")


if __name__ == "__main__":
    main()
