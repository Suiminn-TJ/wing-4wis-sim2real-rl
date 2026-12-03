"""Summarize one complete regression invocation, including every failed attempt."""
import argparse
import json
import os
from pathlib import Path

from .v2_regression import ROOT, candidates


def read(p):
    return json.loads(p.read_bytes())


def report(run):
    receipt = read(run/"regression.json")
    same_source = read(run/"sources.json") == candidates()
    passed = receipt["stage_1_tests_passed"] and same_source
    lines = ["# V2 验收状态", "", f"回归提交 `{receipt['head']}`。证据目录 `{run}`。",
             f"收集 {receipt['collected']} 项测试。失败或跳过 {len(receipt['failed_or_skipped'])} 项。"
             f"当前源码与回归指纹{'一致' if same_source else '有差异'}。",
             "", "| 阶段 | 基线 | 本批结果 |", "|---|---|---|",
             f"| 黄金回归与不变量 | 483 拍、RMS 15.04 mm、末差 2.88 mm | "
             f"{'回归通过' if passed else '门禁关闭'} |",
             "| 维护代码 | 归档初估 24,091 有效行，阶段二按用途核定正式分母 | 待阶段二 |",
             "| 训练 | 归档 2,850 局；200 局切片须独立实测 | 向量化、3D 和端到端倍率均待阶段三 |",
             "| 路线速度 | 原 M1 四工况的全尝试 IQM 分别为 104.37、98.87、111.545、99.985 s | 待阶段四 |",
             "", "## 本次四工况烟测", "", "| 引擎 | 工况 | 结局 | 耗时 s | 1 ms 步数 | 最小净空 mm | P5 真距 mm |",
             "|---|---|---|---:|---:|---:|---:|"]
    for c in receipt["routes"]:
        lines.append(f"| {c['engine']} | {c['condition']} | {c['reason']} | {c['elapsed_s']:.3f} | "
                     f"{c['native_steps']} | {1000*c['min_clearance_m']:.3f} | {c['true_p5_mm']:.3f} |")
    if len(receipt["routes"]) < 8:
        lines += ["", f"本批仅有 {len(receipt['routes'])}/8 份可计分路线回执。"]
    for p in sorted((run/"golden").glob("*/trajectory-regression.json")):
        a = read(p)["replay"]
        lines += ["", f"本批 {a['common_ticks']} 拍的 RMS 为 {a['rms_mm']:.8f} mm，末端差为 {a['endpoint_mm']:.8f} mm。"]
    for p in sorted((run/"golden").glob("*/h16-intervals-ns.json")):
        for engine, times in read(p).items():
            ms = [times[k]/1e6 for k in ("fast","switch_while_moving","exit_center")]
            lines.append(f"{engine} 的 H16 三类实测耗时为 {ms[0]:g}、{ms[1]:g}、{ms[2]:g} ms。")
    if receipt["failed_or_skipped"]:
        lines += ["", "## 未通过的测试", "", *["- `"+item+"`" for item in receipt["failed_or_skipped"]]]
    lines += ["", "本表按同一次回归的八场登记条件出具。四工况为 B2 开发烟测。"
              "本次四阶段总验收尚未通过，训练倍率和 M1 路线提速均无本分支实测值。"]
    out = run/"acceptance.md"
    out.write_text("\n".join(lines)+"\n")
    print(out)
    return passed


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path, nargs="?")
    args = cli.parse_args()
    base = Path(os.environ.get("V2_RUN_ROOT", Path.home()/"wing_mujoco_runs/v2-fast-minimal-verified"))
    run = args.run
    if run is None:
        attempts = sorted(base.glob("regression.*"), key=lambda x:x.stat().st_mtime_ns)
        if not attempts:
            cli.exit(2, "尚无本分支回归批次。先执行 make regression。\n")
        run = attempts[-1]
    if not (run/"regression.json").is_file():
        cli.exit(2, f"所选批次缺少完整回执：{run}\n")
    report(run)
    # This branch currently implements the first-stage evaluator only.
    cli.exit(1, "四阶段总验收尚未通过。\n")


if __name__ == "__main__":
    main()
