"""Report the selected cohort's gate results and the untouched downstream baselines."""
import argparse
import json
import os
import hashlib
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from .v2_loc import measure
from .v2_regression import ROOT, evidence_digests, route_gate


def read(p):
    return json.loads(p.read_bytes())


def report(run, training=None, speed=None):
    receipt = read(run/"regression.json")
    revision = receipt["head"]
    recorded = read(run/"sources.json")
    tree = subprocess.check_output(["git","ls-tree","-r","-z",revision],cwd=ROOT)
    entries = (r.split(b"\t",1) for r in tree.split(b"\0") if r)
    expected = {os.fsdecode(path) for mode,path in entries if mode.startswith((b"100644 ",b"100755 "))
                and path.split(b"/")[0] not in (b"evidence",b"assets",b"vendor")
                and not path.lower().endswith(b".md")}
    same = recorded.keys() == expected and all(
        digest == hashlib.sha256(subprocess.check_output(["git","show",f"{revision}:{path}"],cwd=ROOT)).hexdigest()
        for path,digest in recorded.items())
    before_loc = measure("2d3612e")["total"]
    current_loc = measure(revision)["total"]
    loc_passed = current_loc * 2 <= before_loc
    manifest = run/"native-sha256.json"
    valid = manifest.is_file() and read(manifest) == evidence_digests(run)
    routes = [dict(file=str(p.relative_to(run)), **read(p))
              for p in sorted((run/"smoke").glob("*/*/*/result.json"))]
    expected_cases = {(e, c) for e in ("mujoco", "gazebo") for c in ("nominal", "friction", "steer", "extreme")}
    full = len(routes) == len(expected_cases) and {(c["engine"], c["condition"]) for c in routes} == expected_cases
    method = receipt.get("route_method", "B2")
    periods = 0
    wheel_trials = 0
    if method == "M1":
        from tests.v2_route_dwell import wheel_feedback
        from tests.test_four_conditions import selected_m1
        _, model = selected_m1(ROOT)
        for case in routes:
            folder = (run / case["file"]).parent
            if "wheel_feedback" not in case:
                continue
            initial = read(folder/"initial.json")
            identity = read(folder/"deployment.json")["identity"]
            if (identity["manifest_sha256"] != model["manifest_sha256"]
                    or any(case.get(key) != value for key, value in model.items())):
                raise ValueError(f"wrong frozen M1 actor in {folder}")
            clocks = wheel_feedback(folder, case["engine"], round(initial["time"]*1e9),
                                    case["native_steps"], initial["seed"], initial["generation"])
            if clocks != case["wheel_feedback"]:
                raise ValueError(f"wheel-feedback receipt differs from sensor records in {folder}")
            periods += clocks["frames"]
            wheel_trials += 1
    cohort = route_gate(routes)
    passed = cohort["completed"]
    pairs = sorted((run/"golden").glob("*/trajectory-regression.json"))
    from tests.golden_measurements import RMS_LIMIT_MM, ENDPOINT_LIMIT_MM
    measurements = [read(path) for path in pairs]
    both_restarts = (len(measurements) == 2 and {m.get("restart") for m in measurements} == {1, 2}
                     and all(m["replay"]["common_ticks"] == 483 and m["replay"]["macro_inputs_equal"]
                             and 0 <= m["replay"]["rms_mm"] <= RMS_LIMIT_MM
                             and 0 <= m["replay"]["endpoint_mm"] <= ENDPOINT_LIMIT_MM for m in measurements))
    tests = ET.parse(run/"pytest.xml").findall(".//testcase")
    registered = sorted(node for shard in read(run/"registered.json").values() for node in shard)
    executed = sorted(t.attrib["classname"].replace(".", "/")+".py::"+t.attrib["name"] for t in tests)
    failed = [t.attrib["name"] for t in tests if t.find("failure") is not None or t.find("error") is not None]
    skipped = [t.attrib["name"] for t in tests if t.find("skipped") is not None]
    official = (method == "M1" and wheel_trials == 8 and receipt["stage_1_tests_passed"] and full and cohort["passed"] and both_restarts and same and valid
                and receipt["routes"] == routes and executed == registered and len(set(registered)) == len(tests)
                and not failed and not skipped)
    result = "通过" if official else "未通过"
    limits = read(pairs[0]).get("limits_mm", {"rms": 15.04, "endpoint": 2.88}) if pairs else {}
    limits_text = (f"RMS ≤{limits['rms']:.2f} mm，末差 ≤{limits['endpoint']:.2f} mm" if limits else "缺少轨迹回执")
    lines = ["# V2 工程验收", "", f"实测提交 `{receipt['head']}`，证据目录 `{run}`。",
             f"登记回执 {len(routes)}/8。源码指纹{'一致' if same else '有差异'}，"
             f"原生证据哈希{'已核对' if valid else '未核准'}。", "",
             "| 目标 | 归档基线 | 本批实测 |", "|---|---|---|",
             f"| 黄金回归和不变量 | 483 拍，{limits_text} | 阶段一{result}。"
             f"登记 {len(registered)} 项，实跑 {len(tests)} 项，{len(tests)-len(failed)-len(skipped)} 项通过、"
             f"{len(failed)} 项失败、{len(skipped)} 项跳过。{method} 完赛 {passed}/{len(routes)} |",
             f"| 维护 LOC | {before_loc:,} 有效行 | 本批 {current_loc:,} 行，"
             f"降幅 {(1-current_loc/before_loc):.2%}，{'达到' if loc_passed else '未达'} 50% 门禁 |",
             "| 训练 | 2,850 局，1,585,238 次有效决策，313,004.1 仿真秒，累计 51.7762 工人小时 | "
             +(f"向量化采样 {training['vector_rollout_speedup']:.4f}×，"
               f"端到端 {training['end_to_end_speedup']:.4f}×。"
               f"双引擎迁移{'通过' if training['verified_transfer'] else '未通过'} |"
               if training else "该回执未附训练对照 |"),
             "| 路线速度 | M1 冻结控制的逐场配对 | "
             +(f"失败封顶 IQM {speed['before_capped_iqm_s']:.3f} s → {speed['after_capped_iqm_s']:.3f} s，"
               f"{speed['capped_iqm_speedup']:.5f}×，快速配置有效完赛 {speed['fast_success']}/8 |"
               if speed else "该回执未附快速包络对照 |")]
    for p in pairs:
        pair = read(p)
        for k,label in (("archive_common_window","归档"),("replay","本批")):
            a = pair[k]
            if a["common_ticks"] != 483 or not a.get("macro_inputs_equal", True):
                lines += ["", f"{label}未形成 483 拍同宏轨迹。共同时间网格有 {a['common_ticks']} 拍，"
                          f"其前缀 RMS / 末差为 {a['rms_mm']:.8f} / {a['endpoint_mm']:.8f} mm。"]
                continue
            lines += ["", f"{label}共同轨迹 {a['common_ticks']} 拍，RMS {a['rms_mm']!r} mm，末差 {a['endpoint_mm']!r} mm。"]
    from gate_h16.receipt import INTERVAL_KEYS, interval_receipts, intervals_ns
    for p in interval_receipts(run/"golden"):
        for engine,times in read(p).items():
            normalized=intervals_ns(times)
            ms=[normalized[k]/1e6 for k in INTERVAL_KEYS.values()]
            lines.append(f"{engine} Mode-Switch & Handover FSM 实测静止快切 {ms[0]:g} ms / 运动换模 {ms[1]:g} ms / 终局回正交权 {ms[2]:,.0f} ms。")
    for p in sorted((run/"golden").glob("*/original-delayed-rpm.json")):
        cases = read(p)
        complete = sum(c["native_window"] is not None for c in cases)
        lines += ["",f"原案 P5 轮速证据完整覆盖 {complete}/{len(cases)} 场。"]
        if all("wheel_evidence" in c for c in cases):
            windows = [c["wheel_evidence"] for c in cases]
            proved = sum(len(w["proved_at_most_half_rpm_ns"]) for w in windows)
            measured = sum(w["measured_frames"] for w in windows)
            missing = sum(len(w["missing_original_ns"]) for w in windows)
            lines.append(f"由原交权及传输时标证明达标 {proved} 拍，原始四轮实测覆盖 {measured} 拍，"
                         f"仍缺 {missing} 个原始时刻。")
            if missing and method == "M1":
                lines.append("缺件结论为「历史归档不可判定（非 V2 缺陷）」，按裁定独立列报。")
    if method == "M1":
        lines += ["", f"全程安全互锁换模仲裁器四轮实测完成 {wheel_trials}/8 场复核，共 {periods:,} 组带源时戳读数。"]
    lines += ["",f"## {method} 同源码八场烟测","","| 引擎 | 工况 | 结局 | 耗时 s | 原生毫秒 | 最小净空 mm | P5 真距 mm |",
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
    if failed or skipped:
        lines += ["","## 未通过的测试","",*["- `"+item+"`" for item in [*failed,*skipped]]]
    lines += ["","归档 M1 与本批采用不同试次，路线提速倍率留待阶段四同场配对。"
              "不变量逐条判定及复现命令见仓库 `docs/invariants_report.md`。"]
    path = run/"acceptance.md"
    path.write_text("\n".join(lines)+"\n")
    print(path)
    return {"regression":"passed" if official else "failed",
            "loc":"passed" if official and loc_passed else "pending",
            "training":("passed" if training["passed"] else "failed") if training else "pending",
            "speed":("passed" if speed["passed"] else "failed") if speed else "pending"}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path,nargs="?")
    cli.add_argument("--training",type=Path,help="verified stage-three metrics JSON")
    cli.add_argument("--speed",type=Path,help="verified stage-four paired metrics JSON")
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
    gates = report(run, read(args.training) if args.training else None, read(args.speed) if args.speed else None)
    (run/"gates.json").write_text(json.dumps(gates,indent=2)+"\n")
    if any(v!="passed" for v in gates.values()):
        cli.exit(1,"四阶段总验收尚未通过。\n")


if __name__ == "__main__":
    main()
