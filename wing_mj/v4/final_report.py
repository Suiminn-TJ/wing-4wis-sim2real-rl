"""Final V4 cohort audit, paired bootstrap and publication report."""

import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from shutil import copyfile
import warnings

import numpy as np

from .final_eval import METHODS, RL, SCENES
from .native import TIME_CAP
from .route import CONDITIONS, FAMILIES, FIT_SEEDS, FLOOR, HOLDOUT_SEEDS, heldout_fixture

N_BOOT = 10_000
BOOT_SEED = 2026120405
METRICS = {
    "finish": ("Finish rate", "mean", 100., "%", True),
    "no_collision": ("Collision-free", "mean", 100., "%", True),
    "no_fall": ("Fall-free", "mean", 100., "%", True),
    "min_clearance_m": ("Minimum clearance", "min", 1000., "mm", True),
    "at_least_50": ("Clearance >=50 mm", "mean", 100., "%", True),
    "at_least_70": ("Clearance >=70 mm", "mean", 100., "%", True),
    "protection": ("Examiner stops", "mean", 100., "/100", False),
    "cte_rms_m": ("Cross-track RMS", "mean", 1000., "mm", False),
    "cte_p95_m": ("Cross-track P95", "mean", 1000., "mm", False),
    "cte_max_m": ("Cross-track max", "max", 1000., "mm", False),
    "yaw_rms_deg": ("Heading RMS", "mean", 1., "deg", False),
    "yaw_p95_deg": ("Heading P95", "mean", 1., "deg", False),
    "terminal_median": ("Terminal position median", "p50", 1000., "mm", False),
    "terminal_p95": ("Terminal position P95", "p95", 1000., "mm", False),
    "terminal_heading_deg": ("Terminal heading error", "mean", 1., "deg", False),
    "capped_s": ("Capped time IQM", "iqm", 1., "s", False),
    "successful_s": ("Successful time IQM", "iqm", 1., "s", False),
    "reversals": ("Reversals", "mean", 1., "/run", False),
    "travelled_m": ("Distance travelled", "mean", 1., "m", False),
    "effective_switches": ("Effective ordinary switches", "mean", 1., "/run", True),
    "ineffective_switches": ("Ineffective corner switches", "mean", 1., "/run", False),
    "raw_steering_jump_deg": ("Largest raw steering jump", "max", 1., "deg", False),
    "steering_excess_s": ("Steering tracking excess", "mean", 1., "s", False),
    "decision_p50_ms": ("Decision P50", "mean", 1., "ms", False),
    "decision_p95_ms": ("Decision P95", "mean", 1., "ms", False),
    "onnx_p50_ms": ("ONNX P50", "mean", 1., "ms", False),
    "onnx_p95_ms": ("ONNX P95", "mean", 1., "ms", False),
}
DIMENSIONS = {
    "完赛": ("finish", "no_collision", "no_fall"),
    "净空": ("min_clearance_m", "at_least_50", "at_least_70", "protection"),
    "横向": ("cte_rms_m", "cte_p95_m", "cte_max_m"),
    "位姿": ("yaw_rms_deg", "yaw_p95_deg", "terminal_median", "terminal_p95", "terminal_heading_deg"),
    "效率": ("capped_s",),
    "执行质量": ("ineffective_switches", "raw_steering_jump_deg", "steering_excess_s"),
    "实时性": ("decision_p50_ms", "decision_p95_ms"),
}
FIXED_MODES = {"Mode-1-Only": 1, "Mode-1-Shuffle": 1, "Mode-2-Only": 2, "B2": 5}
PRIMARY = ("finish", "min_clearance_m", "cte_rms_m", "yaw_rms_deg", "capped_s",
           "steering_excess_s", "decision_p95_ms")
SLUGS = ("fig1_radar_pareto", "fig2_forest_ci", "fig3_task_condition_heatmap",
         "fig4_accuracy_safety_distributions", "fig5_actuator_health_maneuvers",
         "fig6_hero_trajectory_timeline")


def tag(family, seed, condition, method, fit):
    return f"{family}-{seed}-{condition}-{'V4-RL' if method == RL else method}-{fit}"


def save_csv(path, rows, keys=None):
    if keys is None:
        keys = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def measured(raw, ppo_raw):
    from .compat_d import survey

    rows = []
    for family, domain, seed, method in product(SCENES, CONDITIONS, HOLDOUT_SEEDS, METHODS):
        fixture = survey() if family == "D" else heldout_fixture(family, seed)
        for fit in FIT_SEEDS if method == RL else (0,):
            key = tag(family, seed, domain, method, fit)
            path = (ppo_raw if method == RL else raw) / (key + ".json")
            r = json.loads(path.read_text())
            expected = (family, domain, seed, method, fit, fixture.fingerprint, 1)
            if tuple(r[k] for k in ("family", "condition", "seed", "method", "fit_seed", "fixture", "schema")) != expected:
                raise ValueError(f"unregistered benchmark case {key}")
            if family != "D" and method == RL and r.get("terminal_corridor_alignment") is not True:
                raise ValueError(f"missing terminal corridor supervisor receipt: {key}")
            if (not math.isclose(r["elapsed_s"] * 1e3, r["examiner_steps"], abs_tol=1e-7)
                    or r["examiner_steps"] <= 0 or r["max_corner_step_m"] > .003
                    or len(r["switch_events"]) != r["switches"]):
                raise ValueError(f"broken native sample ledger {key}")
            fixed_mode = FIXED_MODES.get(method)
            if fixed_mode and (r["switches"] or not math.isclose(r[f"mode_{fixed_mode}_fraction"], 1.)):
                raise ValueError(f"fixed-mode run left its assigned mode: {key}")
            if method == "Mode-1-Direct" and any(e["after"] not in (1, 2) for e in r["switch_events"]):
                raise ValueError(f"Mode-1-Direct used an unassigned mode: {key}")
            finish = r["outcome"] == "success"
            yaw_ok = r["terminal_heading_deg"] <= 3. + 1e-6
            if finish and (r["terminal_position_m"] > .050 + 1e-7 or not yaw_ok):
                raise ValueError(f"invalid terminal claim {key}")
            r.update(finish=int(finish), no_collision=int(not r["collisions"]), no_fall=int(not r["off_wing"]),
                     at_least_50=int(r["min_clearance_m"] >= FLOOR),
                     at_least_70=int(r["min_clearance_m"] >= .070),
                     terminal_median=r["terminal_position_m"], terminal_p95=r["terminal_position_m"],
                     capped_s=r["elapsed_s"] if finish else TIME_CAP,
                     successful_s=r["elapsed_s"] if finish else None)
            rows.append(r)
    return rows


def estimate(values, method):
    if method == "iqm":
        ordered = np.sort(values, axis=-1)
        n = np.isfinite(ordered).sum(axis=-1, keepdims=True)
        i = np.arange(ordered.shape[-1])
        weights = np.maximum(0., np.minimum(i + 1., n * .75) - np.maximum(i, n * .25))
        return np.divide(np.nansum(weights * ordered, axis=-1), np.squeeze(n, axis=-1) * .50,
                         out=np.full(n.shape[:-1], np.nan), where=np.squeeze(n, axis=-1) > 0)
    if method == "min":
        return np.nanmin(values, axis=-1)
    if method == "max":
        return np.nanmax(values, axis=-1)
    if method == "p50":
        return np.nanmedian(values, axis=-1)
    if method == "p95":
        return np.nanpercentile(values, 95, axis=-1)
    return np.nanmean(values, axis=-1)


def matrix(rows, families, conditions=tuple(CONDITIONS)):
    strata = list(product(families, conditions))
    index = {(r["family"], r["condition"], r["seed"], r["method"], r["fit_seed"]): r for r in rows}
    return {m: {metric: np.array([[[index[f, d, s, m, k if m == RL else 0][metric] for k in FIT_SEEDS]
                                  for s in HOLDOUT_SEEDS] for f, d in strata], dtype=float)
                for metric in METRICS} for m in METHODS}


def bootstrap(rows, families, scope):
    data = matrix(rows, families)
    n = len(families) * len(CONDITIONS)
    rng = np.random.default_rng(BOOT_SEED)
    case = rng.integers(len(HOLDOUT_SEEDS), size=(N_BOOT, n, len(HOLDOUT_SEEDS), 1))
    fit = rng.integers(len(FIT_SEEDS), size=(N_BOOT, 1, 1, len(FIT_SEEDS)))
    strata = np.arange(n)[None, :, None, None]
    absolute, effects = [], []

    def receipt(name, metric, estimate_value, draws):
        limit = np.nanpercentile(draws, [2.5, 97.5]) if np.isfinite(draws).any() else [np.nan, np.nan]
        pack = [float(x) if np.isfinite(x) else None for x in [estimate_value, *limit]]
        return dict(scope=scope, method=name, metric=metric, point=pack[0], lo=pack[1], hi=pack[2],
                    replicates=N_BOOT, finite_replicates=int(np.isfinite(draws).sum()))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for metric, (_, reducer, scale, _, _) in METRICS.items():
            points, draws = {}, {}
            for method in METHODS:
                x = data[method][metric]
                points[method] = scale * estimate(x.ravel(), reducer)
                sampled = x[strata, case, fit].reshape(N_BOOT, -1)
                draws[method] = scale * estimate(sampled, reducer)
                absolute.append(receipt(method, metric, points[method], draws[method]))
            for method in METHODS[:-1]:
                effects.append(receipt(method, metric, points[RL] - points[method], draws[RL] - draws[method]))
    return absolute, effects


def cohorts(rows):
    out = []
    for family, condition, method in product(SCENES, CONDITIONS, METHODS):
        group = [r for r in rows if (r["family"], r["condition"], r["method"]) == (family, condition, method)]
        out.append(dict(family=family, condition=condition, method=method, n=len(group),
                        finish=sum(r["finish"] for r in group),
                        capped_iqm_s=float(estimate(np.asarray([r["capped_s"] for r in group]), "iqm")),
                        min_mm=1000 * min(r["min_clearance_m"] for r in group)))
    return out


def scores(absolute):
    data = {(r["method"], r["metric"]): r["point"] for r in absolute if r["scope"] == "W1–W5"}
    normalized = {}
    for metric in {k for v in DIMENSIONS.values() for k in v}:
        vector = np.array([np.nan if data[m, metric] is None else data[m, metric] for m in METHODS])
        low, high = np.nanmin(vector), np.nanmax(vector)
        if high - low < 1e-9:
            grade = np.where(np.isfinite(vector), 100., np.nan)
        else:
            grade = 100 * (vector - low) / (high - low)
            if not METRICS[metric][-1]:
                grade = 100 - grade
        normalized[metric] = grade
    return {m: np.array([np.nanmean([normalized[k][i] for k in members]) for members in DIMENSIONS.values()])
            for i, m in enumerate(METHODS)}


def examples(rows):
    def pick(family):
        choices = {(r["condition"], r["seed"], r["method"], r["fit_seed"]): r for r in rows if r["family"] == family}
        pairs = [(choices[c, s, "Mode-1-Shuffle", 0], choices[c, s, RL, k])
                 for c in ("extreme", "nominal") if family == "W4" or c == "nominal"
                 for s in HOLDOUT_SEEDS for k in FIT_SEEDS]
        both = [p for p in pairs if p[0]["finish"] and p[1]["finish"]]
        finished = [p for p in pairs if p[1]["finish"]]
        if not finished:
            raise ValueError(f"no RL finish in registered {family} figure conditions")
        return (both or finished)[0]
    return {family: pick(family) for family in ("W4", "W5")}


def write_doc(path, absolute, effects, metrics, rows, pictures, assets, verification, shown, training):
    pos = {(r["scope"], r["method"], r["metric"]): r for r in absolute}
    modes = list(DIMENSIONS)
    rel = lambda p: "../" + p.as_posix()
    headline = "# V4 机翼多模态最终验收"
    lines = [headline, "", "| 策略 | " + " | ".join(modes) + " |", "| --- | " + " | ".join(["---:"] * 7) + " |"]
    for method in METHODS:
        lines.append("| " + method + " | " + " | ".join(f"{v:.0f}" for v in metrics[method]) + " |")
    lines += ["", "W1–W5 的各指标按优劣方向在 8 策略内归一化到 0–100，再在维度内等权平均。并列指标给相同分。"
              "效率以封顶耗时计分，揉库次数和里程另列。有效换模次数用于解释策略行为，"
              "实时性评分采用同平台策略决策延迟。显著性推断使用下文的原始效应量。", "",
              "## 验收结论", ""]
    wrows = [r for r in rows if r["family"] != "D"]
    learned = [r for r in wrows if r["method"] == RL]
    safety = all(r["at_least_50"] and r["no_collision"] and r["no_fall"] for r in rows)
    worst = min(r["min_clearance_m"] for r in rows) * 1000
    lines += [f"共 {len(rows)} 次配对原生尝试，其中 W1–W5 {len(wrows)} 次。最小物理净空 {worst:.2f} mm，"
              f"碰撞 {sum(r['collisions'] for r in rows)} 次、落翼 {sum(r['off_wing'] for r in rows)} 次、"
              f"监护触停 {sum(r['protection'] for r in rows)} 次。50 mm 和 1 ms 安全门槛{'通过' if safety else '未通过'}。", "",
              f"V4-RL 在 W1–W5 完赛 {sum(r['finish'] for r in learned)}/{len(learned)}，"
              f"常规行驶段有效换模 {sum(r['effective_switches'] for r in learned)} 次。"
              + "，".join(f"{f} {sum(r['finish'] for r in learned if r['family'] == f)}/"
                         f"{sum(r['family'] == f for r in learned)}" for f in ("W4", "W5")) + "。", "",
              "旧版 W4 为 24/72、W5 为 58/72。复现时，旧策略在 W4 横移剩余约 4–5 cm 时选择 Mode 1，"
              "随后纵向指令反复过零。新版按当前公开路段掩码，并在延迟队列出队时拦截失效的运动；"
              "训练增加非终局停滞代价，并提高 W4、W5 采样频次。[前版证据](v4_wing_multimode_report.md)", "",
              "| 维度代表指标 | V4-RL (PPO) | 显著领先 | 区间跨零或触零 | 显著落后 |",
              "| --- | ---: | --- | --- | --- |"]
    for dim, metric in zip(modes, PRIMARY, strict=True):
        name, _, _, unit, higher = METRICS[metric]
        row = pos["W1–W5", RL, metric]
        cmp = [e for e in effects if e["scope"] == "W1–W5" and e["metric"] == metric]
        better, zero, worse = [], [], []
        for e in cmp:
            if e["lo"] is None or e["lo"] <= 0 <= e["hi"]:
                zero.append(e["method"])
            elif (e["lo"] > 0) == higher:
                better.append(e["method"])
            else:
                worse.append(e["method"])
        display = lambda group: "、".join(group) if group else "—"
        lines.append(f"| {dim} · {name} | {row['point']:.3g} {unit} | {display(better)} | {display(zero)} | {display(worse)} |")
    w3 = [r for r in learned if r["family"] == "W3"]
    w3_failures = Counter(r["condition"] for r in w3 if not r["finish"])
    lines += [
        "",
        f"W3 窄走廊居中修复后完赛 {sum(r['finish'] for r in w3)}/{len(w3)}，居中修复前为 59/72。"
        "原场景 94106（标称，拟合种子 41002）的终段解耦角为 0°，"
        "车辆距目标约 0.82 m 时带横向偏差进入窄通道，前视安全包络持续否决正常转向的前进指令。"
        "执行侧在符合几何条件的直行窄终段先用 Mode 5 横向居中并对准航向，再放行纵向运动。"
        "69 mm 前视包络和 50 mm 独立物理门槛沿用原值，三个 PPO 模型沿用已导出的权重。",
    ]
    if w3_failures:
        lines += ["", "W3 未完赛分布为 " +
                  "、".join(f"{c} {w3_failures[c]} 次" for c in CONDITIONS if w3_failures[c]) + "。"]
    lines += ["", "区间跨零表示这批配对样本未识别出差异。各项均为探索性 95% 配对区间。", "",
              "## 原机翼任务 D", "",
              "| 策略 | 完赛 | 封顶 IQM (s) | 最低物理净空 (mm) |", "| --- | ---: | ---: | ---: |"]
    for m in METHODS:
        group = [r for r in rows if r["family"] == "D" and r["method"] == m]
        lines.append(f"| {m} | {sum(r['finish'] for r in group)}/{len(group)} | "
                     f"{pos['D',m,'capped_s']['point']:.2f} | {pos['D',m,'min_clearance_m']['point']:.2f} |")
    d_learned = [r for r in rows if r["family"] == "D" and r["method"] == RL]
    d_nonfinishes = Counter(r["outcome"] for r in d_learned if not r["finish"])
    lines += ["", "D 使用原生倾斜机翼、P1/P5 交权裁判及原始 1 ms 监护。策略选项通过同一原路线执行器映射。"
              "D 单独成层，以保留原路线的传感和交权约束。"
              f"V4-RL 有 {d_nonfinishes['early_finish']} 次提前交权和 {d_nonfinishes['timeout']} 次超时。"
              "提前交权表示原裁判在交权时未同时确认 P1、终点真实位姿驻留和执行器回中。", "",
              "## 图表与协议", ""]
    captions = ("七维能力与耗时–净空帕累托前沿", "四项主要指标的配对效应与 95% 区间",
                "各策略在 W1–W5 和四种物理条件下的完赛率与封顶耗时", "跟踪、终点位置误差与安全净空分布",
                "舵角跟踪、换模质量与机动效率", "W4 和 W5 同场轨迹与 W4 同步时序")
    for i, (slug, caption) in enumerate(zip(SLUGS, captions, strict=True), 1):
        lines += [f"![图 {i} {caption}]({rel(pictures / (slug + '.png'))})",
                  f"图 {i} {caption} · [矢量 PDF]({rel(pictures / (slug + '.pdf'))})", ""]
    for family, pair in shown.items():
        left, right = pair
        lines += [f"- 图 6 {family} 同场轨迹 · 种子 {right['seed']}，{right['condition']}，拟合种子 {right['fit_seed']}。"
                  f"Mode-1-Shuffle {left['outcome']}，{left['elapsed_s']:.2f} s、{left['reversals']} 次换向。"
                  f"V4-RL (PPO) {right['outcome']}，{right['elapsed_s']:.2f} s、{right['reversals']} 次换向。"]
    lines += [
        "",
        "- 同一场景、种子和扰动内配对，基线与三个独立拟合种子共享场景。10,000 次 bootstrap 在工况×物理扰动内重采样场景种子，并共享拟合种子抽样。差值使用 PPO 减基线。",
        "- 封顶 IQM 对未完赛按 135 s 计值。成功 IQM 的分母为各方法完赛样本。终点误差包含未完赛的真实停止点。横向与航向 P95 先按单次记录的时间加权计算，再按配对试验汇总。",
        "- 确认的 5↔3 往返在同一路段 1.8 s 内发生、净航向变化小于 5° 且路线推进量小于 70 mm 时，计作无效换模。舵角跳变使用冻结 SDK 同拍原始分配结果，超差时长使用原始关节坐标中实测值与下发参考之差。",
        "- 延迟在同一 WSL 主机的并行原生评测进程内测量，先计算单次试验的 P50/P95，再求跨试验均值。"
        "决策时间包括特征组装、决策和本周期调用的揉库规划与跟踪。ONNX 列只统计实际推理调用。",
        "- W1–W5 的正常转向命令采用 0.46 m 最小规划半径。D 保留原生动作接口。固定策略遇到无可用运动选项时零速保持。",
        "- 图 6 的解耦折线在原地旋转路段留空，因为该路段没有平移切线。背景色对应 V4-RL 的实际确认模态。",
        "",
        "使用同一 MuJoCo 环境复现训练与评测。D 路线的独立核验复用仓库的 V2 测试依赖。",
        "",
        "~~~bash",
        'python -m wing_mj.v4.train "$TRAIN" --demo-episodes-per-level 55 --wave-episodes 25 --alignment-episodes 15',
        'python -m wing_mj.v4.final_eval "$TRAIN" "$BASE" --methods Mode-1-Only Mode-1-Shuffle Mode-2-Only B2 Mode-1-Direct B3 B4',
        'python -m wing_mj.v4.final_eval "$TRAIN" "$PPO" --methods "V4-RL (PPO)"',
        'python -m wing_mj.v4.final_report "$BASE" "$TRAIN" "$VERIFICATION" --ppo-raw "$PPO"',
        "~~~",
        "",
        f"V2 {verification['v2_passed']}/82、V3 {verification['v3_passed']}/8、V4 {verification['v4_passed']} 项通过，"
        f"发布版 SDK SHA-256 {verification['sdk_verified']}/40。"
        f" V2 由冻结源码的 {verification['v2_formal']} 项正式回归凭据与本次重跑的 "
        f"{verification['v2_extra']} 项补充回归组成，验收时核对了 V2 相关源码和归档 SHA。",
        "",
    ]
    gazebo = verification.get("v2_gazebo_nominal_rechecks", [])
    if gazebo:
        details = "、".join(
            f"{'完赛' if r['reason'] == 'success' else '保护触停' if r['reason'] == 'exam_interrupted' else r['reason']}"
            f"（最低净空 {1000 * r['min_clearance_m']:.2f} mm）" for r in gazebo)
        lines += [f"同一冻结 V2 Gazebo 标称路线本次额外复跑的结果依次为 {details}。"
                  "这些复跑单独记录，V2 的 82 项口径采用上文的正式凭据和补充回归。", ""]
    lines += [
        "| 训练种子 | Torch–ONNX 动作一致 | 最大概率绝对误差 | 模型 |",
        "| ---: | ---: | ---: | --- |",
        *(f"| {r['seed']} | {r['onnx']['same_actions']}/{r['onnx']['rows']} | "
          f"{r['onnx']['max_probability_error']:.3g} | "
          f"[ONNX]({rel(assets / ('actor-' + str(r['seed']) + '.onnx'))}) |" for r in training),
        "",
        " · ".join(f"[{label}]({rel(assets / name)})" for label, name in [
            ("逐次实测", "episodes.csv"), ("场景×工况", "cohorts.csv"), ("指标区间", "estimates.csv"),
            ("配对效应与置信区间", "paired-effects.csv"), ("逐次确认换模", "switch-events.jsonl"),
            ("回归与 SDK", "verification.json"), ("训练与留出隔离", "split-audit.json"), ("评测协议", "protocol.json"), ("文件散列", "sha256.csv")]), "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def publish(args):
    from .final_figures import make_figures

    args.assets.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    rows = measured(args.raw, args.ppo_raw)
    absolute, effects = [], []
    for scope, family in [("W1–W5", FAMILIES), ("D", ("D",)), ("All", SCENES), *((f, (f,)) for f in FAMILIES)]:
        est, eff = bootstrap(rows, family, scope)
        absolute.extend(est)
        effects.extend(eff)
    by_cohort = cohorts(rows)
    score = scores(absolute)
    chosen = examples(rows)
    episode_table = [{k: v for k, v in r.items() if k != "switch_events"} for r in rows]
    keys = sorted(set().union(*(r.keys() for r in episode_table)))
    save_csv(args.assets / "episodes.csv", episode_table, keys)
    save_csv(args.assets / "estimates.csv", absolute)
    save_csv(args.assets / "paired-effects.csv", effects)
    save_csv(args.assets / "cohorts.csv", by_cohort)
    with (args.assets / "switch-events.jsonl").open("w", encoding="utf-8") as out:
        for r in rows:
            for e in r["switch_events"]:
                out.write(json.dumps({k: r[k] for k in ("family", "seed", "condition", "method", "fit_seed")} | e,
                                     allow_nan=False) + "\n")
    training_receipts = []
    for seed in FIT_SEEDS:
        model = args.training / str(seed) / "actor.onnx"
        receipt = model.with_name("training.json")
        metadata = json.loads(receipt.read_text())
        training_receipts.append(metadata)
        checksum = hashlib.sha256(model.read_bytes()).hexdigest()
        assert metadata["onnx"]["sha256"] == checksum and all(
            row["model_sha256"] == checksum for row in rows if row["fit_seed"] == seed)
        copyfile(model, args.assets / f"actor-{seed}.onnx")
        copyfile(receipt, args.assets / f"training-{seed}.json")
    from .report import audit_split

    audit_split(args.assets, training_receipts)
    for left, right in chosen.values():
        for r in (left, right):
            basename = tag(r["family"], r["seed"], r["condition"], r["method"], r["fit_seed"]) + ".csv"
            trace_source = (args.ppo_raw if r["method"] == RL else args.raw) / basename
            (args.assets / basename).write_bytes(trace_source.read_bytes().replace(b"\r\n", b"\n"))
    verification = json.loads(args.verification.read_text())
    copyfile(args.verification, args.assets / "verification.json")
    protocol = dict(methods=list(METHODS), heldout_seeds=list(HOLDOUT_SEEDS), fit_seeds=list(FIT_SEEDS),
                    scenarios=list(SCENES), conditions=CONDITIONS, safety_period_ms=1,
                    telemetry_period_ms=20, floor_m=FLOOR, capped_s=TIME_CAP,
                    bootstrap_replicates=N_BOOT, bootstrap_seed=BOOT_SEED,
                    locked_reward=dict(stall_cost_per_s=2.4, stall_grace_s=.75),
                    terminal_corridor_alignment=dict(applies_to="deployed PPO on W1–W5",
                                                     surveyed_centerline_limit_m=.100,
                                                     max_reference_alignment_deg=5.,
                                                     forward_preview_m=.069),
                    rollout_budgets=dict(demos_per_level=55, ppo_waves=8,
                                         ppo_runs_per_wave=25, native_runs_per_wave=15))
    (args.assets / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    make_figures(args.assets, args.figures, absolute, effects, rows, score, by_cohort, chosen)
    write_doc(args.report, absolute, effects, score, rows, args.figures, args.assets,
              verification, chosen, training_receipts)
    paths = sorted(p for root in (args.assets, args.figures) for p in root.iterdir() if p.name != "sha256.csv")
    save_csv(args.assets / "sha256.csv", [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                                          for p in paths])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("training", type=Path)
    p.add_argument("--ppo-raw", type=Path, required=True)
    p.add_argument("verification", type=Path)
    p.add_argument("--assets", type=Path, default=Path("artifacts/v4-final-benchmark"))
    p.add_argument("--figures", type=Path, default=Path("artifacts/v4-final-figures"))
    p.add_argument("--report", type=Path, default=Path("docs/v4_final_benchmark.md"))
    publish(p.parse_args())


if __name__ == "__main__":
    main()
