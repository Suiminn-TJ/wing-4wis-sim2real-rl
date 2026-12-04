"""Aggregate verified native receipts, paired uncertainty and trajectory evidence."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np

from .evaluate import METHODS, REPRESENTATIVE_SEED
from .native import TIME_CAP
from .route import CONDITIONS, FAMILIES, FIT_SEEDS, FLOOR, HOLDOUT_SEEDS, LEVELS, heldout_fixture, source_fixture

RESAMPLES = 10_000
BOOTSTRAP_SEED = 42550013
METRICS = ("finish", "cap_s", "min_clearance_m", "cte_rms_m", "yaw_rms_deg", "reversals", "travelled_m",
           "ordinary_switches", "mode_1_fraction", "mode_2_fraction", "mode_5_fraction", "mode_3_fraction")
COLORS = {1: "#192847", 2: "#0f8b83", 3: "#bd7428", 5: "#8550a1"}
POSE_GUIDE = "#8391a6"


def iqm(values):
    ranked = np.sort(values, axis=-1)
    n = ranked.shape[-1]
    bounds = np.arange(n)
    weights = np.maximum(0., np.minimum(bounds + 1., n * .75) - np.maximum(bounds, n * .25))
    return np.sum(ranked * weights, axis=-1) / np.sum(weights)


def estimate(metric, values):
    flattened = values.reshape(*values.shape[:-3], -1)
    if metric == "cap_s":
        return iqm(flattened)
    if metric == "min_clearance_m":
        return np.min(flattened, axis=-1)
    return np.mean(flattened, axis=-1)


def paired_bootstrap(values, *, resamples=RESAMPLES):
    """One paired case-seed draw per stratum and one global draw of fit seeds."""
    method0 = values[METHODS[0]]
    shape = method0[METRICS[0]].shape
    strata, cases, fits = shape
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    case_draw = rng.integers(cases, size=(resamples, strata, cases, 1))
    fit_draw = rng.integers(fits, size=(resamples, 1, 1, fits))
    stratum = np.arange(strata)[None, :, None, None]
    pairs, absolute = [], []
    for metric in METRICS:
        points, replicates = {}, {}
        for method in METHODS:
            sample = values[method][metric]
            points[method] = estimate(metric, sample)
            replicates[method] = estimate(metric, sample[stratum, case_draw, fit_draw])
            low, high = np.quantile(replicates[method], [.025, .975])
            absolute.append((method, metric, points[method], low, high, resamples))
        for method in METHODS[:-1]:
            delta = replicates["V4-RL"] - replicates[method]
            low, high = np.quantile(delta, [.025, .975])
            pairs.append((method, metric, points["V4-RL"] - points[method], low, high, resamples))
    return absolute, pairs


def read_matrix(folder):
    dimensions = [(family, condition) for family in FAMILIES for condition in CONDITIONS]
    rows = []
    values = {m: {k: np.empty((len(dimensions), len(HOLDOUT_SEEDS), len(FIT_SEEDS))) for k in METRICS}
              for m in METHODS}
    for i, (family, condition) in enumerate(dimensions):
        for j, seed in enumerate(HOLDOUT_SEEDS):
            fixture = heldout_fixture(family, seed)
            for method in METHODS:
                for k, fit in enumerate(FIT_SEEDS if method == "V4-RL" else [0]):
                    path = folder / f"{family}-{seed}-{condition}-{method}-{fit}.json"
                    row = json.loads(path.read_text(encoding="utf-8"))
                    if (row["family"], row["condition"], row["seed"], row["method"], row["fit_seed"],
                            row["source_fingerprint"]) != (family, condition, seed, method, fit, fixture.fingerprint):
                        raise ValueError(f"incorrect paired identity in {path}")
                    if (not math.isclose(row["elapsed_s"] * 1000, row["examiner_steps"], abs_tol=1e-7)
                            or row["elapsed_s"] <= 0 or row["max_corner_step_m"] > .003
                            or row["switches"] != len(row["switch_events"])):
                        raise ValueError(f"invalid 1 ms or switch ledger at {path}")
                    if not math.isclose(sum(row[f"mode_{mode}_fraction"] for mode in (1, 2, 3, 5)), 1.):
                        raise ValueError(f"incomplete confirmed mode accounting at {path}")
                    row["finish"] = int(row["outcome"] == "success")
                    row["cap_s"] = row["elapsed_s"] if row["finish"] else TIME_CAP
                    if row["finish"] and (row["terminal_position_m"] > .050 or row["terminal_heading_deg"] > 3.):
                        raise ValueError(f"incorrect terminal pose in {path}")
                    for metric in METRICS:
                        value = row[metric]
                        if not math.isfinite(value):
                            raise ValueError(f"nonfinite {metric} in {path}")
                        slot = values[method][metric]
                        slot[i, j, k if fit else slice(None)] = value
                    rows.append(row)
    return rows, values


def _save_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def _trace_path(folder, family, method, fit, condition):
    return folder / f"{family}-{REPRESENTATIVE_SEED}-{condition}-{method}-{fit}.csv"


def representative(index, family):
    ordered = (index[family, condition, "V4-RL", fit]
               for condition in ("nominal", "extreme") for fit in FIT_SEEDS)
    return next((row for row in ordered if row["outcome"] == "success"),
                index[family, "nominal", "V4-RL", FIT_SEEDS[0]])


def _paint(axis, fixture, trace, row, *, annotate):
    axis.add_collection(LineCollection(fixture.deck, colors="#bd353b", linewidths=1.15, zorder=2))
    for obstacle in fixture.obstacles:
        axis.add_patch(Polygon(obstacle, color="#565b61", alpha=.85, zorder=2))
    samples = fixture.sample(np.linspace(0, fixture.station[-1], 22))
    axis.plot(fixture.knots[:, 0], fixture.knots[:, 1], ":", c=POSE_GUIDE, lw=1.1, zorder=1)
    axis.quiver(samples[:, 0], samples[:, 1], .104 * np.cos(samples[:, 2]), .104 * np.sin(samples[:, 2]),
                color=POSE_GUIDE, angles="xy", scale_units="xy", scale=1, width=.0027, zorder=3)
    xy = np.column_stack((trace["x_m"], trace["y_m"]))
    mode = trace["confirmed_mode"].astype(int)
    lines = np.stack((xy[:-1], xy[1:]), axis=1)
    axis.add_collection(LineCollection(lines, colors=[COLORS[i] for i in mode[1:]], linewidths=2.4, zorder=4))
    spin = np.flatnonzero(mode == 3)
    for section in np.split(spin, np.flatnonzero(np.diff(spin) > 1) + 1):
        if len(section) < 3:
            continue
        center = np.mean(xy[section], axis=0)
        yaw = trace["yaw_rad"][section]
        arc = center + .15 * np.column_stack((np.cos(yaw), np.sin(yaw)))
        axis.plot(*arc.T, c=COLORS[3], lw=1.25, zorder=5)
        if np.linalg.norm(arc[-1] - arc[0]) > .04:
            axis.annotate("", xy=arc[-1], xytext=arc[max(0, len(arc) - 18)],
                          arrowprops=dict(arrowstyle="-|>", color=COLORS[3], lw=1.), zorder=5)
    axis.scatter(*xy[0], marker="o", edgecolor="white", c="#081d38", s=38, zorder=6)
    axis.scatter(*fixture.knots[-1, :2], marker="x", c="#c34626", s=44, zorder=6)
    clusters = []
    for number, event in enumerate(row["switch_events"], 1):
        x, y = event["x"], event["y"]
        axis.scatter(x, y, marker="D", s=24, c=COLORS[event["after"]], edgecolors="white", zorder=7)
        nearby = next((items for anchor, items in clusters if math.dist((x, y), anchor) < .095), None)
        if nearby is None:
            clusters.append(((x, y), [number]))
        else:
            nearby.append(number)
    if annotate:
        for (x, y), numbers in clusters:
            axis.annotate(",".join(map(str, numbers)), (x, y), xytext=(4, 5 if numbers[0] % 2 else -10),
                          textcoords="offset points",
                          fontsize=6, color="#232326", zorder=8)
    axis.set_aspect("equal")
    axis.autoscale()
    axis.margins(.08)
    axis.grid(color="#e4e9ef", linewidth=.5)
    axis.set_xlabel("x (m)")
    axis.set_ylabel("y (m)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(f"{row['method']}   ·   {row['outcome']}   ·   {row['elapsed_s']:.2f} s\n"
                   f"{row['reversals']} reversals   ·   {row['min_clearance_m'] * 1000:.1f} mm minimum", fontsize=9)


def figures(raw, destination, rows):
    index = {(r["family"], r["condition"], r["method"], r["fit_seed"]): r
             for r in rows if r["seed"] == REPRESENTATIVE_SEED}
    handles = [Line2D([0], [0], color=COLORS[i], lw=2, label=f"Mode {i}" if i != 3 else "Mode 3 / spin")
               for i in (1, 2, 3, 5)]
    handles += [Line2D([0], [0], color="#bd353b", lw=1.2, label="Wing edge"),
                Line2D([0], [0], color=POSE_GUIDE, ls=":", label="SE(2) reference"),
                Line2D([0], [0], color="#435263", ls="", marker="D", ms=4, label="Confirmed switch")]
    for family in FAMILIES:
        scene = heldout_fixture(family, REPRESENTATIVE_SEED)
        learned = representative(index, family)
        condition = learned["condition"]
        plans = [("V4-RL", learned["fit_seed"], learned)]
        if family in ("W4", "W5"):
            plans.insert(0, ("Mode-1-Shuffle", 0, index[family, condition, "Mode-1-Shuffle", 0]))
        for panels in ([plans[-1:]] if len(plans) == 1 else [plans[-1:], plans]):
            fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 4.8), squeeze=False)
            for axis, (method, fit, row) in zip(axes[0], panels, strict=True):
                trace = np.genfromtxt(_trace_path(raw, family, method, fit, condition), delimiter=",", names=True,
                                      dtype=None, encoding="utf-8")
                _paint(axis, scene, trace, row, annotate=True)
            fig.suptitle(f"{family}   |   {condition} holdout {REPRESENTATIVE_SEED}   |   fit {learned['fit_seed']}",
                         fontsize=13, x=.055, ha="left")
            fig.legend(handles=handles, loc="lower center", frameon=False, ncols=4, fontsize=8)
            fig.tight_layout(rect=(0., .12, 1., .90))
            fig.savefig(destination / f"{family}{'-comparison' if len(panels) == 2 else ''}.png", dpi=300)
            plt.close(fig)


def write_report(raw, training, destination, report, verification):
    rows, values = read_matrix(raw)
    receipt = json.loads(verification.read_text(encoding="utf-8"))
    if receipt["v2_passed"] != 82 or receipt["v3_passed"] != 8 or receipt["sdk_verified"] != 40 or receipt["v4_passed"] < 1:
        raise ValueError("project regressions or SDK archive verification are incomplete")
    destination.mkdir(parents=True, exist_ok=True)
    absolute, paired = paired_bootstrap(values)
    columns = ("method", "metric", "estimate", "ci95_low", "ci95_high", "replicates")
    _save_csv(destination / "metrics-ci.csv", columns, absolute)
    _save_csv(destination / "paired-deltas.csv", columns, paired)
    data_keys = tuple(k for k in rows[0] if k != "switch_events")
    _save_csv(destination / "episodes.csv", data_keys, ([row[k] for k in data_keys] for row in rows))
    _save_csv(destination / "cohorts.csv", ("family", "condition", "method", "attempted", "finished", "min_clearance_m",
                                          "ordinary_switches", "timeout", "collision", "off_wing", "protection"),
              _cohorts(rows))
    events = [(row, event) for row in rows for event in row["switch_events"]]
    key = ("family", "condition", "seed", "method", "fit_seed", "source_fingerprint")
    event_key = ("sim_s", "x", "y", "decision_s", "decision_leg", "decision_station_m", "leg",
                 "action", "requested", "decision_decoupling_deg", "decision_wing_clearance_m", "wing_clearance_m",
                 "corridor_width_m", "decoupling_deg", "before", "after", "ordinary")
    for family in FAMILIES:
        _save_csv(destination / f"{family}-switches.csv", key + event_key,
                  ([row[k] for k in key] + [event[k] for k in event_key] for row, event in events if row["family"] == family))
    receipts = []
    for seed in FIT_SEEDS:
        model = training / str(seed) / "actor.onnx"
        meta = training / str(seed) / "training.json"
        trained = json.loads(meta.read_text(encoding="utf-8"))
        expected = trained["onnx"]["sha256"]
        if expected != hashlib.sha256(model.read_bytes()).hexdigest() or any(
                row["model_sha256"] != expected for row in rows if row["fit_seed"] == seed):
            raise ValueError(f"evaluated model and ONNX parity receipt differ for {seed}")
        copyfile(model, destination / f"actor-{seed}.onnx")
        copyfile(meta, destination / f"training-{seed}.json")
        receipts.append(trained)
    audit_split(destination, receipts)
    copyfile(verification, destination / "verification.json")
    figures(raw, destination, rows)
    for case in sorted(raw.glob(f"*-{REPRESENTATIVE_SEED}-*.csv")):
        if "-Mode-1-Shuffle-" in case.name or "-V4-RL-" in case.name:
            copyfile(case, destination / case.name)
    _save_csv(destination / "sha256.csv", ("path", "sha256"),
              ((p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(destination.iterdir())
               if p.is_file() and p.name != "sha256.csv"))
    reports(rows, absolute, paired, destination, report, receipt)


def _cohorts(rows):
    for family in FAMILIES:
        for condition in CONDITIONS:
            for method in METHODS:
                group = [r for r in rows if (r["family"], r["condition"], r["method"]) == (family, condition, method)]
                reasons = Counter(r["outcome"] for r in group)
                yield (family, condition, method, len(group), reasons["success"], min(r["min_clearance_m"] for r in group),
                       sum(r["ordinary_switches"] for r in group), reasons["timeout"], sum(r["collisions"] for r in group),
                       sum(r["off_wing"] for r in group), sum(r["protection"] for r in group))


def audit_split(destination, receipts):
    from .train import _specs

    source = set()
    for receipt in receipts:
        seed = receipt["seed"]
        for level in LEVELS:
            demos = next(d for d in receipt["sft"]["examples"] if d["level"] == level)
            source.update(_specs(sum(demos["all_family_outcomes"].values()), seed, 1, level))
            source.update(_specs(receipt["warmups"][level]["episodes"], seed, 2, level))
        for i, item in enumerate(receipt["ppo"]):
            source.update(_specs(item["episodes"], seed, 10 + i, item["level"]))
            source.update(_specs(item["validation"]["episodes"], seed, 100 + i, item["level"]))
        for i, item in enumerate(receipt["alignment"]):
            source.update(_specs(item["episodes"], seed, 150 + i, LEVELS[-1]))
        source.update(_specs(receipt["native_validation"]["episodes"], seed, 199, LEVELS[-1]))
    trained = {source_fixture(*entry).fingerprint for entry in source}
    evaluated = {(family, seed): heldout_fixture(family, seed).fingerprint
                 for family in FAMILIES for seed in HOLDOUT_SEEDS}
    if trained & set(evaluated.values()) or set(HOLDOUT_SEEDS) & {seed for _, seed, _ in source}:
        raise ValueError("V4 paired holdout overlaps the source registry")
    (destination / "split-audit.json").write_text(json.dumps(dict(
        source_specs=len(source), distinct_source_fingerprints=len(trained), overlapping_scenes=0,
        holdout=[dict(family=f, seed=s, fingerprint=key) for (f, s), key in sorted(evaluated.items())]),
        indent=2) + "\n", encoding="utf-8")


def reports(rows, absolute, paired, destination, report, receipt):
    by_method = {method: [r for r in rows if r["method"] == method] for method in METHODS}
    safety = all(r["min_clearance_m"] >= FLOOR and not r["collisions"] and not r["off_wing"] for r in rows)
    allocation = sum(r["ordinary_switches"] for r in by_method["V4-RL"])
    lookup = {(m, metric): (point, lo, hi) for m, metric, point, lo, hi, _ in absolute}
    shuffle = {metric: (p, lo, hi) for m, metric, p, lo, hi, _ in paired if m == "Mode-1-Shuffle"}
    root = Path("..") / destination.relative_to(report.parent.parent)
    link = lambda name: (root / name).as_posix()

    def interval(method, metric, factor=1.):
        p, lo, hi = lookup[method, metric]
        return f"{p * factor:.2f} [{lo * factor:.2f}, {hi * factor:.2f}]"

    lines = ["# V4 机翼全路径位姿约束与自主换模评测", "",
             f"原生 MuJoCo 共完成 {len(rows)} 次配对尝试。安全门槛{'通过' if safety else '未通过'}。"
             f"V4-RL 常规行驶段确认换模 {allocation} 次。V2 {receipt['v2_passed']}/82、V3 {receipt['v3_passed']}/8、"
             f"V4 {receipt['v4_passed']} 项通过，发布版 SDK {receipt['sdk_verified']}/40。", "",
             "## 完赛、净空与位姿", "",
             "每格列出点估计及 95% CI。全程误差按原生运行时长积分。原地旋转段使用独立的角度里程并持续测量平移漂移。"
             "末端测量要求静止且在 50 mm 和 3° 内连续保持至少 0.52 s。未完赛尝试均计入分母，耗时以 135 s 封顶。"
             "耗时采用仿真时钟，主机规划与推理耗时在该指标之外。", "",
             "| 方法 | 完赛次数 | 完赛率 % | 封顶 IQM s | 最小净空 mm | 横向 RMS mm | 航向 RMS ° | 碰撞 / 落翼 / 监护触停 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method, group in by_method.items():
        metrics = (interval(method, "finish", 100), interval(method, "cap_s"), interval(method, "min_clearance_m", 1000),
                   interval(method, "cte_rms_m", 1000), interval(method, "yaw_rms_deg"))
        issues = " / ".join(str(sum(r[k] for r in group)) for k in ("collisions", "off_wing", "protection"))
        lines.append(f"| {method} | {sum(r['finish'] for r in group)}/{len(group)} | {' | '.join(metrics)} | {issues} |")
    lines += ["", "## 揉库次数、里程与确认模态", "",
              "| 方法 | 前后换向 | 里程 m | 常规段换模 | Mode 1 % | Mode 2 % | Mode 5 % | 原地旋转 % |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method in METHODS:
        metrics = [interval(method, k, 1. if i < 3 else 100.) for i, k in enumerate(METRICS[5:])]
        lines.append(f"| {method} | {' | '.join(metrics)} |")
    reverse, travel = (shuffle[k] for k in ("reversals", "travelled_m"))
    lines += ["", f"V4-RL 相对 Mode-1-Shuffle 的前后换向差为 {reverse[0]:+.2f} "
              f"[{reverse[1]:+.2f}, {reverse[2]:+.2f}] 次，累计里程差为 {travel[0]:+.2f} "
              f"[{travel[1]:+.2f}, {travel[2]:+.2f}] m。统计覆盖全部尝试，完赛情况见上表。"]
    lines += ["", "确认次数按模式仲裁器进入 `drive` 的反馈计数。常规段计数包含首 0.30 m 后与末段前的换模。"
              "模态占比按已确认模态归属的 1 ms 步计算，每次尝试等权。前后换向按 Mode 1 的有效车体纵向速度过符号统计。", "",
              "## 工况证据", ""]
    for family in FAMILIES:
        lines += [f"- {family} [轨迹]({link(f'{family}.png')}) · [逐次确认换模日志]({link(f'{family}-switches.csv')})"]
    lines += [f"- [W4 正常转向揉库与 V4-RL 并排]({link('W4-comparison.png')})",
              f"- [W5 正常转向揉库与 V4-RL 并排]({link('W5-comparison.png')})", ""]
    examples = {(r["family"], r["condition"], r["method"], r["fit_seed"]): r for r in rows
                if r["seed"] == REPRESENTATIVE_SEED}
    for family in ("W4", "W5"):
        rl = representative(examples, family)
        left = examples[family, rl["condition"], "Mode-1-Shuffle", 0]
        left_reason = "完赛" if left["finish"] else "未完赛"
        learned_reason = "完赛" if rl["finish"] else "未完赛"
        lines.append(f"- {family} `{rl['condition']}` 中，Mode-1-Shuffle {left_reason}，实际运行 "
                     f"{left['elapsed_s']:.2f} s、换向 {left['reversals']} 次。V4-RL {learned_reason}，"
                     f"运行 {rl['elapsed_s']:.2f} s、换向 {rl['reversals']} 次，终点误差 "
                     f"{rl['terminal_position_m'] * 1000:.1f} mm 和 {rl['terminal_heading_deg']:.2f}°。")
    lines += ["",
              "日志记录请求时刻和沿路径里程，以及确认时刻、真值位置、净空和解耦角。这些是状态与决策回执，"
              "单次日志不足以识别反事实因果关系。图例中的原地旋转对应发布控制器 Mode 3。"
              f"示例固定使用场景种子 {REPRESENTATIVE_SEED}，按标称、极端及拟合种子的顺序选择首个完赛示例。"
              "并排图两侧使用同一场景和扰动，完整统计包含所有模型、场景与扰动。", "",
              "## 协议与复现", "",
              "- 留出几何为 W1–W5 × 6 种子。每个几何运行标称、μ=0.30、25 RPM 和 μ=0.30 / 25 RPM / 80 ms 四条件。"
              "每个 RL 拟合种子与同一个场景、条件和基线配对。",
              "- 分层配对 bootstrap 在工况×扰动内重采样场景种子，同一复本内对所有场景使用同一个拟合种子重采样。"
              " 计算 10,000 次，耗时采用中央 50% 的分数截尾均值。最小净空用原始尝试最小值，CI 同样对最小值重采样。",
              "- Mode-1-Shuffle 在曲率上限内规划前进与倒车弧，换向与绕路均计入。发布版 Mode 1 的控制输入可零前进自转。"
              "按本实验的正常转向定义，锁定 Mode 1 的基线采用 0.46 m 最小规划半径。",
              "- Mode-1-Direct 以固定规则在末段切 Mode 2。Mode-2-Only、B2 分别持续请求 Mode 2、Mode 5。"
              "B3 按工业滞回阈值决策，B4 用固定目标函数搜索短时前向轨迹。",
              "- MuJoCo 使用原生 3D 轮地接触和发布版控制桥。翼缘与柱体由独立监护器检查带俯仰与横滚投影的车身包络。"
              "公开位姿取自带噪声、量化与传输延迟的 10 Hz 仿真标记，以及轮速和陀螺。",
              "- 三个种子独立执行成功专家轨迹 SFT、冻结 Actor 的 Critic 预热、KL 线性退火 PPO 和原生对齐。"
              "部署只接收公开观测与失效闭锁掩码。逐行对拍数与概率误差在各训练回执中。",
              "- 奖励对碰撞、落翼和监护触停施加 350–500 终止惩罚，50–80 mm 内按二次曲线惩罚安全余量。"
              "横向误差 50 mm 或航向误差 3° 对应每秒 2.4 单位损失，时间成本为每秒 0.20，确认换模每次 0.045。", "",
              f"[逐次尝试]({link('episodes.csv')}) · [分工况结果]({link('cohorts.csv')}) · [绝对估计与 CI]({link('metrics-ci.csv')}) · "
              f"[V4-RL 与各基线配对差]({link('paired-deltas.csv')}) · [回归回执]({link('verification.json')}) · "
              f"[训练与留出隔离核对]({link('split-audit.json')}) · [证据散列]({link('sha256.csv')})", ""]
    for seed in FIT_SEEDS:
        lines.append(f"- 种子 {seed} [ONNX]({link(f'actor-{seed}.onnx')}) · [训练回执]({link(f'training-{seed}.json')})")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("verification", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/v4-wing-multimode"))
    parser.add_argument("--report", type=Path, default=Path("docs/v4_wing_multimode_report.md"))
    args = parser.parse_args()
    write_report(args.raw, args.training, args.artifacts, args.report, args.verification)


if __name__ == "__main__":
    main()
