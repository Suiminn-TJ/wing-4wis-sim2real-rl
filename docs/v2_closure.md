# V2 快速路线收尾验收

当前版本收录已核验的归档对照、漂移分解与代码门禁。新增同包络配对、三组消融和最终双次冷启动正在执行。新增结果按独立裁判的物理回执补齐。

工况依次为标称（nominal）、低摩擦（friction）、降舵速（steer）和低摩擦 + 慢舵 + 80 ms（extreme）。50 mm 最小净空、50 mm P5 真距和 500 ms 驻留分别验收。台架在临界净空主动触停的尝试仍计入失败分母。

## 冻结与快速包络的 48 场归档

唯一归档场景种子为 4832991。每格一场。失败统一计 135 s，P5 真距含失败。

| 方法 | 包络 | 引擎 | 工况 | 完赛 | 封顶 IQM (s) | 成功 IQM (s) | 最低净空 (mm) | P5 中位 / 最大 (mm) | 安全且未触停 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 冻结 | gazebo | nominal | 1/1 | 92.360 | 92.360 | 152.700 | 37.257 / 37.257 | 1/1 |
| M1 | 冻结 | gazebo | friction | 1/1 | 89.960 | 89.960 | 71.041 | 11.082 / 11.082 | 1/1 |
| M1 | 冻结 | gazebo | steer | 1/1 | 109.600 | 109.600 | 66.482 | 10.099 / 10.099 | 1/1 |
| M1 | 冻结 | gazebo | extreme | 1/1 | 93.760 | 93.760 | 113.978 | 6.198 / 6.198 | 1/1 |
| M1 | 冻结 | mujoco | nominal | 1/1 | 111.040 | 111.040 | 156.109 | 17.215 / 17.215 | 1/1 |
| M1 | 冻结 | mujoco | friction | 0/1 | 135.000 | — | 113.200 | 90.264 / 90.264 | 1/1 |
| M1 | 冻结 | mujoco | steer | 1/1 | 112.380 | 112.380 | 92.875 | 11.892 / 11.892 | 1/1 |
| M1 | 冻结 | mujoco | extreme | 0/1 | 135.000 | — | 179.749 | 126.084 / 126.084 | 1/1 |
| B2 | 冻结 | gazebo | nominal | 1/1 | 84.240 | 84.240 | 63.348 | 16.903 / 16.903 | 1/1 |
| B2 | 冻结 | gazebo | friction | 1/1 | 82.380 | 82.380 | 82.212 | 16.095 / 16.095 | 1/1 |
| B2 | 冻结 | gazebo | steer | 1/1 | 86.340 | 86.340 | 67.919 | 5.774 / 5.774 | 1/1 |
| B2 | 冻结 | gazebo | extreme | 1/1 | 88.720 | 88.720 | 118.883 | 3.263 / 3.263 | 1/1 |
| B2 | 冻结 | mujoco | nominal | 1/1 | 83.240 | 83.240 | 81.407 | 17.091 / 17.091 | 1/1 |
| B2 | 冻结 | mujoco | friction | 0/1 | 135.000 | — | 132.496 | 97.254 / 97.254 | 1/1 |
| B2 | 冻结 | mujoco | steer | 1/1 | 104.640 | 104.640 | 107.525 | 9.122 / 9.122 | 1/1 |
| B2 | 冻结 | mujoco | extreme | 0/1 | 135.000 | — | 147.776 | 96.089 / 96.089 | 1/1 |
| B3 | 冻结 | gazebo | nominal | 1/1 | 95.400 | 95.400 | 102.628 | 6.686 / 6.686 | 1/1 |
| B3 | 冻结 | gazebo | friction | 0/1 | 135.000 | — | 52.997 | 5117.383 / 5117.383 | 0/1 |
| B3 | 冻结 | gazebo | steer | 1/1 | 98.680 | 98.680 | 101.583 | 12.572 / 12.572 | 1/1 |
| B3 | 冻结 | gazebo | extreme | 1/1 | 94.720 | 94.720 | 67.717 | 38.888 / 38.888 | 1/1 |
| B3 | 冻结 | mujoco | nominal | 1/1 | 109.940 | 109.940 | 105.924 | 33.653 / 33.653 | 1/1 |
| B3 | 冻结 | mujoco | friction | 0/1 | 135.000 | — | 91.684 | 51.940 / 51.940 | 1/1 |
| B3 | 冻结 | mujoco | steer | 1/1 | 116.540 | 116.540 | 105.891 | 6.605 / 6.605 | 1/1 |
| B3 | 冻结 | mujoco | extreme | 0/1 | 135.000 | — | 171.862 | 89.899 / 89.899 | 1/1 |
| B4 | 冻结 | gazebo | nominal | 0/1 | 135.000 | — | 52.987 | 5121.870 / 5121.870 | 0/1 |
| B4 | 冻结 | gazebo | friction | 1/1 | 89.320 | 89.320 | 76.520 | 17.293 / 17.293 | 1/1 |
| B4 | 冻结 | gazebo | steer | 1/1 | 114.900 | 114.900 | 53.581 | 36.224 / 36.224 | 1/1 |
| B4 | 冻结 | gazebo | extreme | 1/1 | 92.960 | 92.960 | 69.808 | 10.083 / 10.083 | 1/1 |
| B4 | 冻结 | mujoco | nominal | 1/1 | 88.560 | 88.560 | 75.860 | 6.840 / 6.840 | 1/1 |
| B4 | 冻结 | mujoco | friction | 0/1 | 135.000 | — | 137.818 | 102.466 / 102.466 | 1/1 |
| B4 | 冻结 | mujoco | steer | 1/1 | 112.720 | 112.720 | 161.600 | 3.927 / 3.927 | 1/1 |
| B4 | 冻结 | mujoco | extreme | 0/1 | 135.000 | — | 139.247 | 77.201 / 77.201 | 1/1 |
| B5 | 冻结 | gazebo | nominal | 1/1 | 99.360 | 99.360 | 99.059 | 10.338 / 10.338 | 1/1 |
| B5 | 冻结 | gazebo | friction | 1/1 | 96.700 | 96.700 | 88.523 | 16.491 / 16.491 | 1/1 |
| B5 | 冻结 | gazebo | steer | 0/1 | 135.000 | — | 52.985 | 5147.823 / 5147.823 | 0/1 |
| B5 | 冻结 | gazebo | extreme | 1/1 | 125.420 | 125.420 | 55.458 | 14.730 / 14.730 | 1/1 |
| B5 | 冻结 | mujoco | nominal | 0/1 | 135.000 | — | 1051.380 | 4794.149 / 4794.149 | 1/1 |
| B5 | 冻结 | mujoco | friction | 0/1 | 135.000 | — | 158.618 | 94.753 / 94.753 | 1/1 |
| B5 | 冻结 | mujoco | steer | 1/1 | 128.020 | 128.020 | 97.772 | 9.267 / 9.267 | 1/1 |
| B5 | 冻结 | mujoco | extreme | 0/1 | 135.000 | — | 170.932 | 115.155 / 115.155 | 1/1 |
| M1 | 快速 | gazebo | nominal | 1/1 | 38.060 | 38.060 | 139.190 | 8.061 / 8.061 | 1/1 |
| M1 | 快速 | gazebo | friction | 1/1 | 36.560 | 36.560 | 122.433 | 34.367 / 34.367 | 1/1 |
| M1 | 快速 | gazebo | steer | 1/1 | 39.480 | 39.480 | 102.464 | 24.204 / 24.204 | 1/1 |
| M1 | 快速 | gazebo | extreme | 1/1 | 38.720 | 38.720 | 128.878 | 28.495 / 28.495 | 1/1 |
| M1 | 快速 | mujoco | nominal | 1/1 | 60.780 | 60.780 | 133.187 | 9.706 / 9.706 | 1/1 |
| M1 | 快速 | mujoco | friction | 0/1 | 135.000 | — | 209.875 | 173.449 / 173.449 | 1/1 |
| M1 | 快速 | mujoco | steer | 1/1 | 40.360 | 40.360 | 90.984 | 9.269 / 9.269 | 1/1 |
| M1 | 快速 | mujoco | extreme | 0/1 | 135.000 | — | 212.920 | 195.124 / 195.124 | 1/1 |

| 方法 | 包络 | 完赛 | 封顶 IQM (s) | 成功 IQM (s) | 最低净空 (mm) | P5 中位 / 最大 (mm) | 安全且未触停 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | 冻结 | 6/8 | 106.695 | 101.687 | 66.482 | 14.553 / 126.084 | 8/8 |
| B2 | 冻结 | 6/8 | 90.985 | 85.520 | 63.348 | 16.499 / 97.254 | 8/8 |
| B3 | 冻结 | 5/8 | 115.040 | 101.074 | 52.997 | 36.271 / 5117.383 | 7/8 |
| B4 | 冻结 | 5/8 | 113.895 | 97.796 | 52.987 | 26.759 / 5121.870 | 7/8 |
| B5 | 冻结 | 4/8 | 130.860 | 112.390 | 52.985 | 55.622 / 5147.823 | 7/8 |
| M1 | 快速 | 6/8 | 44.835 | 39.137 | 90.984 | 26.350 / 195.124 | 8/8 |

归档中 B2–B5 使用冻结包络。同快速包络的比较使用下列新增配对回放。

## M2 预训实测

两臂均随机初始化，使用最近六次宏决策的公开反馈。52 维即时量拼接六条 16 维历史。每条历史含四舵角增量、四轮速增量、实际动作和持续时间。非终止转换的执行模态变更扣 0.04 奖励。以下是训练分布内的平面代理结果。

| 预算名 | 向量局数 | 宏决策 | 墙钟 (s) | 宏决策/s（含更新） | 训练内完赛 |
|---|---:|---:|---:|---:|---:|
| 2,850 | 2,565 | 207,532 | 2.690 | 77,141 | 263 |
| 50,000 | 50,000 | 2,550,548 | 25.012 | 101,972 | 10,199 |

## P5 公开定位与真距

在快速包络归档中，MuJoCo 低摩擦和极端工况交权时，公开 P5 距离为 7.920 / 2.521 mm，独立裁判真距为 173.449 / 195.124 mm。把公开姿态和原生姿态按反馈源时戳对齐后，53,992 个轮速值逐值相同。轮地平移残差模长在 MuJoCo 为 167.719 / 190.219 mm，在 Gazebo 为 38.522 / 18.367 mm。航向、跨时戳传输和坡度投影均无法解释这一差额。独立回放复现了两例全精度真距。详细分解与可观测性反例见 [不变量报告](invariants_report.md)。

## 换模仲裁、交权状态机与归档

V2 统一采用 **Mode-Switch & Handover FSM**（安全互锁换模仲裁器）。上层使用 `mode_arbiter` 和 `handover_fsm`。原 IDL、SDK 类型、冻结二进制以及历史回执字段的映射在适配边界保留。验收统一标注静止快切 20 ms / 运动换模 300 ms / 终局回正交权 1,020 ms。两个改名后的夹具均逐时间戳通过三项用时。空闲 Gazebo 域的两次独立冷启动均得到 483 拍同宏，RMS 为 15.112600913130946 mm，末差为 2.9254848955033275 mm。维护源码复算为 15,190 行，相对 31,224 行基线减少 51.35%，距 15,612 行上限还有 422 行。

## 复现

工作目录为 WSL 的 `~/wing_mujoco_ws`。实机 SDK 校验、两次独立冷启动、黄金轨迹、双引擎冻结 M1 烟测和不变量由 `make regression` 执行。快速包络属性和张量引擎测试使用 `.venv/bin/python -m pytest -q tests/test_fast_envelope.py tests/test_vector_env.py`。GPU 对拍需要同训练命令的 CuPy 环境。

~~~bash
cd ~/wing_mujoco_ws
B="$HOME/wing_mujoco_runs/v2-fast-minimal-verified"
R="$B/closure-v2"
export PATH="$HOME/.local/wing-sim/bin:$PATH"
export PYTHONPATH="$B/test-libs:$B/training-v2/deps:$PWD"
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python

"$py" -m bench.v2_p5_drift "$B/route-v2/final-roster-summary.json"
"$py" -m bench.v2_loc HEAD
"$py" -m bench.v2_closure_report "$B/route-v2/final-roster-summary.json"

# 2,850 局对照为 2,565 局平面预训加 285 局 3D。长预算额外保留完整 50,000 局平面预训。
"$py" -m bench.v2_vector_train --device cuda --history --episodes 2565 --native 285 --workers 8 --output "$R/repro-m2-2850"
"$py" -m bench.v2_vector_train --device cuda --history --episodes 50000 --native 285 --workers 8 --output "$R/repro-m2-50000"

# 同一源码并行运行两个引擎，以六个已登记种子复现快速包络对照。
"$py" -m bench.v2_fast_route --closure --bundles "$R/m1-bundles" --output "$R/repro-paired" --seed 4832991 544741300 354919339 193974239 1129636516 785068428

# 以同样的训练种子发布两臂最后一个 3D checkpoint，再各跑八个物理场景。
"$py" - "$R" <<'PYCODE'
import json
import sys
from pathlib import Path
from gate_b.tournament_eval.bundle import HISTORY_ABI, publish
from wing_mj.train import verify_artifacts

root=Path(sys.argv[1])
for budget in (2850,50000):
    run=root/f"repro-m2-{budget}"
    native=json.loads((run/"native.json").read_bytes())
    assert native["episodes"]==285
    artifacts=native["artifacts"]
    verify_artifacts(run,artifacts)
    publish(run/"bundles","M2",386761,run/artifacts["onnx"],
            registered_seeds=[386761],abi=HISTORY_ABI)
PYCODE

for budget in 2850 50000; do
    "$py" -m bench.v2_fast_route --profile fast --method M2 --parallel-conditions --bundles "$R/repro-m2-$budget/bundles" --output "$R/repro-eval-$budget"
done
~~~
