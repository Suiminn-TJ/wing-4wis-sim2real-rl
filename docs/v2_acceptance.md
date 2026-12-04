# V2 四阶段验收

## 阶段一已放行

`2d3612e` 的 73 项正式门禁全部通过。M1 在两引擎四工况合计 **6/8** 有效完赛。八场零碰撞、零落翼，最小实体净空 **67.962 mm**，其中七场 ≥70 mm。两例真距超限的 MuJoCo 交权保留在分母中。[正式回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.3v07zk62/regression.json) [通过记录与哈希校验](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.3v07zk62/acceptance.md)

| 验收项 | Before | After |
|---|---|---|
| 冷启动、切换与不变量 | 旧批次的 483 拍 RMS 曾从 15.059196852347043 mm 波动至 30.4790453204342 mm | 两次 483 拍均为 RMS 15.112600913130946 mm、末差 2.9254848955033275 mm。Mode-Switch & Handover FSM 为 静止快切 20 ms / 运动换模 300 ms / 终局回正交权 1,020 ms。55/55 项不变量，阶段一 34 项命题中 14 项在注明的适用域内有证明、20 项有反例。快速包络补充 3 项解析证明 |
| 维护代码 | 重构前 31,224 有效行，归档同口径 29,717 行 | `8223a9a` 为 13,449 行，下降 56.93%。阶段二回归 73/73，仍为 6/8 安全完赛。计入后续代码后为 14,746 行，最终降幅 52.77% |
| 训练吞吐与收敛 | 归档 2,850 局累计 51.7762 个工作进程小时 | 六个完整 PPO 波次共 120 局、57,081 宏步、912.892 s。RTX 3050 的 2,565 局向量训练含更新为 73,181.61 宏步/s，相对切片约 1,170.39×。285 局 3D 微调用时 2,039.303 s。实测端到端 10.619226×，固定 3D 段的上界为 10.631664×。双引擎零微调迁移已通过 |
| 合格完赛与路线耗时 | `9f055d5` 同场景 0/8，归档报告两组 M1 合计 27/32，评测队列不同 | 直达恢复 6/8。最终双引擎冻结和快速均 6/8；失败封顶 IQM 106.695 → 44.835 s，2.37973×。Gazebo 四场 2.42–2.78× |

### 双引擎直达结果

| 工况 | MuJoCo 结局 / 耗时 s | 净空 / P5 真距 mm | Gazebo 结局 / 耗时 s | 净空 / P5 真距 mm |
|---|---|---:|---|---:|
| 标称 | 完赛 / 111.04 | 156.109 / 17.215 | 完赛 / 92.92 | 78.970 / 12.016 |
| 低摩擦 | 提前结束 / 93.44 | 113.200 / 90.264 | 完赛 / 105.62 | 74.033 / 6.124 |
| 慢舵 | 完赛 / 114.04 | 133.115 / 11.731 | 完赛 / 110.12 | 67.962 / 7.180 |
| 极端组合 | 提前结束 / 118.78 | 179.749 / 126.084 | 完赛 / 95.18 | 143.078 / 14.174 |

直达配置按公开近程避障与公开停稳退出，连续 26 份带原生测量时戳的四轮反馈是退出前置条件。独立 1 ms 原生考官和 Mode-Switch & Handover FSM 真实回中释放仍参与判定。历史 24 组缺失轮速按「历史归档不可判定（非 V2 缺陷）」保留。P5 公开位置与真值的差异按「传感可观测性反例/边界」登记。[不变量与反例](invariants_report.md) [冷启动复核](golden_regression.md)

第一版直达恢复 `f652f4d` 是 4/8。Gazebo 慢舵在 52.983 mm 净空被独立考官中止，MuJoCo 慢舵在 P3 前停滞。逐拍对照将 MuJoCo 首次分岔定位到 P1 的收紧捕获规则。恢复归档公开捕获条件后两例慢舵均完赛。[首批失败原件](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.umjh6osc/regression.json)

## 阶段二维护范围与复现

统计 Git 中 Python、C/C++ 的有效物理行。排除 `assets`、`evidence`、`vendor`、各级 `test` 与 `tests` 目录及空行、注释、独立 Python 文档字符串。预留 2,163 行至基线 50% 上限 15,612 行。新版场景和方法用同一 YAML 描述，签名策略使用统一的 `Policy(obs, mask)` 与环境执行循环。退役的专项实验、冻结发布流程和旧报告入口可在独立工作树运行原始代码。

~~~bash
cd ~/wing_mujoco_ws
export PATH="$HOME/.local/wing-sim/bin:$PATH"
.venv/bin/python -m bench.v2_loc 2d3612e
.venv/bin/python -m bench.v2_loc 8223a9a
make regression
make invariants
make smoke-four
git worktree add --detach "$HOME/wing-v2-archived-2909484" 2909484
~~~

[重构前覆盖率](../../wing_mujoco_runs/v2-fast-minimal-verified/loc-audit/coverage-before.txt) [静态扫描](../../wing_mujoco_runs/v2-fast-minimal-verified/loc-audit/vulture-before.txt)


重构后最低净空 74.098 mm，八场安全，73 项全部通过。签名 B2、B3、B4、B5、M1、M2 均通过统一执行器的短程原生回放。[阶段二正式回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.2s9rg8ar/regression.json) [六策略 ABI 回放](../../wing_mujoco_runs/v2-fast-minimal-verified/loc-audit/runner-check.json)

## 阶段三的计时口径

基线使用实际 10 个进程、同一台 Ryzen 7 6800H，拉出冻结 300 局 PPO 的 6 个完整 20 局波次。每个波次使用对应归档的前序权重、固定场景和随机种子，重新收集轨迹、训练并验证 ONNX 导出。实测 62.527661 宏步/s。按该片段外推 2,850 局为 21,681.184 s 墙钟。片段总工作进程时间外推为 53.536 小时，较归档 51.776 小时高 3.40%。墙钟外推沿用该配额，归档累计时间单独列报。[基线回执](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/baseline-120/baseline.json)

平面动力学批量 2,048，使用 RTX 3050，积分步长 20 ms。宏决策和内部物理步分别计量。2,565 局有 174,798 次宏决策、10,347,518 个物理步。纯采样为 124,535.80 宏步/s（1,991.69×），含向量 PPO 更新为 73,181.61 宏步/s（1,170.39×）。脱离平面模型后的实际路线指标由冻结后的独立评测判定。向量模型中原生碰撞判定由平面净空代理代替，向量预训的完赛不能计入部署门禁。[向量化训练回执](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/curriculum-2850/vector.json)

完整 3D 保留原生 1 ms 接触与 10 Hz 雷达。在仅供控制器内部的拍上跳过未被使用的八扇区提取，宏动作边界的策略输入仍完整。PPO 轨迹免压缩并跳过未使用的教师推理。端到端用实测向量采样与更新时间加上全段 3D 训练时间。Amdahl 上界按当前已测 3D 段占时计算，表示固定本次 3D 管线时的上限。


285 局共取得 133,484 宏步，原生段 65.4557 宏步/s，约为归档切片的 1.0468×。该段包含数据采集、PPO 更新和 ONNX 发布。原生源域训练回合有 248 次完赛，31 次提前结束和 6 次超时。此统计来自训练样本，部署门禁以独立配对回放为准。[完整原生训练回执](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/curriculum-2850/native.json)

~~~bash
cd ~/wing_mujoco_ws
p="$HOME/wing_mujoco_runs/v2-fast-minimal-verified/training-v2"
export PATH="$HOME/.local/wing-sim/bin:$PATH"
export PYTHONPATH="$p/deps:$PWD"
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
.venv/bin/python -m bench.v2_vector_train --device auto --batch 2048 --workers 10 \
  --warm "$HOME/wing_mujoco_runs/sim2sim-01/386761/b5" --output "$p/reproduce-2850"
.venv/bin/python -m bench.v2_transfer --curriculum "$p/reproduce-2850" --output "$p/reproduce-transfer"
.venv/bin/python -m bench.v2_training_report --baseline "$p/baseline-120/baseline.json" \
  --curriculum "$p/reproduce-2850" --transfer "$p/reproduce-transfer/transfer.json"
~~~

归档切片也可重新测量。独立工作树需要冻结的 Mode-Switch & Handover FSM 和分配器库。本机的归档构建已复制到隔离目录。

~~~bash
cd "$p/baseline-src"
PYTHONPATH="$PWD" "$HOME/wing_mujoco_ws/.venv/bin/python" -B \
  "$HOME/wing_mujoco_ws/bench/v2_train_baseline.py" --workers 10 \
  --checkpoint-source "$HOME/wing_mujoco_runs/sim2sim-01/386761/m2" \
  --output "$p/reproduce-baseline"
~~~


最终权重冻结后，独立 MuJoCo 的完赛从 1/4 到 2/4，失败封顶 IQM 从 135.00 s 到 123.83 s。Gazebo 从 2/4 到 4/4，失败封顶 IQM 从 119.95 s 到 91.17 s。候选八场零碰撞、零落翼，最低净空 67.247 mm。归档对照有两场 Gazebo 独立考官触停。阶段三门禁通过。[训练验收](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/acceptance-training.json) [双引擎原生配对](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/transfer-2850/transfer.json)

## 阶段四物理下界

登记的 −30° 路线从入口经五个途经点长 12.355082 m。用五个准入圆盘的半径对相邻段作三角不等式，实际必经总位移至少 12.065082 m。在 P1 和 P5 分别保留 500 ms 停稳。以下是对这个路径长度下界的理想直行计算。弯道、航向、独立净空、观测及 Mode-Switch & Handover FSM 回中可能要求额外时间。黄金 Mode-Switch & Handover FSM 的 1.020 s 为登记初态的实测退出耗时，单列。

| 包络 | 平面理想下界 |
|---|---:|
| 冻结应用 0.16 / 0.22 m/s 速度帽和冻结轮速斜率 | 57.273 s |
| 仅冻结 SDK 的 2.52 m/s 线速和轮速斜率 | 10.271 s |
| 解除速度帽且只计平面摩擦的理想下界，μ=1.00 / 0.30 | 3.647 s / 5.833 s |

快速包络对固定的走廊曲线前后向约束加速度、减速度、曲率横向加速度和 25 RPM 最低舵速。−30° 曲线的离散时间表积分为 25.734 s，从 P1 起算，未计传感等待和交权。公开局部扫掠控制最终行程。快速控制以 0.30 摩擦先验起步。四轮运动学反推偏航和 IMU 偏航存在持续差异时，在线降低有效摩擦预算，随后缓慢恢复。该估计只用于保守限速。两条配置继续使用原 Mode-Switch & Handover FSM 电机、舵角和交权保护。[物理下界复算器](../bench/v2_route_bounds.py)


### 常规方法的双引擎对照

四工况 × 两引擎 × 六个方法或配置，共 48 场。最终各场共用种子、场景、时限、安全线与受验控制源码指纹。IQM 对各类失败统一记 135 s 后取中间两个四分位。考官触停的净空为触停前最低值，该场不计完赛。

| 方法与配置 | 完赛 | 全尝试 IQM s | 最低净空 mm | 考官触停 |
|---|---:|---:|---:|---:|
| 冻结 B2 | 6/8 | 90.985 | 63.348 | 0 |
| 冻结 B3 | 5/8 | 115.040 | 52.997 | 1 |
| 冻结 B4 | 5/8 | 113.895 | 52.987 | 1 |
| 冻结 B5 | 4/8 | 130.860 | 52.985 | 1 |
| 冻结 M1 | 6/8 | 106.695 | 66.482 | 0 |
| 快速 M1 | 6/8 | 44.835 | 90.984 | 0 |

B2 的两个标称场均完赛，MuJoCo 83.24 s、Gazebo 84.24 s。快速 M1 的失败封顶 IQM 比冻结 B2 快 2.029×。早期快速 M1 为 4/8。慢舵 Gazebo 的 P1 驻留真距 32.070 mm。标称 Gazebo 完成公开 P5 停稳，随后 Mode-Switch & Handover FSM 回中时一轮达到 0.536811 RPM，保护进入控制丢失。快速配置恢复公开 P1 的 23 mm 余量并在进场过程中完成直线对正，后续交权仍按公开四轮 ≤0.5 RPM 连续 500 ms 和真实 Mode-Switch & Handover FSM 回中释放。此修正后，独立快速八场为 6/8，最低净空 108.967 mm，冻结与快速失败封顶 IQM 为 107.010 / 71.130 s。连续平移的下一版本在有可验证扫掠时保留相容动作，扫掠不确定时恢复原合法动作。[最终同源码 48 场](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/final-roster-summary.json) [早期问题原件](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/paired-final/comparison.json) [修复后首次配对](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/handoff-acceptance.json)

M1 更新采用 2,565 局独立向量回放和阶段三 285 局原生记录，拟合样本 8,100 / 855。下游 Gazebo 评测权重冻结。对拟合网络重算原有浮点区间证书，公开输入范围内价值头绝对值上界 31，残差头 47 s，实际规划持续时间仍按剩余时间截断。净空和 P5 真距由独立原生评分读取。[拟合与签名回执](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/m1-fitted/fit.json)




### 最终冻结与快速配对

冻结与快速均运行候选 2afa4f2 的原生执行器和独立安全裁判。快速版本 6/8 有效完赛，八场零碰撞、零落翼，最低净空 90.984 mm。回执覆盖 339,840 个原生毫秒、16,992 份带时戳的实测四轮转速。共有 84 个快速路线证据文件已计算 SHA-256，逐案源码哈希与测试提交一致。

| 引擎与工况 | 冻结结果及秒数 | 快速结果及秒数 | 完赛提速 | 最小净空 mm 冻结 / 快速 | P5 真距 mm 冻结 / 快速 |
|---|---|---|---:|---:|---:|
| gazebo 标称 | 完赛 92.36 | 完赛 38.06 | 2.427× | 152.700 / 139.190 | 37.257 / 8.061 |
| gazebo 低摩擦 | 完赛 89.96 | 完赛 36.56 | 2.461× | 71.041 / 122.433 | 11.082 / 34.367 |
| gazebo 慢舵 | 完赛 109.60 | 完赛 39.48 | 2.776× | 66.482 / 102.464 | 10.099 / 24.204 |
| gazebo 极端 | 完赛 93.76 | 完赛 38.72 | 2.421× | 113.978 / 128.878 | 6.198 / 28.495 |
| mujoco 标称 | 完赛 111.04 | 完赛 60.78 | 1.827× | 156.109 / 133.187 | 17.215 / 9.706 |
| mujoco 低摩擦 | 提前交权 93.44 | 提前交权 41.74 | — | 113.200 / 209.875 | 90.264 / 173.449 |
| mujoco 慢舵 | 完赛 112.38 | 完赛 40.36 | 2.784× | 92.875 / 90.984 | 11.892 / 9.269 |
| mujoco 极端 | 提前交权 118.78 | 提前交权 44.14 | — | 179.749 / 212.920 | 126.084 / 195.124 |


四场 Gazebo 均在 40 s 内完赛。双引擎失败封顶 IQM **106.695 → 44.835 s**，提速 **2.37973×**。MuJoCo 标称为 1.827×，慢舵为 2.784×。MuJoCo 低摩和极端的 P5 真距分别为 173.449、195.124 mm，均计入失败。实际终端仍使用签名 Mode-Switch & Handover FSM 的零牵引、驻留与回中保护。[配对统计](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/verified-speed-2afa4f2.json) [快速原生回执](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/fast-verified-2afa4f2/cohort.json) [完整验收回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.spgbs4gm/acceptance.md)

相容平移共用同一轮系几何，包含低速回退段，减少 A1/A5 切换造成的停稳。圆盘内的对直截获发生在 500 ms 驻留前。快速版本没有引入额外标签回访或终点定位通道。两组原生回放中，最低在线有效摩擦预算为 0.266，输出范围为 [0.18, 0.30]。该估计表示基于公开偏航一致性的保守降额，材料摩擦系数由原生标定给出。

最终冻结 73 项回归全部通过，其中 55 项不变量、10 项黄金和时钟测试、8 场冻结路线。两次独立 483 拍的全精度 RMS / 末差仍为 15.112600913130946 / 2.9254848955033275 mm。CPU/GPU 同状态差分两项与快速包络五项通过。冻结归档与发布级实车 SDK 均经哈希校验。

固定曲线的转向松弛使用 v²κ≤μg 与 v|κ|≤舵角速度，按固定航向、平面、切向滚动计算。标称、低摩、慢舵、极端的离散转向积分为 1.330、1.379、2.626、2.653 s。该数值是转向一项的松弛，只能与全程加速下界取较大者，不能相加。真实试验还包括传感与 Mode-Switch & Handover FSM 交权，计划表的固定轨迹也不等价于全局最优轨迹。[物理下界原件](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/bounds.json)

~~~bash
cd ~/wing_mujoco_ws
export PATH="$HOME/.local/wing-sim/bin:$PATH"
export PYTHONUTF8=1
b="$HOME/wing_mujoco_runs/v2-fast-minimal-verified"
export PYTHONPATH="$b/test-libs:$PWD"
.venv/bin/python -m bench.v2_route_bounds
.venv/bin/python -m bench.v2_fast_route --fast-bundles "$b/route-v2/m1-fitted/bundles" \
  --output "$b/route-v2/reproduce-roster"
.venv/bin/python -m bench.v2_fast_route --profile fast --method M1 \
  --bundles "$b/route-v2/m1-fitted/bundles" --output "$b/route-v2/reproduce-fast"
make regression
.venv/bin/python -m bench.v2_fast_route --parallel-conditions --profile frozen \
  --method B2 B3 B4 B5 --output "$b/route-v2/reproduce-baselines"
.venv/bin/python -m bench.v2_route_report --frozen "$b/regression.spgbs4gm/regression.json" \
  --fast "$b/route-v2/fast-verified-2afa4f2/cohort.json"
~~~
