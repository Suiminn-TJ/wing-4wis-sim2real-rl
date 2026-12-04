# V2 四阶段验收

## 阶段一已放行

`2d3612e` 的 73 项正式门禁全部通过。M1 在两引擎四工况合计 **6/8** 有效完赛。八场零碰撞、零落翼，最小实体净空 **67.962 mm**，其中七场 ≥70 mm。两例真距超限的 MuJoCo 交权保留在分母中。[正式回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.3v07zk62/regression.json) [通过记录与哈希校验](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.3v07zk62/acceptance.md)

| 验收项 | Before | After |
|---|---|---|
| 冷启动、切换与不变量 | 旧批次的 483 拍 RMS 曾从 15.059196852347043 mm 波动至 30.4790453204342 mm | 两次 483 拍均为 RMS 15.112600913130946 mm、末差 2.9254848955033275 mm。H16 为 20 / 300 / 1020 ms。55/55 项不变量，34 项命题中 14 项在注明的适用域内有证明、20 项有反例 |
| 维护代码 | 重构前 31,224 有效行，归档同口径 29,717 行 | `8223a9a` 为 13,449 行，下降 56.93%。阶段二回归 73/73，仍为 6/8 安全完赛。计入后续代码后为 14,713 行，最终降幅 52.88% |
| 训练吞吐与收敛 | 归档 2,850 局累计 51.7762 个工作进程小时 | 六个完整 PPO 波次共 120 局、57,081 宏步、912.892 s。RTX 3050 的 2,565 局向量训练含更新为 73,181.61 宏步/s，相对切片约 1,170.39×。285 局 3D 微调用时 2,039.303 s。实测端到端 10.619226×，固定 3D 段的上界为 10.631664×。双引擎零微调迁移已通过 |
| 合格完赛与路线耗时 | `9f055d5` 同场景 0/8，归档报告两组 M1 合计 27/32，评测队列不同 | 直达恢复 6/8。最终双引擎冻结和快速均 6/8；失败封顶 IQM 106.915 → 55.120 s，1.93968×。Gazebo 四场 2.20–2.93× |

### 双引擎直达结果

| 工况 | MuJoCo 结局 / 耗时 s | 净空 / P5 真距 mm | Gazebo 结局 / 耗时 s | 净空 / P5 真距 mm |
|---|---|---:|---|---:|
| 标称 | 完赛 / 111.04 | 156.109 / 17.215 | 完赛 / 92.92 | 78.970 / 12.016 |
| 低摩擦 | 提前结束 / 93.44 | 113.200 / 90.264 | 完赛 / 105.62 | 74.033 / 6.124 |
| 慢舵 | 完赛 / 114.04 | 133.115 / 11.731 | 完赛 / 110.12 | 67.962 / 7.180 |
| 极端组合 | 提前结束 / 118.78 | 179.749 / 126.084 | 完赛 / 95.18 | 143.078 / 14.174 |

直达配置按公开近程避障与公开停稳退出，连续 26 份带原生测量时戳的四轮反馈是退出前置条件。独立 1 ms 原生考官和 H16 真实回中释放仍参与判定。历史 24 组缺失轮速按「历史归档不可判定（非 V2 缺陷）」保留。P5 公开位置与真值的差异按「传感可观测性反例/边界」登记。[不变量与反例](invariants_report.md) [冷启动复核](golden_regression.md)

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

归档切片也可重新测量。独立工作树需要冻结的 H16 和分配器库。本机的归档构建已复制到隔离目录。

~~~bash
cd "$p/baseline-src"
PYTHONPATH="$PWD" "$HOME/wing_mujoco_ws/.venv/bin/python" -B \
  "$HOME/wing_mujoco_ws/bench/v2_train_baseline.py" --workers 10 \
  --checkpoint-source "$HOME/wing_mujoco_runs/sim2sim-01/386761/m2" \
  --output "$p/reproduce-baseline"
~~~


最终权重冻结后，独立 MuJoCo 的完赛从 1/4 到 2/4，失败封顶 IQM 从 135.00 s 到 123.83 s。Gazebo 从 2/4 到 4/4，失败封顶 IQM 从 119.95 s 到 91.17 s。候选八场零碰撞、零落翼，最低净空 67.247 mm。归档对照有两场 Gazebo 独立考官触停。阶段三门禁通过。[训练验收](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/acceptance-training.json) [双引擎原生配对](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/transfer-2850/transfer.json)

## 阶段四物理下界

登记的 −30° 路线从入口经五个途经点长 12.355082 m。用五个准入圆盘的半径对相邻段作三角不等式，实际必经总位移至少 12.065082 m。在 P1 和 P5 分别保留 500 ms 停稳。以下是对这个路径长度下界的理想直行计算。弯道、航向、独立净空、观测及 H16 回中可能要求额外时间。黄金 H16 的 1.020 s 为登记初态的实测退出耗时，单列。

| 包络 | 平面理想下界 |
|---|---:|
| 冻结应用 0.16 / 0.22 m/s 速度帽和冻结轮速斜率 | 57.273 s |
| 仅冻结 SDK 的 2.52 m/s 线速和轮速斜率 | 10.271 s |
| 解除速度帽且只计平面摩擦的理想下界，μ=1.00 / 0.30 | 3.647 s / 5.833 s |

快速包络对固定的走廊曲线前后向约束加速度、减速度、曲率横向加速度和 25 RPM 最低舵速。−30° 曲线的离散时间表积分为 25.734 s，从 P1 起算，未计传感等待和交权。公开局部扫掠控制最终行程。当前实现使用保守摩擦下界，实车摩擦在线估计、全球时间最优的证明均未完成。两条配置继续使用原 H16 电机、舵角和交权保护。[物理下界复算器](../bench/v2_route_bounds.py)


### 常规方法的双引擎对照

四工况 × 两引擎 × 六个方法或配置，共 48 场。IQM 对各类失败统一记 135 s 后取中间两个四分位。考官触停的净空为触停前最低值，该场不计完赛。

| 方法与配置 | 完赛 | 全尝试 IQM s | 最低净空 mm | 考官触停 |
|---|---:|---:|---:|---:|
| 冻结 B2 | 6/8 | 90.515 | 71.209 | 0 |
| 冻结 B3 | 5/8 | 114.945 | 52.998 | 1 |
| 冻结 B4 | 4/8 | 118.635 | 52.998 | 1 |
| 冻结 B5 | 4/8 | 124.950 | 53.000 | 1 |
| 冻结 M1 | 5/8 | 116.810 | 52.978 | 1 |

B2 的两个标称场均完赛，MuJoCo 83.24 s、Gazebo 84.06 s。首轮新 M1 为 4/8。慢舵 Gazebo 的 P1 驻留真距 32.070 mm。标称 Gazebo 完成公开 P5 停稳，随后 H16 回中时一轮达到 0.536811 RPM，保护进入控制丢失。快速配置恢复公开 P1 的 23 mm 余量并在进场过程中完成直线对正，后续交权仍按公开四轮 ≤0.5 RPM 连续 500 ms 和真实 H16 回中释放。此修正后，独立快速八场为 6/8，最低净空 108.967 mm，冻结与快速失败封顶 IQM 为 107.010 / 71.130 s。连续平移的下一版本在有可验证扫掠时保留相容动作，扫掠不确定时恢复原合法动作。[48 场原件](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/paired-final/comparison.json) [修复后首次配对](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/handoff-acceptance.json)

M1 更新采用 2,565 局独立向量回放和阶段三 285 局原生记录，拟合样本 8,100 / 855。下游 Gazebo 评测权重冻结。对拟合网络重算原有浮点区间证书，公开输入范围内价值头绝对值上界 31，残差头 47 s，实际规划持续时间仍按剩余时间截断。净空和 P5 真距由独立原生评分读取。[拟合与签名回执](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/m1-fitted/fit.json)


### 最终冻结与快速配对

冻结与快速均使用分支提交 6e8decb 的同一原生执行器和安全裁判。保留版本在两引擎合计 6/8，八场零碰撞、零落翼，快速配置最低净空 78.356 mm。记录 379,160 个原生毫秒与 18,958 份带时戳的四轮实测。

| 引擎与工况 | 冻结结果及秒数 | 快速结果及秒数 | 完赛提速 | 最小净空 mm 冻结 / 快速 | P5 真距 mm 冻结 / 快速 |
|---|---|---|---:|---:|---:|
| gazebo 标称 | 完赛 91.76 | 完赛 40.50 | 2.266× | 136.609 / 148.273 | 3.291 / 8.303 |
| gazebo 低摩擦 | 完赛 107.20 | 完赛 36.62 | 2.927× | 66.151 / 122.977 | 4.857 / 21.076 |
| gazebo 慢舵 | 完赛 91.80 | 完赛 40.94 | 2.242× | 108.854 / 78.356 | 3.946 / 4.822 |
| gazebo 极端 | 完赛 95.38 | 完赛 43.38 | 2.199× | 109.947 / 88.259 | 4.323 / 45.254 |
| mujoco 标称 | 完赛 111.04 | 完赛 63.18 | 1.758× | 156.109 / 117.169 | 17.215 / 20.382 |
| mujoco 低摩擦 | 提前交权 93.44 | 提前交权 41.96 | — | 113.200 / 197.181 | 90.264 / 128.057 |
| mujoco 慢舵 | 完赛 114.04 | 完赛 72.98 | 1.563× | 133.115 / 118.489 | 11.731 / 7.323 |
| mujoco 极端 | 提前交权 118.78 | 提前交权 39.60 | — | 179.749 / 139.616 | 126.084 / 152.763 |


四场 Gazebo 均在 44 s 内完赛。双引擎失败封顶 IQM 为 106.915 → 55.120 s，提速 1.93968×，距严格 2× 还差 1.663 s。MuJoCo 两场有效完赛的倍率为 1.758× 和 1.563×，P3 支承扫掠和切换停顿仍占主要差距。MuJoCo 两场提前交权继续按 P5 真距失格入账。较高巡航速度与入口模式进一步收窄已在隔离环境试验，两者均未提高本验收的保留结果。[配对统计](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/verified-speed.json) [快速原生回执与哈希](../../wing_mujoco_runs/v2-fast-minimal-verified/route-v2/fast-verified-6e8decb/cohort.json) [最终冻结回归](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.dxf8o79x/regression.json)

最终 73 项回归全部通过，其中 55 项不变量、10 项黄金和时钟测试、8 场冻结路线。两次独立 483 拍的全精度 RMS / 末差仍为 15.112600913130946 / 2.9254848955033275 mm。CPU 与 GPU 向量模型通过同状态差分检查。独立快速包络单测验证加减速包络、途经点圆盘、公开传感否决与合法动作回退。冻结原件和发布版实车 SDK 均通过哈希保护。

固定走廊路径的离散转向松弛，按曲率乘以速度不得超过舵角变化率、速度平方乘曲率不得超过 μg。用已计算的采样曲率积分，四工况依次为 1.330、1.379、2.626、2.653 s。该值与直线加速下界的较大者仍只是松弛下界，实际规划表另含曲率、净空与减速限制。公开轮速、偏航和位置反馈用于连续控制，实时绝对摩擦估计仍缺少独立验证。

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
.venv/bin/python -m bench.v2_route_report --frozen "$b/regression.dxf8o79x/regression.json" \
  --fast "$b/route-v2/fast-verified-6e8decb/cohort.json"
~~~
