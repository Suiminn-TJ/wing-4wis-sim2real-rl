# V2 四阶段验收

## 阶段一已放行

`2d3612e` 的 73 项正式门禁全部通过。M1 在两引擎四工况合计 **6/8** 有效完赛。八场零碰撞、零落翼，最小实体净空 **67.962 mm**，其中七场 ≥70 mm。两例真距超限的 MuJoCo 交权保留在分母中。[正式回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.3v07zk62/regression.json) [通过记录与哈希校验](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.3v07zk62/acceptance.md)

| 验收项 | Before | After |
|---|---|---|
| 冷启动、切换与不变量 | 旧批次的 483 拍 RMS 曾从 15.059196852347043 mm 波动至 30.4790453204342 mm | 两次 483 拍均为 RMS 15.112600913130946 mm、末差 2.9254848955033275 mm。H16 为 20 / 300 / 1020 ms。55/55 项不变量，34 项命题中 14 项在注明的适用域内有证明、20 项有反例 |
| 维护代码 | 重构前 31,224 有效行，归档同口径 29,717 行 | `8223a9a` 为 13,449 行，下降 56.93%。阶段二回归 73/73，仍为 6/8 安全完赛 |
| 训练吞吐与收敛 | 归档 2,850 局累计 51.7762 个工作进程小时 | 六个完整 PPO 波次共 120 局、57,081 宏步、912.892 s。RTX 3050 的 2,565 局向量训练含更新为 73,181.61 宏步/s，相对切片约 1,170.39×。285 局原生 3D 微调与双引擎迁移运行中 |
| 合格完赛与路线耗时 | `9f055d5` 同场景 0/8，归档报告两组 M1 合计 27/32，评测队列不同 | 直达恢复 6/8。冻结与快速包络的同场倍率和物理下界待测 |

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

平面动力学批量 2,048，使用 RTX 3050，积分步长 20 ms。宏决策和内部物理步分别计量。2,565 局有 174,798 次宏决策、10,347,518 个物理步。纯采样为 124,535.80 宏步/s（1,991.69×），含向量 PPO 更新为 73,181.61 宏步/s（1,170.39×）。脱离平面模型后的实际路线指标由冻结后的独立评测判定。[向量化训练回执](../../wing_mujoco_runs/v2-fast-minimal-verified/training-v2/curriculum-2850/vector.json)

完整 3D 保留原生 1 ms 接触与 10 Hz 雷达。在仅供控制器内部的拍上跳过未被使用的八扇区提取，宏动作边界的策略输入仍完整。PPO 轨迹免压缩并跳过未使用的教师推理。端到端用实测向量采样与更新时间加上全段 3D 训练时间。Amdahl 上界按当前已测 3D 段占时计算，表示固定本次 3D 管线时的上限。
