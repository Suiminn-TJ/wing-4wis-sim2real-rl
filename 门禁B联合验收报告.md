# 门禁 B 联合验收报告

**联合判定：四轮接触达标，P4/202 排序条件未通过，正式长训练冻结。** 两套参数先用独立标定数据选定，再按原协议复跑。−30° 主线两趟均达到 95% 的逐趟支承门槛。P4 对角初角下，两套模型均由右后支点转先完成。用同一采集和评分程序恢复归档刚性轮时，中心转重新取得优势。本次负结果适用于已登记的路线、初态和种子，不能据此判断其他场景的最优机动。[冻结协议](evidence/gate-b/protocol.json) · [参数冻结记录](evidence/gate-b/physics/frozen-profiles.json) · [机器判定](evidence/gate-b/release.json)

## 一、轮胎标定与实际支承

隔离 URDF 使用原 C919 三角网格、1 ms ODE、原摩擦、16.11 kg 总质量和 0.0535 m 名义半径。平地名义每轮 39.5 N，实测稳态约 39.1 N。8.8 kN/m 首试的平面受机场资产干扰，平面门槛使用校准专用抬高平面重新测量。校准用翼面 P2、最差断面和该断面起步的 6 s 沿线运动，排除 P4/202。保留了失败标定及最后展开的 SDF。缺少实胎负载曲线，以下数值为当前 ODE 模型的等效参数。[标定索引](evidence/gate-b/physics/calibration-index.json) · [实际 SDF 参数](evidence/gate-b/physics/effective-models.json)

| 物理模型 | 轮胎 kp / kd，minDepth | 平面末 2 s 四轮静态压陷 | 车身高度 P99−P1 |
|---|---|---:|---:|
| 柔顺胎 | 4050 N/m，550 N·s/m，0.10 mm | 实测轴心距平面 48.565 mm，胎压陷 4.935 mm | 0.00003 mm |
| ±8 mm 微悬架 | 轮胎 45000 / 450，0.10 mm；弹簧 4800 N/m，阻尼 110 N·s/m，参考 −5.2 mm | 实测轴心距平面约 52.964 mm，胎约 0.536 mm，含悬架总压陷约 5.69 mm | 0.00124 mm |

上表用实测车身位姿、轮轴偏置和各轮行程还原轮心高度，并与原生接触深度交叉核对。按 ODE 接触深度加悬架变形计算的微悬架总压陷为 5.692–5.697 mm。两者均通过平面 3–6 mm 和 1 mm 高度波动门槛。[轮心几何复核](evidence/gate-b/physics/flat-hub-geometry.json) · [柔顺胎标定](evidence/gate-b/physics/rubber-4050/calibration.json) · [微悬架标定](evidence/gate-b/physics/spring-4800/calibration.json)

| −30° 模型 / 种子 | 全程四轮同时接触步 / 物理步 | 接触率 | 用时 | P1 / P4 / 最差断面四轮接触步 |
|---|---:|---:|---:|---|
| 柔顺胎，101 | 69,397 / 69,780 | 99.451% | 69.78 s | 4,498 / 3,099 / 910 |
| 柔顺胎，102 | 69,210 / 69,460 | 99.640% | 69.46 s | 3,969 / 3,329 / 896 |
| 微悬架，101 | 68,900 / 68,900 | 100% | 68.90 s | 3,980 / 无样本 / 908 |
| 微悬架，102 | 71,160 / 71,160 | 100% | 71.16 s | 4,009 / 4,861 / 907 |

四趟均完成 P1/P5，评分窗内零缺步、零车体碰翼、零柱体接触。表中所有有样本的检查圆窗均为 100% 同接触。微悬架 101 的路线到 P4 最近约 102 mm，未进入 100 mm 评分圆。柔顺胎的失接触步全部出现在 P3→P4 段，两趟分别为 383/6,880 和 250/6,880 步。其他三段巡检及进场均为 100%。微悬架在所有已走路段均为 100%。[柔顺逐段与逐轮记录](evidence/gate-b/patch/compliant/joint-patch-review.json) · [微悬架逐段与逐轮记录](evidence/gate-b/patch/suspension/joint-patch-review.json)

“同接触”采用四轮同时存在 ODE 轮翼接触点的原口径。若另要求四个轮子的瞬时向上力均超过 1 N，四趟比例仅为 44.19%、45.34%、42.99%、43.36%。主线轮胎最大接触深度约为柔顺胎 7.38 mm、微悬架 1.29 mm，微悬架最大行程 8.068 mm，较名义限位多 0.068 mm。按 20 ms 姿态重建，所有主线轮心均在 CAD 翼面之上，最低分别为 46.24 和 52.63 mm。微悬架在 P2 静置时俯仰 P99−P1 达 2.87°，最差断面达 2.06°；在独立离线横坡运动中，两种模型四轮接触仅为 37.53% 和 88.52%。这些工况限定了可宣称的稳定范围。[原生力、行程与几何记录](evidence/gate-b/patch/suspension/joint-patch-review.json) · [落车复验](evidence/gate-b/contract/settle-diagnostic/reset-summary.json)

## 二、P4 排序、时间与净空

在同一 −30° P4 附近柱体快照切换两种真实初角，每种初角分别执行中心转与右后支点转。Δt＝中心转耗时减右后支点转耗时；超过 ±0.020 s 才计胜负。各新模型四个起点的最大平面差分别为 0.0062 和 0.544 mm，航向差为 0.00039° 和 0.00685°。同期刚性对照四个起点的最大平面差为 0.091 mm。新模型八条局部轨迹均成功且四轮全程同接触。[同期刚性对照](evidence/gate-b/patch/contemporary-rigid/summary.json)

| 模型 | 真实初角 | 中心转 / 右后支点转 (s) | Δt (s) | 中心 / 支点最小净空 (mm) |
|---|---|---:|---:|---:|
| 归档刚性轮，同期复跑 | 四轮同向 | 19.46 / 18.10 | +1.36 | 51.082 / 51.198 |
| 归档刚性轮，同期复跑 | 对角 | 15.76 / 16.04 | −0.28 | 49.737 / 48.816 |
| 柔顺胎 | 四轮同向 | 14.76 / 12.42 | +2.34 | 51.031 / 49.570 |
| 柔顺胎 | 对角 | 14.32 / 11.80 | +2.52 | 50.615 / 49.515 |
| 微悬架 | 四轮同向 | 13.94 / 13.88 | +0.06 | 50.790 / 49.533 |
| 微悬架 | 对角 | 12.82 / 11.30 | +1.52 | 50.861 / 49.553 |

四条补丁后的支点转均略低于 50 mm 软净空，中心转多留约 1.1–1.5 mm。所有净空均为正，固定近障包络参与碰撞评分。归档刚性轮的历史 Δt 为 +2.22 / −1.00 s；同期对照复现了相同符号。当前证据支持“排序对轮翼接触模型敏感”。用 P4 反调刚度会损害该快照作为复验的独立性。[原始配对](evidence/gate-a/figures/paired-seeds.csv) · [柔顺胎复验](evidence/gate-b/patch/compliant/joint-patch-review.json) · [微悬架复验](evidence/gate-b/patch/suspension/joint-patch-review.json)

![主线四轮接触率和 P4 配对时差](evidence/gate-b/patch/physical-replay.png)

## 三、reset、算法与评测自检

最后一次调姿后清空旧代次。接管前检查实际非空有限 XYZ、100 ms 内 IMU、具名四舵四驱关节，并独立检查连续 200 ms 的实轮停稳。除对应仿真代次和采样时戳外，用 DDS writer 发布时戳剔除回绕时同一仿真时间迟到的旧包。真实 ROS 回环分别验证迟到、回绕、空点云、缺关节、非有限反馈和暂停恢复。原微悬架路线 102 的两次接管前失败均保留，同种子第三次通过原门槛。全 +90° 进场的落置高度由 CAD+74 mm 调整至 +52 mm；独立三次实测在 0.80、1.02、1.02 仿真秒获取真实停稳，首决策姿态最大平面差 0.811 mm。P4 复验快照保持原落置方法。[ROS 负测](evidence/gate-b/reset/ros-contract.json) · [路线 102 尝试](evidence/gate-b/patch/suspension/recovery.json) · [进场落置复核](evidence/gate-b/contract/settle-diagnostic/reset-summary.json)

| P0 项 | 实测证据 |
|---|---|
| 依赖和精确掩码 | SB3 / contrib 均为 2.8.0，已移除 imitation。RTX 3050 实算使用 torch 2.7.1+cu118，pip check 通过。原生掩码 BC/DAgger 小样本验证非法类别概率、梯度为零及单合法动作。CPU ONNX Runtime 与 PyTorch 32/32 动作相同，最大概率误差 2.98×10⁻⁸。[环境锁与回退](evidence/gate-b/learning/rollback.md) · [运行时](evidence/gate-b/learning/runtime.json) · [学习测试](evidence/gate-b/learning/contracts.json) |
| Gym、公开观测与特权 Critic | Env 内建掩码，52 公开量加 3×16 历史共 100 维，固定量程缩放。四个 Critic 特权量经独立输入；改变它们后 Actor 不变。三进程 MaskableEvalCallback 完成短测试；真 Gazebo 域 116 私有侧收到 126 条 odom、97 条动态和 1 条静态 TF，隔离部署的 ONNX Actor 三项均零，实体查询和评分文件也受隔离。[部署权限正负控](evidence/gate-b/learning/deployment-boundary.json) |
| 时长一致 GAE、PBRS 与硬终止 | 变时长手算 GAE 最大绝对误差 4.44×10⁻¹⁶；同姿态 P1 切换势能跳变及终态望远镜求和误差均为零。全线 135 s、局部 P4/P5 默认 35 s，另有显式 3/8/30 s 诊断覆盖，超时 terminated、−20、零自举。专家前缀排除于 PPO 梯度。真实并发压力测试另用短硬时限核对自动 reset。[数学与终态测试](evidence/gate-b/contract/checks.json) |
| 七项原语与盲区 | A3/A4 从公开扇区选择支点，未知扇区禁用对应转法。A2/A3/A4 以契约样例验证两个转向的 <3°/3 s 主动旋转上限；2 s 换模再转 3 s 对应 5 s 的决策历时，A5 对位收口 1.5°。P5 另在本地快照实跑，提供已完成 P1 和居中舵角，单步 A5 从驻留到回正交权共 1.34 s，完成后才发 +40；此数包含 0.5 s 对位驻留。[P5 实测](evidence/gate-b/contract/local-p5-01/result.json) |
| 舵角安全与统计脚本 | 每控制拍对已经生效的参考计算各轮与任一轮 >0.15 rad 累计时间，分开记录原始选角、下发参考和真实反馈的最大机械角跳变。跨限位、恰在阈值、多轮重合及归档 Mode-Switch & Handover FSM 轨迹均有测试。rliable 配对重采样测试在已知 +2 s 的构造样本中给出 95% 区间 [2,2]，失败按 135 s 计，缺失配对阻止排名。[控制拍复核](evidence/gate-b/contract/checks.json) · [统计自检](evidence/gate-b/contract/evaluation-checks.json) |

### 三实例业务闭环

最终复测固定三槽各跑 30 仿真秒，共同放行至最后一个硬截止及其 SB3 自动 reset 完成，**90.000 / 56.786 = 1.58491×**。以 A0、A1、A5 轮转错相，三槽分别计入 26、27、26 次决策；同步推进的额外 1.52 仿真秒排除于分子。三槽按预设硬时限终止，零基础设施失败，未触发世界重建。此前用旧会话释放看门狗恢复时，有一次原种子重建成功，花 24.50 墙钟秒。第 05 次固定动作对照为 1.033×，第 06 次短验因完成槽反复多跑回合而主动收止。最终短验在各槽自动 reset 后停止给已完成的槽继续派发，30 s 正式计时窗口保留原同步三槽。归档裸仿真 3.424×、固定动作对照和轮转业务结果对应三个不同负载。[最终三槽](evidence/gate-b/contract/real-three-07/summary.json) · [固定动作对照](evidence/gate-b/contract/real-three-05/summary.json) · [停止尝试](evidence/gate-b/contract/real-three-06/summary.json)

| 最终三槽 30 s 窗口 | 槽 0 | 槽 1 | 槽 2 |
|---|---:|---:|---:|
| 实际点云帧 | 299 | 300 | 300 |
| 新鲜 IMU 控制采样 | 1501/1501 | 1501/1501 | 1501/1501 |
| 原生四轮接触步 / 总步 | 30000/30000 | 30000/30000 | 29989/30000 |
| 任一轮及各轮 >0.15 rad 累计 | 全部 0 s | 全部 0 s | 全部 0 s |
| 原始选角最大跳变 | 68.854° | 125.774° | 124.061° |
| 已生效参考最大跳变 | 6.000° | 6.000° | 6.000° |
| 真实反馈单拍最大跳变 | 5.999° | 5.997° | 6.001° |

业务计时窗进程树平均 2.122 vCPU、RSS 峰值 7.532 GiB、最低可用内存 5.275 GiB；从建世界到关闭共 89.959 墙钟秒，最大同时运行 3 个 gzserver。终止拍在线评分与 ODE 更新末相差 1 ms，在线共 89,997 步；逐个终止窗口读回原生 CSV 后为 90,000/90,000 步，89,989 步四轮同接触，零车体碰翼及柱体接触。独立的三槽 3 s 硬截止测试全部取得 −20 终止项、零自举并进入新代次，9,000 个原生步均四轮同接触。[原生窗口与末拍](evidence/gate-b/contract/real-three-07/native-throughput.json) · [硬截止回读](evidence/gate-b/contract/real-three-07/native-warmup_hard_limit.json) · [控制拍与传感器](evidence/gate-b/contract/real-three-07/transitions.jsonl)

P4 三个快照的评分侧最小净空为 51.312、50.620、50.967 mm，公开侧八个扇区均未知。A3/A4 在三槽均被屏蔽，实际执行 A2。这验证了盲区回退，无法从此窗口估计 A3/A4 通过在线感知后的转动性能。主负载中 A5 的 26 次公开感知保护均在 20 ms 返回。学习合约、真实部署隔离、终态、宏动作与物理安全项的独立 P0 自检通过；正式放行仍取决于物理双门槛。[P0 机器记录](evidence/gate-b/contract/p0.json) · [真实 P4 输入](evidence/gate-b/contract/real-three-07/summary.json)

## 四、实验预算与交付界限

冻结训练初始化 5 个，−30°、−40° 各 32 个配对情景，每条路线有同向、对角各 16 个。P4/202 只用于本报告诊断。B1–B5、M1、M2 及消融的正式训练和留出评测均为 0 回合，逐法完赛、碰撞、落翼、全样本节拍、IQM、95% CI 均无正式观测。当前有 B5/M2 学习入口与短契约样件，B5 的生产入口还依赖已标定的 B4 专家。B1–B4、M1 及其正式消融尚无端到端实现与实测。现有 ONNX 为契约测试样件。方法间性能差异和 Sim2Real 结论均待联合物理门禁放行后实测。[训练和留出清单](evidence/gate-b/protocol.json) · [运行放行文件](evidence/gate-b/release.json)

复核时在此 WSL 工作树执行 `sha256sum -c evidence/gate-b/SHA256SUMS`。原生 1 ms 数据、失败尝试和轨迹位于各物参的 `mission/runs`，逐决策数据和三实例资源采样位于 `evidence/gate-b/contract`。构建和采集均在 WSL 的 Linux 文件系统完成。默认展开的 SDF 与归档刚性轮的 SHA-256 相同；SDK/H16 的 Git 树对象见机器判定文件。[物理模型核验](evidence/gate-b/physics/effective-models.json)

## 五、复核入口

以下命令从独立 WSL 工作树根目录执行。生成 world 与运行证据时使用新目录。标定与两种模型的评分可分别重跑；同一时刻最多运行三个 Gazebo。

```bash
sim=(~/.local/bin/micromamba run -p ~/.local/wing-sim)
rl=(~/.local/wing-rl/bin/python -B)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"${sim[@]}" bash gate_h16/build.sh
"${sim[@]}" cmake -S gate_scene -B build/gate-scene -DCMAKE_BUILD_TYPE=Release
"${sim[@]}" cmake --build build/gate-scene --parallel 1
"${sim[@]}" bash gate_b/build_native.sh
"${sim[@]}" python -B -m gate_scene.world --angle -30 --output build/gate-scene/gate-minus30.world
"${rl[@]}" -m gate_b.contract_checks --out build/recheck/p0.json
"${rl[@]}" -m gate_b.evaluation_checks --out build/recheck/statistics.json
"${rl[@]}" -m gate_b.real_contract --out build/recheck/three-worlds
```

两个物理复验入口为 `gate_b.patch_trials`（三槽 Gazebo）和 `gate_b.score_patch`（读取该次运行目录）。前者从环境变量读取物参。复测时逐项载入冻结文件中同一模型的 `env`，用新标签记录。时间差按同种子同初角比较；如变更模型、起点或接触口径，另登记实验。[冻结物参及轴序](evidence/gate-b/physics/frozen-profiles.json)
