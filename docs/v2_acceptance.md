# V2 四阶段验收记录

独立分支 `feat/v2-fast-minimal-verified`。正式批次 `regression.0l_dsgk_` 实测提交 `d11e6d6c6c155764e5c2b0ae1dfa6493376e5009`，源码与原生回执哈希均已复核。两引擎使用源验证选定的同一冻结 M1（训练种子 386761），七维动作掩码、100 维公开观测，场景种子 4832991，时限 135 s。

| 目标 | Before | 本批 After |
|---|---|---|
| 阶段一回归与安全完赛 | 五类必查命题，483 拍同动作，H16 三类切换 | 32 项已登记命题，14 项证明、18 项反例。48/48 项不变量测试通过。全部 60 项中 51 通过、9 失败、0 跳过。M1 完赛 0/8 |
| 阶段二维护 LOC | 归档前期估计 24,091 行，正式分母待复核 | 未进入重构，降幅未验收。阶段二拟保留 ≤45%，最终 ≤50% |
| 阶段三训练 | 归档 2,850 局、1,585,238 次决策、313,004.1 仿真秒，累计 51.7762 个工作进程小时 | 同配额代表性切片、纯向量化吞吐、含 285 局原生 3D 微调的端到端与收敛墙钟均未测 |
| 阶段四路线 | 原 M1 四工况全尝试 IQM 见下表 | 冻结／快速包络同场提速及两种理论下界待阶段四。当前没有 2× 结果 |

全批复核 1,080,000 个 1 ms 原生步和 54,000 组带源时戳的四轮实测（216,000 个轮速值）。8/8 场零碰撞、零落翼且净空 ≥50 mm，最低 78.214 mm，≥70 mm 为 8/8。[核验过的本批回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.0l_dsgk_/acceptance.md)

## 483 拍和 H16

约定 RMS ≤15.50 mm、末差 ≤3.50 mm。用未舍入毫米值作包含边界的比较，两位小数只供显示。之前批准的 483 拍完整数值为 15.067218665671371 / 2.870603083460577 mm。归档共同轨迹为 15.041624499935788 / 2.884157218785815 mm。

| 独立批次 | 共同控制拍 | RMS mm | 末差 mm | 本次实测结论 | M1 安全完赛 |
|---|---:|---:|---:|---|---:|
| [regression.axkpsfb8](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.axkpsfb8/acceptance.md) | 7 | 0.5496834224452053 | 0.7235876776502416 | 采集前缀，未形成指定同动作样本 | 1/8 |
| [regression.o0ducgsc](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.o0ducgsc/acceptance.md) | 483 | 15.059196852347043 | 2.8952043485122396 | 通过 | 1/8 |
| [regression.agfhy7k3](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.agfhy7k3/acceptance.md) | 81 | 15.620748699045834 | 24.838002921730403 | 采集前缀，未形成指定同动作样本 | 0/8 |
| [regression.0l_dsgk_](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.0l_dsgk_/acceptance.md) | 483 | 30.4790453204342 | 2.0148859339265646 | RMS 超限 | 0/8 |

H16 两引擎本批的快切、运动换模、退出交权均为 20 / 300 / 1020 ms。81 拍的一批中，前六宏分别因 `stale_cloud` 在 1 拍后交回，最后一宏正常取得 75 拍。旧成功批的第二拍已发出非零运动。已批准的历史测量保留，独立重启的失败也按实记录。

## 本批 M1 原生对照

| 引擎 | 工况 | 结局 | 耗时 s | 原生毫秒 | 最小净空 mm | P5 真距 mm |
|---|---|---|---:|---:|---:|---:|
| gazebo | nominal | timeout | 135.000 | 135000 | 140.904 | 46.502 |
| gazebo | friction | timeout | 135.000 | 135000 | 118.250 | 40.484 |
| gazebo | steer | timeout | 135.000 | 135000 | 85.774 | 48.534 |
| gazebo | extreme | timeout | 135.000 | 135000 | 78.214 | 29.579 |
| mujoco | nominal | timeout | 135.000 | 135000 | 118.004 | 47.237 |
| mujoco | friction | timeout | 135.000 | 135000 | 116.590 | 28.935 |
| mujoco | steer | timeout | 135.000 | 135000 | 949.185 | 4848.122 |
| mujoco | extreme | timeout | 135.000 | 135000 | 150.615 | 56.850 |

每场以完整路线、驻留、车轮回正与交权作为完赛依据。碰撞／落翼以及真实 P1、P5 误差由独立物理裁判计分。 最新八场重新逐毫秒寻找真实 P5 位姿和四轮低速均合格的连续 500 ms 窗口。Gazebo 四场均出现过，且留有 1.020 s 交权时间。四场 MuJoCo 均未出现。物理窗口仅供事后判断，线上策略只使用公开观测。[本批逐场驻留统计](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/p5-dwell-opportunities.KZzXzs30/regression.0l_dsgk_.json)

## B2 与 P5 证据

B2 标称两场均到原定 135 s。MuJoCo 首次合格校正在 133.92 s，余下 1.08 s 少于 0.50 s 驻留加 1.02 s 交权。Gazebo 在 P5 的 1° 航向边界来回选直行与摆舵。修复后同输入切换数从 59 降到 5，原停稳锁与转速条件继续生效。仅应用此修复的 M1 对照从超时改善为 119.44 s 完赛，P5 真距 3.904 mm、最低净空 107.643 mm。[B2 双端原生诊断](b2_nominal_timeout.md) [P5 修复配对试次](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-terminal-line.9YZHXYjp/REPORT.md)

六个历史 P5 窗均有 22 个轮速反馈时刻可由归档逻辑证明满足上界，其余每场四个时刻缺少原始四轮读数，共 24 组，列为「历史归档不可判定（非 V2 缺陷）」。新日志记录完整时戳、四个轮速、运行身份及连续性。[32 项证明、反例和六案原件](invariants_report.md)

在 `4181057` 的 7 场超时中，有 5 场从未同时达到连续 500 ms 的真实 P5 位姿与低轮速。另两场 Gazebo 标称、极端虽有可交权的物理窗口，车载观测未给出足够的绝对定位。上游 A1 横移补上与 A5 相同的障碍前视后，原先三场动量触发的安全停车消失，整场完赛仍不足。[每个毫秒和四轮反馈的复算](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/p5-dwell-opportunities.KZzXzs30/REPORT.md) [旧锚误差审计](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/p5-local-anchor-4181057/REPORT.md)

## 独立候选的诊断结果

本批控制器的 30 项原不变量保留。新增 K5 验证冻结 H16 横移速度的方向还原，A8 给出 P5 直行保持条件的 8 mm 横差界。现有 32 项逐项结论，14 项有前提的解析或 SMT 证明，18 项有反例。单独运行不变量回归为 48/48 通过。[逐条证明、反例与复现入口](invariants_report.md)

| 独立试验 | 结果 | 对放行的含义 |
|---|---|---|
| 动态车轮对正预留 | MuJoCo 标称、低摩擦、极端的 P5 真距分别从 47.237、28.935、56.850 mm 缩至 8.878、11.02、15.85 mm。四场仍超时 | 位置接近不足以完成驻留、定位和交权。[五场配对](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-wheel-reserve.AXgOrPuR/REPORT.md) |
| 坡面里程计 | 同一正式种子的慢舵终点从距 P5 4.848 m 缩至 0.158 m，四场仍超时。标称留出 126.64 s 完成 | 该候选未合入。[独立原始回执](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/slope-odometry.gaHVFxWJ/REPORT.md) |
| P5 运动补偿配准 | 四个 Gazebo 正式场共 535 份公开扫描。26 个四帧窗口均缺少两个参照同时支持的修正。补偿后相对高度 RMS 为 0.229 mm | 水平位置歧义仍存在。极端场一次估计修正将绝对误差从 16.316 mm 增至 54.036 mm。[盲测报告](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/p5-acquisition-registration.NmrEkhzL/REPORT.md) |
| P3 在车载地图上的可达性 | 当前历史有八条可认证的安全侧退。76.4 s 当时的地图中，112 个中间点到 33 个终点的 3,696 段均受阻 | 结论仅对当时已有的公开观测成立，新视角需实际执行后重验。[原始射束与连续端点界](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-slit-path/REPORT.md) |

在预登记的独立试验中，主动换视角后车辆实移 773.729 mm，两处原危险格获得新的实测支承回波。86.700 s 时，既有监护为回到 P3 中心的 838.168 mm 路径签发 70 mm 全程净空。车辆在 93.200 s 通过 P3，125.040 s 通过 P4，随后超时。独立留出的净空从 72.463 降至 56.058 mm，P5 真距从 42.986 增至 55.250 mm。候选 0/2 完赛。[原生试次与完整路径证据](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/active-observation-4181057.0qvs5j60/REPORT.md)

独立的逐束雷达模型在 48 份同姿态 Gazebo 点云上，将 P3／P5 的共同射束绝对测距误差 P95 由 406.6／393.1 mm 降至 16.2／16.0 mm。该模型叠加在同一 `4181057` 上后，MuJoCo 慢舵在 61.80 s 通过 P3，末端真距由 4,848.122 mm 降至 53.765 mm。四工况仍为 0/4 完赛，原能在 128.24 s 完赛的独立标称留出也超时。两种候选均保留在独立目录。[配对表与复现命令](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-exact-rays/README.md)

另一项仅用 P1 标签有效时的重复激光深度边界作绝对参照。四场在距 P5 不超过 300 mm 处留存的 81 份停稳扫描均缺少五对一致的边界匹配。另一次在返程更早位置得到的五点解，拟合离散度为零，实际误差却由 58.945 mm 增至 148.989 mm。该估计不用于交权。[公开盲拟合与独立评分](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/p5-scan-edges.jYsfRLPE/REPORT.md)

组合逐束雷达与按实测轮角预留后，MuJoCo 正式 0/4、独立留出 0/1，均跑满 135 s。留出 P5 真距为 14.843 mm，26 次绝对定位尝试均弃权。全场仍满足 70 mm 优选净空。[原版、逐束、联合共 15 场对照](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-exact-wheel-4181057.sbvtiima/REPORT.md)

另采集整条航路的 10 Hz 公开点云，尝试将返程与 P1 锚定的出程子图配准。放开中心距检索限制后，Gazebo 正式场和独立留出各有一条回环通过原配准检查。留出的末帧位置误差由 29.502 降至 26.745 mm，而同刻原车载导航为 18.941 mm，P5 段 RMS 从 46.061 增至 48.462 mm。两条已接受回环的相对平移误差分别为 64.888 和 49.383 mm。[完整点云、冻结预测与独立留出](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/full-route-slam.9jym1x8O/p5-overlap/REPORT.md)

P5 的主动观察另按现有 50 mm 监护和限速复算。152 个历史停稳侧位起步请求均可在 0.08 m/s 下逐拍审查，部分标称场还有往返时间。检查 100 mm 定位区内 729 个带横移的历史视角组合后，两批标称均无单帧绝对解，极端工况的三个单帧解都增大了真实定位误差。停稳组合也未得到可带回终点的绝对位置。这个结论仅覆盖已有观测。[公开组合与独立盲评](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/p5-side-view-feasibility/oblique-heldout-score.json)

## 归档 M1 路线基线

| 工况 | 完赛 | 全尝试 IQM s | 最小净空 mm | P5 真距范围 mm |
|---|---:|---:|---:|---:|
| nominal | 7/8 | 104.37 | 44.785 | 9.542–36.096 |
| friction | 7/8 | 98.87 | 52.272 | 6.448–133.904 |
| steer | 6/8 | 111.545 | 49.054 | 4.317–42.713 |
| extreme | 7/8 | 99.985 | 54.122 | 8.767–44.096 |

## 一键复现

在 WSL `WingModeRL-22.04` 运行。新批次各自归档，失败返回非零。

```bash
cd ~/wing_mujoco_ws
export PATH="$HOME/.local/wing-sim/bin:$PATH"
make regression
make invariants
make smoke-four
make smoke-b2
make acceptance RUN="$HOME/wing_mujoco_runs/v2-fast-minimal-verified/regression.0l_dsgk_"
```

阶段三已批准在同配额下用完整 PPO 更新周期的 200 局代表切片外推旧 2,850 局，再用归档交叉核对。纯向量化与含 285 局原生微调的端到端需分别实测。阶段二至四的训练与快速包络基准命令待对应实现和门禁。
