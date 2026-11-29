# Gazebo 考场与复现

本目录保留从 `f5b9239` 复制的考场。Gazebo 读取 `~/wing_tournament` 中已签署的 world、STL、SDK 配置及已编译插件。每个实例从实际的 ROS 发布器回读展开模型，复核插件路径、SHA-256、轮胎参数、执行器档位和 ODE 物理步长。ROS 日志、控制记录及私有评分均写到新的运行目录。运行前进入 WSL 的独立仓。

```bash
cd ~/wing_mujoco_ws
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m wing_mj.gazebo_checks
```

## 物理与协议对照

|开发试验|实测|证据|
|---|---|---|
|名义 7 步同动作，−30° 同向 483021|9.700 s；评分器已收 9,699/9,699 个四轮接触步。末一物理步读回异步；控制序列含 485 拍 × 20 个原生接触位|[动作、位姿与耗时](gazebo-sequence.json) · [逐拍控制](gazebo-sequence-controls.jsonl.gz)|
|H16，归档的同向 0.5° 工况|停稳快切首个反馈 0.020 s；运动中切换 0.300 s；退出回正及交权 1.020 s|[普通工况](gazebo-h16.json) · [2° 保护](gazebo-h16-2deg-stress.json) · [15° 保护](gazebo-h16-15deg-stress.json)|
|P1 极端组合，−30°，B2，4832991|低摩擦 0.30、舵速 25 RPM、双链各加 80 ms。P1 驻留通过用时 10.120 s。全线 87.800 s，最终真距 10.781 mm|[测量与模型哈希](gazebo-p1-extreme.json) · [逐决策记录](gazebo-p1-extreme-proof/decisions.jsonl)|
|6 个相同 12 s 开发回合，1 / 3 个进程|每档共 72 s 业务时间，从建池、启动世界、复位直到关闭分别实耗 113.636 / 51.169 s，总 RTF 0.634× / 1.407×|[单槽](gazebo-throughput-1.json) · [三槽](gazebo-throughput-3.json)|
|B2 名义全线 101 同向 / 102 对角|110.28 / 88.02 s；P5 真距 43.29 / 5.88 mm；四轮接触 99.701% / 99.463%|[101 按段](gazebo-B2-101-odometry.json) · [102 按段](gazebo-B2-102-odometry.json) · [101 每 20 ms](gazebo-B2-101-odometry.csv.gz) · [102 每 20 ms](gazebo-B2-102-odometry.csv.gz)|

P1 公开保鲜取采集时刻到当前仿真时刻的差，固定上界为 300 ms。该值涵盖 100 ms 采样间隔、最多 100 ms 板载处理、80 ms 增量上行和 20 ms 控制拍。缺帧超窗、未来时间戳会中断驻留。P1 的距离、航向、轮速及连续 500 ms 驻留沿用既有验收器。真实极端组合证明了一个开发种子可进入巡检并完成全线。正式方法比较需要独立配对留出。

复现短对照时选择一个新的输出目录。吞吐档共用 4833110–4833115 六个开发种子和原始进场，计量时两种后端分时运行。

```bash
dest=$(mktemp -d "$HOME/wing_mujoco_runs/gazebo-replay-XXXXXX")
WING_M3_MU=1 WING_M3_STEER_RPM=50 WING_GATE_DELAY_MS=0 WING_SIM2SIM_TRACE=1 \
  .venv/bin/python -B -m wing_mj.gazebo_sequence "$dest/sequence"
WING_SIM_ENTRY=wing_mj.gazebo_h16 WING_M3_MU=1 WING_M3_STEER_RPM=50 \
  ~/.local/bin/micromamba run -p "$HOME/.local/wing-sim" bash gate_a/run.sh \
  --domain 108 --angle -30 --wheel-angle-deg .5 --out "$dest/h16"
.venv/bin/python -B -m wing_mj.gazebo_speed "$dest/speed" 1
.venv/bin/python -B -m wing_mj.gazebo_speed "$dest/speed" 3
```

## 冻结与终审

源域训练、验证结束后，发布器从每个训练种子已选定的检查点验哈希，写入 `target-release.json`。M1 的 NumPy 权重用于白盒两步展开，同一套叶价值与耗时残差另存 ONNX 和数值一致性证据。代表轨迹采用源域验证选定的初始化。调度器依注册表运行 760 个物理回合，按工况、方法、种子保留签名、原始失败与恢复记录。B5-archived 表示归档 Gazebo 模仿基线；B5 表示新训练的 MuJoCo DR 模型。

```bash
.venv/bin/python -B -m wing_mj.gazebo_release
.venv/bin/python -B -m wing_mj.gazebo_campaign --workers 3
.venv/bin/python -B -m wing_mj.gazebo_report
```

正式原始记录默认位于 `~/wing_mujoco_runs/sim2sim-01/gazebo-target`。统计与图表写入 `evidence/sim2sim/target`。每个真实 1 ms 物理步参与终局评分。代表回合另外记录 20 ms 控制拍、真实角度与参考、实际到达底盘的选项序号和 H16 阶段。回放表注明当前路径实测与同状态替代动作的模型预测，并保留替代动作的确定性选项。逐情景与逐轮分项可通过 `per-scenario.csv`、`per-scenario.json` 与 `iqm-paired-ci.csv` 核对。
