# V2 四阶段验收记录

本次使用已发布、源验证选出的 M1（训练种子 386761）。两引擎使用同一套权重、七维动作掩码、场景种子 4832991 和 135 s 时限。真实部署进程收到 100 维公开观测。

实测提交 `4181057b40eb0444e609dfb4d4540587cb73a310`，证据目录 `/home/wingrl/wing_mujoco_runs/v2-fast-minimal-verified/regression.o0ducgsc`。
登记回执 8/8。源码指纹一致，原生证据哈希已核对。

| 目标 | 归档基线 | 本批实测 |
|---|---|---|
| 黄金回归和不变量 | 483 拍，RMS ≤15.50 mm，末差 ≤3.50 mm | 阶段一未通过。登记 60 项，实跑 60 项，53 项通过、7 项失败、0 项跳过。M1 完赛 1/8 |
| 维护 LOC | 重构前初估 24,091 行，正式分母待按用途复核 | 阶段二未启动，尚无验收降幅 |
| 训练 | 2,850 局，1,585,238 次有效决策，313,004.1 仿真秒，累计 51.7762 个工作进程小时 | 阶段三未启动。200 局切片、2,565 局向量化、285 局原生 3D、同质量收敛及端到端耗时均待实测 |
| 路线速度 | 原 M1 的逐工况全尝试 IQM 见下表 | 阶段四未启动。M1 耗时倍率、冻结与快速包络的物理下界均待实测或计算 |

归档共同轨迹 483 拍，RMS 15.041624499935788 mm，末差 2.884157218785815 mm。

本批共同轨迹 483 拍，RMS 15.059196852347043 mm，末差 2.8952043485122396 mm。
gazebo 实测 H16 快切、运动换模、退出交权分别为 20、300、1020 ms。
mujoco 实测 H16 快切、运动换模、退出交权分别为 20、300、1020 ms。

原案 P5 轮速证据完整覆盖 0/6 场。
由原交权及传输时标证明达标 132 拍，原始四轮实测覆盖 0 拍，仍缺 24 个原始时刻。
缺件结论为「历史归档不可判定（非 V2 缺陷）」，按裁定独立列报。

全程 H16 四轮实测完成 8/8 场复核，共 53,854 组带源时戳读数。

## M1 同源码八场烟测

| 引擎 | 工况 | 结局 | 耗时 s | 原生毫秒 | 最小净空 mm | P5 真距 mm |
|---|---|---|---:|---:|---:|---:|
| gazebo | nominal | timeout | 135.000 | 135000 | 146.777 | 46.717 |
| gazebo | friction | success | 132.080 | 132080 | 96.859 | 46.923 |
| gazebo | steer | timeout | 135.000 | 135000 | 229.856 | 58.132 |
| gazebo | extreme | timeout | 135.000 | 135000 | 58.830 | 23.954 |
| mujoco | nominal | timeout | 135.000 | 135000 | 118.004 | 47.237 |
| mujoco | friction | timeout | 135.000 | 135000 | 116.590 | 28.935 |
| mujoco | steer | timeout | 135.000 | 135000 | 949.185 | 4848.122 |
| mujoco | extreme | timeout | 135.000 | 135000 | 150.615 | 56.850 |

零原生接触事件且最低净空 ≥50 mm 为 8/8，≥70 mm 为 7/8。按冻结柱体和翼缘评分复核 1,077,080 个原生毫秒，零碰撞、零落翼，1,074,935 帧四轮同时支承。场末真距小于 50 mm 的超时场仍计失败，完整的 P5 驻留、车轮回正和 H16 交权均属于完赛条件。

## 本轮裁定和实车边界

- 归档基线 `2909484`、`f5b9239` 和发布版 SDK 已按原指纹核对。黄金门限改为 15.50 / 3.50 mm。此前获批的 483 拍原值为 15.067218665671371 / 2.870603083460577 mm。本批也独立形成了完整同宏配对。前一候选 `875aafc` 的独立 Gazebo 重启仅有 7 个共同拍，该次计失败。[前批回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.axkpsfb8/acceptance.md)
- 六个 P5 原案正式列为「历史归档不可判定（非 V2 缺陷）」。V2 同时校验新回合从首次控制周期至终局的原始四轮转速、源时戳、运行身份及缺拍。篡换代次、重复一拍、缺拍和缺轮可分别复现。[不变量清单和原始六案](invariants_report.md)
- B2 标称双端均跑满原定时限。MuJoCo 首次满足公开捕获条件过晚，最后校正是有效的。Gazebo 则在 1° 航向阈值附近反复切换直行与摆舵。`4bf41ba` 只在已有直线解且剩余横差仍能收进原 8 mm 位置圈时继续直行。同输入直行切换数由 59 降到 5。独立 M1 标称种子从超时变为 119.44 s 完赛，P5 真距 3.904 mm，最低净空 107.643 mm。该数字属于只应用 P5 修复的配对试次。[B2 原因、四轮回放和负例](b2_nominal_timeout.md) [M1 四种子配对](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-terminal-line.9YZHXYjp/REPORT.md)
- `4181057` 使 M1 的 A1 横移与 A5 共享公开障碍前视，用冻结 Mode 2 的有符号速度和舵向执行获准绕行。原 A1 三场在实测动量触及障碍或低回波时触发安全停止，本批三场均到达 P5 附近，但只有表列场次完成完整交权。公开硬线、独立 1 ms 考场及 SDK 的 200 ms 停稳判定继续生效。

## 独立候选的诊断结果

本批控制器的 30 项原不变量保留。新增 K5 验证冻结 H16 横移速度的方向还原，A8 给出 P5 直行保持条件的 8 mm 横差界。现有 32 项逐项结论，14 项有前提的解析或 SMT 证明，18 项有反例。单独运行不变量回归为 48/48 通过。[逐条证明、反例与复现入口](invariants_report.md)

| 独立试验 | 结果 | 对放行的含义 |
|---|---|---|
| 动态车轮对正预留 | MuJoCo 标称、低摩擦、极端的 P5 真距分别从 47.237、28.935、56.850 mm 缩至 8.878、11.02、15.85 mm。四场仍超时 | 位置接近不足以完成驻留、定位和交权。[五场配对](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-wheel-reserve.AXgOrPuR/REPORT.md) |
| 坡面里程计 | 同一正式种子的慢舵终点从距 P5 4.848 m 缩至 0.158 m，四场仍超时。标称留出 126.64 s 完成 | 该候选未合入。[独立原始回执](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/slope-odometry.gaHVFxWJ/REPORT.md) |
| P5 运动补偿配准 | 四个 Gazebo 正式场共 535 份公开扫描。26 个四帧窗口均缺少两个参照同时支持的修正。补偿后相对高度 RMS 为 0.229 mm | 水平位置歧义仍存在。极端场一次估计修正将绝对误差从 16.316 mm 增至 54.036 mm。[盲测报告](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/p5-acquisition-registration.NmrEkhzL/REPORT.md) |
| P3 在车载地图上的可达性 | 当前历史有八条可认证的安全侧退。76.4 s 当时的地图中，112 个中间点到 33 个终点的 3,696 段均受阻 | 结论仅对当时已有的公开观测成立，新视角需实际执行后重验。[原始射束与连续端点界](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/m1-slit-path/REPORT.md) |

## 归档 M1 路线基线

| 工况 | 完赛 | 全尝试 IQM s | 最小净空 mm | P5 真距范围 mm |
|---|---:|---:|---:|---:|
| nominal | 7/8 | 104.37 | 44.785 | 9.542–36.096 |
| friction | 7/8 | 98.87 | 52.272 | 6.448–133.904 |
| steer | 6/8 | 111.545 | 49.054 | 4.317–42.713 |
| extreme | 7/8 | 99.985 | 54.122 | 8.767–44.096 |

## 未通过的测试

- `test_four_condition_full_route[mujoco-nominal]`
- `test_four_condition_full_route[mujoco-friction]`
- `test_four_condition_full_route[mujoco-steer]`
- `test_four_condition_full_route[mujoco-extreme]`
- `test_four_condition_full_route[gazebo-nominal]`
- `test_four_condition_full_route[gazebo-steer]`
- `test_four_condition_full_route[gazebo-extreme]`

归档 M1 与本批采用不同试次，路线提速倍率留待阶段四同场配对。不变量逐条判定及复现命令见仓库 `docs/invariants_report.md`。


## 复现

在 WSL `WingModeRL-22.04` 中执行。一键回归为每一批新建目录，场次失败时返回非零状态。

```bash
cd ~/wing_mujoco_ws
export PATH="$HOME/.local/wing-sim/bin:$PATH"
make regression
make smoke-four
make smoke-b2
make invariants
make acceptance RUN="$HOME/wing_mujoco_runs/v2-fast-minimal-verified/regression.o0ducgsc"
```

`make smoke-four` 运行冻结 M1 的两引擎四工况。`make smoke-b2` 单独复测 B2。回执列出各次公开决策、原生轨迹、实测轮速、最低净空和首个失败断言。历史开发版有一次净空 46.207 mm，随后独立考场的真实故障注入在 52.923 mm 截停。归档 176 场中有 27 场低于 50 mm。[历批统计及黄金试验](golden_regression.md)

维护 LOC 的 24,091 行为重构前初估。阶段二目标为正式分母的 ≤45%，最终 ≤50%。阶段三批准使用同配额 200 局切片外推旧管线 2,850 局墙钟，分别报告纯向量化与含 285 局原生微调的端到端倍率。训练和快速包络对照入口将在相应阶段实测后列出。
