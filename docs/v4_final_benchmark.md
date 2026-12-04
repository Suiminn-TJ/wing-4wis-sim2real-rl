# V4 机翼多模态最终验收

| 策略 | 完赛 | 净空 | 横向 | 位姿 | 效率 | 执行质量 | 实时性 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mode-1-Only | 67 | 100 | 85 | 27 | 0 | 100 | 100 |
| Mode-1-Shuffle | 82 | 25 | 19 | 29 | 38 | 95 | 14 |
| Mode-2-Only | 86 | 92 | 100 | 72 | 65 | 48 | 100 |
| B2 | 99 | 95 | 100 | 100 | 98 | 33 | 99 |
| Mode-1-Direct | 73 | 100 | 88 | 31 | 0 | 52 | 100 |
| B3 | 100 | 82 | 39 | 98 | 100 | 2 | 97 |
| B4 | 100 | 84 | 98 | 98 | 100 | 36 | 0 |
| V4-RL (PPO) | 100 | 97 | 60 | 98 | 97 | 36 | 78 |

W1–W5 的各指标按优劣方向在 8 策略内归一化到 0–100，再在维度内等权平均。并列指标给相同分。效率以封顶耗时计分，揉库次数和里程另列。有效换模次数用于解释策略行为，实时性评分采用同平台策略决策延迟。显著性推断使用下文的原始效应量。

## 验收结论

共 1440 次配对原生尝试，其中 W1–W5 1200 次。最小物理净空 52.93 mm，碰撞 0 次、落翼 0 次、监护触停 2 次。50 mm 和 1 ms 安全门槛通过。

V4-RL 在 W1–W5 完赛 360/360，常规行驶段有效换模 1556 次。W4 72/72，W5 72/72。

旧版 W4 为 24/72、W5 为 58/72。复现时，旧策略在 W4 横移剩余约 4–5 cm 时选择 Mode 1，随后纵向指令反复过零。新版按当前公开路段掩码，并在延迟队列出队时拦截失效的运动；训练增加非终局停滞代价，并提高 W4、W5 采样频次。[前版证据](v4_wing_multimode_report.md)

| 维度代表指标 | V4-RL (PPO) | 显著领先 | 区间跨零或触零 | 显著落后 |
| --- | ---: | --- | --- | --- |
| 完赛 · Finish rate | 100 % | Mode-1-Only、Mode-1-Shuffle、Mode-2-Only、Mode-1-Direct | B2、B3、B4 | — |
| 净空 · Minimum clearance | 69 mm | Mode-1-Shuffle | Mode-1-Only、Mode-2-Only、B2、Mode-1-Direct、B3、B4 | — |
| 横向 · Cross-track RMS | 24 mm | Mode-1-Only、Mode-1-Shuffle、Mode-1-Direct、B3 | — | Mode-2-Only、B2、B4 |
| 位姿 · Heading RMS | 0.857 deg | Mode-1-Only、Mode-1-Shuffle、Mode-1-Direct、B3、B4 | — | Mode-2-Only、B2 |
| 效率 · Capped time IQM | 24.3 s | Mode-1-Only、Mode-1-Shuffle、Mode-2-Only、Mode-1-Direct | — | B2、B3、B4 |
| 执行质量 · Steering tracking excess | 1.13 s | B2、B3 | B4 | Mode-1-Only、Mode-1-Shuffle、Mode-2-Only、Mode-1-Direct |
| 实时性 · Decision P95 | 4.53 ms | Mode-1-Shuffle、B4 | — | Mode-1-Only、Mode-2-Only、B2、Mode-1-Direct、B3 |

W3 窄走廊居中修复后完赛 72/72，居中修复前为 59/72。原场景 94106（标称，拟合种子 41002）的终段解耦角为 0°，车辆距目标约 0.82 m 时带横向偏差进入窄通道，前视安全包络持续否决正常转向的前进指令。执行侧在符合几何条件的直行窄终段先用 Mode 5 横向居中并对准航向，再放行纵向运动。69 mm 前视包络和 50 mm 独立物理门槛沿用原值，三个 PPO 模型沿用已导出的权重。

区间跨零表示这批配对样本未识别出差异。各项均为探索性 95% 配对区间。

## 原机翼任务 D

| 策略 | 完赛 | 封顶 IQM (s) | 最低物理净空 (mm) |
| --- | ---: | ---: | ---: |
| Mode-1-Only | 0/24 | 135.00 | 2161.36 |
| Mode-1-Shuffle | 0/24 | 135.00 | 2161.36 |
| Mode-2-Only | 4/24 | 135.00 | 63.10 |
| B2 | 12/24 | 96.40 | 60.73 |
| Mode-1-Direct | 0/24 | 135.00 | 2161.36 |
| B3 | 12/24 | 100.90 | 69.65 |
| B4 | 12/24 | 100.00 | 64.63 |
| V4-RL (PPO) | 35/72 | 102.68 | 53.59 |

D 使用原生倾斜机翼、P1/P5 交权裁判及原始 1 ms 监护。策略选项通过同一原路线执行器映射。D 单独成层，以保留原路线的传感和交权约束。V4-RL 有 32 次提前交权和 5 次超时。提前交权表示原裁判在交权时未同时确认 P1、终点真实位姿驻留和执行器回中。

## 图表与协议

![图 1 七维能力与耗时–净空帕累托前沿](../artifacts/v4-final-figures/fig1_radar_pareto.png)
图 1 七维能力与耗时–净空帕累托前沿 · [矢量 PDF](../artifacts/v4-final-figures/fig1_radar_pareto.pdf)

![图 2 四项主要指标的配对效应与 95% 区间](../artifacts/v4-final-figures/fig2_forest_ci.png)
图 2 四项主要指标的配对效应与 95% 区间 · [矢量 PDF](../artifacts/v4-final-figures/fig2_forest_ci.pdf)

![图 3 各策略在 W1–W5 和四种物理条件下的完赛率与封顶耗时](../artifacts/v4-final-figures/fig3_task_condition_heatmap.png)
图 3 各策略在 W1–W5 和四种物理条件下的完赛率与封顶耗时 · [矢量 PDF](../artifacts/v4-final-figures/fig3_task_condition_heatmap.pdf)

![图 4 跟踪、终点位置误差与安全净空分布](../artifacts/v4-final-figures/fig4_accuracy_safety_distributions.png)
图 4 跟踪、终点位置误差与安全净空分布 · [矢量 PDF](../artifacts/v4-final-figures/fig4_accuracy_safety_distributions.pdf)

![图 5 舵角跟踪、换模质量与机动效率](../artifacts/v4-final-figures/fig5_actuator_health_maneuvers.png)
图 5 舵角跟踪、换模质量与机动效率 · [矢量 PDF](../artifacts/v4-final-figures/fig5_actuator_health_maneuvers.pdf)

![图 6 W4 和 W5 同场轨迹与 W4 同步时序](../artifacts/v4-final-figures/fig6_hero_trajectory_timeline.png)
图 6 W4 和 W5 同场轨迹与 W4 同步时序 · [矢量 PDF](../artifacts/v4-final-figures/fig6_hero_trajectory_timeline.pdf)

- 图 6 W4 同场轨迹 · 种子 94101，extreme，拟合种子 41001。Mode-1-Shuffle timeout，127.46 s、24 次换向。V4-RL (PPO) success，39.64 s、0 次换向。
- 图 6 W5 同场轨迹 · 种子 94101，nominal，拟合种子 41001。Mode-1-Shuffle success，25.46 s、4 次换向。V4-RL (PPO) success，12.58 s、0 次换向。

- 同一场景、种子和扰动内配对，基线与三个独立拟合种子共享场景。10,000 次 bootstrap 在工况×物理扰动内重采样场景种子，并共享拟合种子抽样。差值使用 PPO 减基线。
- 封顶 IQM 对未完赛按 135 s 计值。成功 IQM 的分母为各方法完赛样本。终点误差包含未完赛的真实停止点。横向与航向 P95 先按单次记录的时间加权计算，再按配对试验汇总。
- 确认的 5↔3 往返在同一路段 1.8 s 内发生、净航向变化小于 5° 且路线推进量小于 70 mm 时，计作无效换模。舵角跳变使用冻结 SDK 同拍原始分配结果，超差时长使用原始关节坐标中实测值与下发参考之差。
- 延迟在同一 WSL 主机的并行原生评测进程内测量，先计算单次试验的 P50/P95，再求跨试验均值。决策时间包括特征组装、决策和本周期调用的揉库规划与跟踪。ONNX 列只统计实际推理调用。
- W1–W5 的正常转向命令采用 0.46 m 最小规划半径。D 保留原生动作接口。固定策略遇到无可用运动选项时零速保持。
- 图 6 的解耦折线在原地旋转路段留空，因为该路段没有平移切线。背景色对应 V4-RL 的实际确认模态。

使用同一 MuJoCo 环境复现训练与评测。D 路线的独立核验复用仓库的 V2 测试依赖。

~~~bash
python -m wing_mj.v4.train "$TRAIN" --demo-episodes-per-level 55 --wave-episodes 25 --alignment-episodes 15
python -m wing_mj.v4.final_eval "$TRAIN" "$BASE" --methods Mode-1-Only Mode-1-Shuffle Mode-2-Only B2 Mode-1-Direct B3 B4
python -m wing_mj.v4.final_eval "$TRAIN" "$PPO" --methods "V4-RL (PPO)"
python -m wing_mj.v4.final_report "$BASE" "$TRAIN" "$VERIFICATION" --ppo-raw "$PPO"
~~~

V2 82/82、V3 8/8、V4 20 项通过，发布版 SDK SHA-256 40/40。 V2 由冻结源码的 75 项正式回归凭据与本次重跑的 7 项补充回归组成，验收时核对了 V2 相关源码和归档 SHA。

同一冻结 V2 Gazebo 标称路线本次额外复跑的结果依次为 保护触停（最低净空 52.96 mm）、保护触停（最低净空 52.93 mm）、完赛（最低净空 70.83 mm）。这些复跑单独记录，V2 的 82 项口径采用上文的正式凭据和补充回归。

| 训练种子 | Torch–ONNX 动作一致 | 最大概率绝对误差 | 模型 |
| ---: | ---: | ---: | --- |
| 41001 | 2211/2211 | 3.87e-07 | [ONNX](../artifacts/v4-final-benchmark/actor-41001.onnx) |
| 41002 | 2208/2208 | 2.38e-07 | [ONNX](../artifacts/v4-final-benchmark/actor-41002.onnx) |
| 41003 | 2229/2229 | 1.79e-07 | [ONNX](../artifacts/v4-final-benchmark/actor-41003.onnx) |

[逐次实测](../artifacts/v4-final-benchmark/episodes.csv) · [场景×工况](../artifacts/v4-final-benchmark/cohorts.csv) · [指标区间](../artifacts/v4-final-benchmark/estimates.csv) · [配对效应与置信区间](../artifacts/v4-final-benchmark/paired-effects.csv) · [逐次确认换模](../artifacts/v4-final-benchmark/switch-events.jsonl) · [回归与 SDK](../artifacts/v4-final-benchmark/verification.json) · [训练与留出隔离](../artifacts/v4-final-benchmark/split-audit.json) · [评测协议](../artifacts/v4-final-benchmark/protocol.json) · [文件散列](../artifacts/v4-final-benchmark/sha256.csv)
