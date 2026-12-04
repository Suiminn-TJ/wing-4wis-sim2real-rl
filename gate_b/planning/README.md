# B3、B4 与 M1

`load_policy(model_json)` 返回有状态的部署实例。每回合先调用 `reset()`，每个事件边界再调用 `act(actor, mask)`。输入为经环境固定物理量程缩放的 100 个公开 float32 和 7 个布尔值。B3 的迟滞跨决策保留。B4 与 M1 在每次真实事件处重新规划。供 BC 和 DAgger 使用的 `load_expert(model_json)` 仅接受三步 B4，并返回同签名的决策函数。

### 物理采集

从仓库根目录用 wing-rl 的 Python 运行。每个分配到的 slot 单独启动一个命令，`I` 取 0、1 或 2。物理资源由外部调度器分配。

```bash
python -B -m gate_b.planning.collect --kind b4 --out "$RUN/calibration" --slots 3 --slot "$I"
python -B -m gate_b.planning.fit b4 --data "$RUN/calibration" --out "$RUN/planning-models"

python -B -m gate_b.planning.collect --kind m1 --seed "$S" --expert "$RUN/planning-models/b4/model.json" --out "$RUN/m1-data/$S" --slots 3 --slot "$I"
python -B -m gate_b.planning.fit m1 --seed "$S" --expert "$RUN/planning-models/b4/model.json" --data "$RUN/m1-data/$S" --out "$RUN/m1-models/$S"
```

B4 的 12 个开发回合使用 −30° 原始入口，种子从 381001 到 381012。回合编号 3、7、11 用于验证。两种初始舵角布局在训练和验证集中均有覆盖。M1 每个训练种子采 250 个完整回合，用 B4 教师与合法探索访问状态。主法及去残差共用同一批数据、划分和网络文件，验证集取该种子的固定排列末 63 个完整回合。标定最多均匀抽取每回合 1,024 个事件，M1 上限为 192 个事件，均保留末个真实转移。时间模型只用未终结的事件。价值 TD 保留终止样本并将其自举置零。

### 从物理工作进程接入

采集器通过 `make_env(slot, angle=-30, training=False, run_root=...)` 取得环境。每步保存动作前的 `obs["actor"]`、`action_masks()`、实际执行动作以及 `info["tau_s"]`。M1 另存真实环境训练奖励及同拍已返回的 PBRS 项。每个 `episodes/NNNN.npz` 含 N×100 的 `actor`、N×7 的 `mask`，以及 N 个 `action`、`tau`、`done`，最后独立保存 100 维 `last_actor`。第一个到倒数第二个转移的下一观测分别取下一行 `actor`。只有完整业务终局能封存。独立审计通过物理代号、真实时长、轮胎认证散列及同一世界的终局收据关联原始证据。评分器的位姿、净空和接触数据不进入拟合特征。

外部工作进程可复用 `collect.physical_episode(env, out, path, attempt, identity, teacher)`。初始身份按 `specification` 和命令行循环构造，包含方法、种子、回合号、−30°、布局、教师和放行记录摘要。每次尝试使用单独的空目录。逐步过渡写入 `transitions.bin`，完整终局落盘后通过 `seal` 核验原生终局并发布 NPZ。中断后以相同参数重启即可恢复收全的终局。已存在的回合会用原身份、物理认证和数组边界核验。物理终局已存在但公开数据缺损时，程序在 `attempts.jsonl` 保留业务终局并报错，审计人员可以区分正式完成和样本缺损。

### 航点交接和势函数

每次搜索锁定本拍公开的当前目标与下一点。普通航点进入 30 mm 捕获圈时结束本次预演，两者始终使用同一坐标槽。B4 以秒计的叶代价预先纳入下一段，所有候选共用同一个后续终点。P1 之前未发布后段航点，P1 进入捕获区时在交接边界截停预演。

M1 的模型内奖励使用这一局部固定目标势函数。对应的叶价值取 V0 减局部势，两项在折现求和中抵消，初始势只给所有候选增加共同常数。P1 后续价值取训练集真实 P1 交接后公开观测的 V0 均值，并在该交接只计一次 +15。无训练交接样本时由交接前叶价值承担预期奖励。P5 自动退出及硬时限都使用零终态势与零自举。

### 白盒与拟合口径

B4 两档均使用宽度 3 的束搜索。M1 枚举两层允许动作，以公开状态的 SMDP 价值网络给叶节点估值。轮目标使用真实 SDK 分配器。白盒区分同模式、已停稳快速换模、运动中停稳再换模，以及 P5 自动停车回正。两种支点候选都调用原生选角，预测采用所需舵角准备时间较大的一种。真实动作再次使用当前板端掩码。距障扇区为零表示缺乏可确认范围。模型使用公开速度限幅估算后继状态，实际板端保护仍可让该动作提前结束。

B4 时间标签是完整实测事件。各项系数存在相关性，`timing.json` 给出可辨识设计秩、非零特征数、动作样本覆盖和分组误差。正常退出的独立 Mode-Switch & Handover FSM 实测先验及高角度受保护中止记录另列。M1 的 TD(0) 从真实奖励中扣除环境同拍的 PBRS，仅回归无势基准价值 V0。自举按 `0.99**tau` 折现。残差预测器输入本拍舵轮状态、动态历史和动作。两个网络部署时只需 NumPy。各模型 `model.json` 锁定公开部署源码、负载文件和所需原生二进制。B3、B4、B4-2 分别位于 `b3/`、`b4/`、`b4-depth2/`。M1 两档位于 `m1/`、`m1-no-residual/`。

```bash
python -B -m gate_b.planning.checks --manifest "$RUN/planning-models/b4/model.json"
```

该命令校验上游单位换算、四轮 ±100° 浮点边界、三步进场预测、掩码和终局重启。使用 `--probe NEW_DIR` 可为隔离测试生成带 `probe=true` 标记的合成模型。
