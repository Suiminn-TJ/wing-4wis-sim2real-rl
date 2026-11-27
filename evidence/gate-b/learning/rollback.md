# wing-rl 依赖复核与回退

本轮锁位于 before-freeze.txt 与 after-freeze.txt。变更集仅包含 stable-baselines3、sb3-contrib、onnx 和 imitation；CPU ONNX Runtime 的 WSL 设备探测提示已保存在 runtime.json，PyTorch CUDA 已在 RTX 3050 上实算。回退须在没有活跃训练任务时执行。保存的三份原始 wheel 及其 SHA-256 位于 verified-wheels.json，可先比对后运行以下命令。

```bash
v=~/.local/wing-rl/bin/python
cache=~/.cache/wing-gate-b/rollback-de1502a
"$v" -m pip uninstall -y onnx
"$v" -m pip install --no-index --find-links "$cache" --no-deps stable-baselines3==2.2.1 sb3-contrib==2.2.1 imitation==1.0.1
"$v" -m pip check
diff evidence/gate-b/learning/before-freeze.txt <("$v" -m pip freeze --all)
```

训练入口为 `python -m gate_b.learning.run`。三槽共用 250 回合 B5 预算（50 回合搜索专家 + 4 × 50 回合 DAgger），同种子保留离线 BC。M2 读取匹配种子、路线和观测条件的 B5 actor，单种子每处理组 1,000 个分配回合。盘点训练前实际闭环样本、失败和队尾并发余量。合约测试命令为 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ~/.local/wing-rl/bin/python -B -m gate_b.learning.contracts`。contract-actor.onnx 是合约夹具上的测试导出件。

部署评估在独立网络、IPC、挂载及 PID 命名空间运行 ONNX Actor。每次 IPC 仅传入 public[100]、masks[7]，返回唯一合法动作。生产入口 `python -m gate_b.learning.evaluate <模型.zip> --seeds ... --out <新评估.json>` 默认加载同名 ONNX，以 MaskableEvalCallback 驱动 3 个真实环境槽；全真值正负控复现为 `WING_SIM_ENTRY=gate_b.learning.live_boundary ~/.local/bin/micromamba run -p ~/.local/wing-sim bash gate_a/run.sh --domain 116`。
