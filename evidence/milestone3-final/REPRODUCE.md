# 复现实验

在 WSL 的 `/home/wingrl/wing_tournament` 及上一里程碑已验证的 `wing-sim`、`wing-rl` 环境中运行。Gazebo 的冻结世界、网格 URI、展开 SDF 和已加载共享库包含此工作区的绝对路径。原始结果目录是 `/home/wingrl/wing_tournament_runs/m3-dr-final`。以下命令将新采集写入独立目录。全程最多使用三个槽位。

```bash
cd /home/wingrl/wing_tournament
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export WING_FINAL_RUNS="$(mktemp -d "$HOME/wing-m3-reproduction.XXXXXXXX")"
rl="$HOME/.local/wing-rl/bin/python"
sim="$HOME/.local/wing-sim"
mamba="$HOME/.local/bin/micromamba"
deadline=$(($(date +%s) + 21600))
"$mamba" run -p "$sim" bash gate_m3/build_physics.sh
"$mamba" run -p "$sim" python -B -m gate_m3.lock_physics
"$rl" -B -m gate_b.final_campaign register m3
"$rl" -B -m gate_m3.commission physical --deadline-utc "$deadline"
"$rl" -B -m gate_m3.commission transport --deadline-utc "$deadline"
"$rl" -B -m gate_b.final_campaign run m3 --deadline-utc "$deadline"
"$rl" -B -m gate_b.final_campaign recover m3
"$rl" -B -m bench.m3_archive_setup --root "$WING_FINAL_RUNS/m3-dr-final" --out "$WING_FINAL_RUNS/report"
"$rl" -B -m bench.m3_physics_audit --root "$WING_FINAL_RUNS/m3-dr-final" --output "$WING_FINAL_RUNS/report"
"$rl" -B -m bench.m3_p1_timing --run "$WING_FINAL_RUNS/m3-dr-final" --out "$WING_FINAL_RUNS/report/p1-timing.json"
"$rl" -B -m bench.m3_final_report --root "$WING_FINAL_RUNS/m3-dr-final" --out "$WING_FINAL_RUNS/report"
```

物理锁验证四轮 ODE 接触与摩擦、完整原网格和实际加载的插件。六个平板实验记录质心牵引响应与四轮原生舵角步进。运输链路的开发测试分别增加 0、40、80 ms 单向延迟，独立记录命令及观测的采集与抵达时刻。部署模型、场景顺序和成对工况分配写入注册表。正式超时、提前报到、保护中止和碰撞等业务结果均保留。恢复命令仅采纳已封存的物理终局。

单独复核本轮数据时，直接在工作区运行以下命令。这些命令只读取原始模拟记录，输出到新建目录。

```bash
cd /home/wingrl/wing_tournament
root="$HOME/wing_tournament_runs/m3-dr-final"
out="$(mktemp -d "$HOME/wing-m3-audit.XXXXXXXX")"
~/.local/wing-rl/bin/python -B -m bench.m3_archive_setup --root "$root" --out "$out"
~/.local/wing-rl/bin/python -B -m bench.m3_physics_audit --root "$root" --output "$out"
~/.local/wing-rl/bin/python -B -m bench.m3_p1_timing --run "$root" --out "$out/p1-timing.json"
~/.local/wing-rl/bin/python -B -m bench.m3_final_report --root "$root" --out "$out"
```

换模次数取板端已收到的模式/支点状态转换。P5 节拍止于本机 H16 完成回正、释放控制权的物理时刻。每轮大于 0.15 rad 的超差累计时长与三种单拍机械角跳变使用本地控制拍。终局前最后一个遥测延迟窗口可能还有模式状态尚在传输。

首次物理投产检查捕获了缺少 ODE 读回的过期二进制。重新编译并验签后，最初的质心牵引夹具使干地试样发生载荷转移，窗口内四轮同时着地率为 79.17%。改用相同载荷的低位牵引后，六个档位全部达到 100%。这些预检和早期运行时签名保存在 [标定修订记录](commissioning-history.json)，完整原始文件仍在该记录所列的 WSL 目录。正式任务的参数分配、模型权重和种子清单在预检修订前后完全相同。
