# MuJoCo 物理门禁复现

在 WSL 的独立仓库 `~/wing_mujoco_ws` 中运行。脚本使用项目的 `.venv`，静态网格来自独立仓库内的 C919 原始 STL。公开 B2 使用自己的轮式里程计、IMU 和标签观测。逐拍真值只写入评分文件。

## 从平板标定运行到全线汇总

以下 Bash 命令依次运行一个实例，新建的目录保存本次复现数据。第一个 Python 命令先做平板静置，再做三档横向拖曳和转舵、30 RPM 平板与翼面直驶、最后做湿滑与干燥翼面的转折。随后两条命令用公开 B2 分别实走 −30° 的两个开发种子。最后一个命令核对每回合身份、已加载物理源码及原始文件，合并到 `$trial/pad/mujoco-physics.json`。

```bash
set -euo pipefail
cd ~/wing_mujoco_ws
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p ~/wing_mujoco_runs
trial=$(mktemp -d ~/wing_mujoco_runs/physics-repro.XXXXXXXX)
.venv/bin/python -m wing_mj.physics_calibrate --out "$trial/pad"
.venv/bin/python -m wing_mj.env_trace B2 101 "$trial/routes"
.venv/bin/python -m wing_mj.env_trace B2 102 "$trial/routes"
.venv/bin/python -m wing_mj.physics_calibrate --attach-routes --out "$trial/pad" --routes "$trial/routes"
```

每个回合的 `B2-<seed>.csv.gz` 保存全部 20 ms 控制拍，`B2-<seed>.json` 保留分段负载支承计数与终局；`B2-<seed>-runtime.json` 保存加载的原生库、物理源码与常量。B4 教师的独立开发检查可在相同目录运行 `.venv/bin/python -m wing_mj.env_trace B4 383029 "$trial/routes"`，该结果单列。

| 复核内容 | 原始文件及统计口径 |
|---|---|
| 静态压陷 | `mujoco-static-native.npz` 保存静置末 2 s 的 2,000 帧。每轮用名义半径减轮心高度。车体高度波动取 P99−P1。 |
| 摩擦及转舵 | 三个 `mujoco-pad-*.npz` 分别对应 1.00/50、0.55/35、0.30/25 的摩擦和舵速。217.485 N 横向力持续 250 ms，2.055–2.175 s 的 121 点拟合质心侧向加速度。每轮舵速取 5–70° 区间的速率 P95。 |
| 有效滚动半径 | `independent_rolling` 中记录 1–4 s 的真实水平位移与四轮实测编码器平均转角，两者之比为 m/rad。 |
| 低摩擦转折 | `mujoco-corner-mu0.30.npz` 与干燥对照保存相同 0.18 m/s、0.30 rad/s 请求下的 1 ms 接触功、滑速与库仑力界。显式动摩擦按前一毫秒实测法向载荷限幅。 |
| 全线支承与触碰 | `routes` 中每条记录的 `full_steps/native_steps` 使用正法向反力四轮同时成立的 1 ms 物理步。触柱、底板触翼各按该 20 ms 内出现过任一真实接触的控制拍计数。 |

## 离线核对归档身份

归档使用 Gazebo 基线 `f5b92390c29ddd800c200c8929e4251906992ee9`、SDK `5d324254` 和 MuJoCo 运行模型 `c11e68d1fc1b93da936f1379e60e84ffc7190d8b9feb0c58f59ded0a1488c9f5`。以下命令只读取已归档文件，可独立核对网格、物理解算、每个回合的汇总与原始控制拍，并输出放行使用的接触统计。

```bash
cd ~/wing_mujoco_ws
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
from bench.scene.prepare import WING
from wing_mj.physics_calibrate import public_routes

root = Path("evidence/sim2sim")
d = json.loads((root / "mujoco-physics.json").read_text())
model = "c11e68d1fc1b93da936f1379e60e84ffc7190d8b9feb0c58f59ded0a1488c9f5"
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

assert digest(WING) == d["stl_sha256"]
for f in ("physics.py", "terrain.py", "physics_step.c"):
    assert digest(Path("wing_mj") / f) == d["calibration_files_sha256"][f]
assert digest(Path("wing_mj/physics_calibrate.py")) == d["route_attachment_sha256"]
rows = public_routes(root / "diagnosis" / (model[:16] + "-validated"))
assert rows == d["routes"]
for r in rows:
    assert r["model_id"] == model and r["missing_steps"] == 0 and r["finished"]
    assert r["four_contact_fraction"] >= .99 and not r["body_contact"] and not r["post_contact"]
    print(r["seed"], r["full_steps"], r["native_steps"], r["true_p5_mm"],
          r["body_contact_control_ticks"], r["post_contact_control_ticks"])
PY
```

已签物理结果中，种子 101 的四轮支承为 82,318 / 82,460 步，种子 102 为 98,722 / 98,860 步。终点真距分别为 8.373 mm 和 23.908 mm，两条路线的触柱与底板触翼计数均为零。归档中的 `calibration_files_sha256` 记载原始台架采集时的脚本和物理内核，`route_attachment_sha256` 单独记载将实测接触计数合并到该批次的脚本。复现目录的 gzip 与原始文件哈希随生成批次记录。
