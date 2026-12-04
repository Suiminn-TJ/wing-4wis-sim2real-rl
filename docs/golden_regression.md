# 黄金回归的跨引擎实测

当前 483 拍门限为 **RMS ≤15.50 mm、末差 ≤3.50 mm**。用未经舍入的毫米原值作包含边界的比较。两端须在共同的 483 个原生 20 ms 控制拍逐拍使用相同宏序号和动作。每批 `trajectory-regression.json` 同时记录数值门限 `limits_mm`、全精度原值 `rms_mm` 和 `endpoint_mm` 以及供阅读的两位小数 `rounded_mm`。[测量与断言实现](../tests/golden_measurements.py) [黄金回归入口](../tests/test_golden_regression.py)

旧批 `regression.nxvtzxf1` 的 483 拍同宏实测为 15.067218665671371 / 2.870603083460577 mm，按新门限判读为 15.07 / 2.87 mm，满足数值条件。`regression.ix_6wfxo` 只形成 81 个共同拍，且宏序号发生分歧，仍不满足配对条件。两批原回执均使用当时的 15.04 / 2.88 mm 判据；当前修订的正式放行以对应提交的新鲜双引擎回执为准。

两端候选 Mode-Switch & Handover FSM 实测静止快切 20 ms / 运动换模 300 ms / 终局回正交权 1,020 ms。测量使用同向 0.5° 初态，由原始反馈时戳重算。20 ms 对应停稳快切后的第一份反馈。退出还须实测已停稳、已释放、已回正。

## 两种输入契约

归档种子 483021 的 −30° 进场使用七个相同宏动作 `5 5 5 5 0 5 5`。两端在各自公开观测上闭环计算 Mode-Switch & Handover FSM 摇杆输入。黄金测试使用直达路线的归档公开 P1 捕获条件，加载 V2 原生控制器。每次运行保存两端的 20 ms 请求、实际送达内容、真实姿态与时戳。四工况完整路线使用 V2 公开控制器。给两端逐拍送入相同数值的 Mode-Switch & Handover FSM 摇杆轨迹是另一项独立诊断。两种契约的成绩应分别报告。

| 测试 | 共同拍数 | RMS / 末差 mm | 证据子目录 |
|---|---:|---:|---|
| 归档原始配对位置独立复算 | 483 | 15.04162450 / 2.88415722 | 仓库 `evidence/sim2sim` |
| 本次修复前原生组件、原七宏 | 483 | 15.03701531 / 2.86684978 | `run.7krGuopK` |
| 候选原生组件、原公开 P1、原七宏 | 483 | 30.49462041 / 2.02415146 | `run.voyqiu5b` |
| 候选七宏与公开传感开局同步重放 | 483 | 15.08048427 / 2.88930940 | `run.3mnqkzs6` |
| 候选两端逐拍同源 Mode-Switch & Handover FSM，第一次 | 483 | 32.62694792 / 33.01712096 | `wire.yFRztGNC` |
| 候选两端逐拍同源 Mode-Switch & Handover FSM，第二次 | 483 | 16.10097415 / 14.95867781 | `paired-wire.R0aqYvyK/repeat` |

RMS 为两端各自减去起始 XY 后的逐拍欧氏距离均方根。归档共同时间窗截至 9.66 s，MuJoCo / Gazebo 各有 483 / 485 个样本。归档原始全精度 RMS 为 15.041624499935788 mm、末差为 2.884157218785815 mm，两位判定值分别为 15.04 与 2.88 mm。候选原七宏中的 483 个动作编号和序号全部相同，只有 9 拍的完整 Mode-Switch & Handover FSM 输入字典相同。时钟固定实验 `run.kqpz3rj_` 复现两次放置的 2.101 / 2.941 s 时刻，ROS 传感就绪仍晚 20 ms。该次前五宏被陈旧点云保护提前结束，只取得 156 个共同拍，按失败计入。

`factorial.gf7cQf8U` 中，MuJoCo 以同一七宏分别组合旧/新原生库与旧/新 P1。两种原生库在同一种 P1 设置下的轨迹逐点相同。两种 P1 的首次可见差异在第 457 拍，第七宏结束分别为 483 / 485 拍。这些诊断保留在同一个证据根目录，任何一次较短复现均须如实标注实际样本量。

正式批 `regression.cx1eecmo` 的全窗 RMS 为 30.48412726 mm，末差 2.00521191 mm。第 49 拍（0.980 s）瞬时位置差首次超过旧诊断线 15.04 mm；前缀 RMS 第 67 拍（1.340 s）首次超过该旧线，瞬时峰值 35.84577236 mm 出现在第 278 拍。两端共同宏请求一致 483/483 拍，原生闭环生成的完整 Mode-Switch & Handover FSM 输入一致 9/483 拍。逐引擎与其归档回放对照，MuJoCo 483 拍 XY 逐点相同，Gazebo 减去各自起点后的 RMS 差为 15.55997863 mm。低值 `run.7krGuopK` 实际加载的 Gazebo 插件／MuJoCo 运行指纹前缀为 `dbda46de`／`c11e68d1`，本批对应为 `ea2e54df`／`5f52e331`。

独立候选 `2589607` 的完整回归 `regression.0_wz0fk4` 再次获得 483 个共同宏控制拍、MuJoCo / Gazebo 各 483 / 485 个原始样本。RMS / 末差为 30.45360184 / 2.00031200 mm；按旧 15.04 mm 诊断线，瞬时差在第 49 拍首次越线，第 278 拍达峰值 35.81435376 mm。MuJoCo 仍与其归档逐点相同，Gazebo 与其归档的 RMS 差为 15.52900404 mm。三类 Mode-Switch & Handover FSM 耗时分别为 20 / 300 / 1,020 ms。本批 MuJoCo 运行指纹为 `cfa91029…`；两个工作树的 Python 编译对象记录不同文件路径，原生库的 RPATH 含不同工作树名。黄金经过的两块翼面的完整 XML、已编译 MJB、网格及数值参数逐字一致。

### 两次固定放置种子的首次分岔

`run.bjyi3b17` 和 `run.5n_fhci_` 使用同一候选原生库、同一 URDF/SDF 和种子 483021。放置回执逐字相同，两次在 4.101 s 开始。自首次放置指令 2.081 s 至 4.137 s（含）的 2057 行原生评分器记录逐字相同。MuJoCo 全部解压后的 20 ms 输入输出记录也逐字相同。两次候选七宏的 RMS / 末差分别为 30.46183204 / 2.00155863 mm、15.09856242 / 2.90472974 mm。

两份 Gazebo 就绪回执在同一 4.021 s 报告 IMU 采集时戳分别为 4.017 / 4.016 s；业务起点的 IMU 时戳分别为 4.097 / 4.101 s。同为 4.001 s 的点云均有 10319 个有效点，但最近点分别为 0.945278 / 0.931559 m。第一拍发送的 Mode-Switch & Handover FSM 均为零，真姿态、反馈轮速与舵角完全相同，仅公开航向相差 6.514×10⁻⁹ rad。第二拍三个摇杆分量分别相差 −5.315×10⁻¹²、+2.067×10⁻¹⁰、+1.659×10⁻⁹。第一个可见原生积分分歧在 4.138 s，已经在第二拍的不同输入之后；停稳标志首次分歧为第 36 拍。两份回执缺少逐个原始 IMU 采样值，无法单凭这对子运行恢复造成微小航向差的唯一消息。该诊断不把该差异归于 ODE 在同输入下的随机性。

`placement-audit.DwcmXbLy` 保存原生前缀核验和归档执行结果。独立最小反例用归档的 `SensorWindow`、`RelativeHeading`，把同一时戳 4.117 s 的同一 IMU 样本分别安排在 4.121 s 的控制决策前和决策后送达，在同一个 20 ms 间隔得到 1.2×10⁻⁵ rad 与 0。该反例说明公开观测的到达时序可单独改变控制积分。

## 独立摆舵台架

独立种子 483099 使用 −40° 工况、四轮起始 90°、120 拍 0.10 m/s 直行请求。两端逐拍的 Mode-Switch & Handover FSM 输入、实际 SDK 速度包、阶段和模式一致。第 10 拍仍为零驱动目标，Gazebo 右后轮实测 15.019 RPM，MuJoCo 四轮均低于 0.002 RPM。该拍停稳判定分岔，第 11 拍目标舵角相差约 6°。首个非零牵引目标分别为 MuJoCo 第 16 拍和 Gazebo 第 71 拍。两端在前 71 拍的 1420 个物理毫秒均四轮接触。该台架的 RMS / 末差为 80.552 / 108.782 mm。`paired-wire.R0aqYvyK/bench` 保存完整时序。

两端名义车轮半径、轮宽、舵伺服增益、舵/驱动力矩限幅与阻尼相符。MuJoCo 使用经标定的胎冠和有界摩擦驱动约束，Gazebo 使用 ODE 圆柱接触与有限力矩关节电机。冻结 Gazebo 独立平板压陷的四轮中位为 4.93461 mm。按该值计算法向时间常数后，圆柱与胎冠都通过三档牵引系数、带载转舵速度验收。独立摆舵台架上，圆柱在 120 拍内仍未牵引，胎冠在第 16 拍牵引。另在 0–20 mm 胎冠半平宽的九个几何样本上重复独立台架。10 mm 对应第 82 拍，12.5 mm 对应第 116 拍，15–20 mm 均未在 120 拍内牵引。平板压陷无法同时确定被动滚转的时序和峰值。`shape-bench.QE52pNRf` 保存原始结果、参数及复算脚本。

### 原生毫秒测量与留出验证

`native-wheel-frames.xOBjvllC` 保存两引擎、两个工况各 2400 ms × 4 轮原始记录。开发工况为平行舵角、纵向 0.10 m/s，种子 483099。预留工况为对角舵角、30° 方向 0.10 m/s，种子 483101。两次均从 −40° 路线入口开始。每个控制间隔的四轮反馈与区间末端原生轮速逐项校验，最大偏差 5.01×10⁻¹³ RPM。Gazebo 的 WorldUpdateEnd 回调报告步首时刻，业务反馈取前一毫秒已结束的步，MuJoCo 的 `d->time` 在积分后已增加。计量器按轮连杆姿态，将 ODE 内部保存的接触力和力矩旋转至世界系，然后投影至法向或轮轴。 [Gazebo 11 ODE 原始实现](https://github.com/gazebosim/gazebo-classic/blob/gazebo11/gazebo/physics/ode/ODEPhysics.cc#L407-L422)

开发第 200 ms 的右后轮，两端 Mode-Switch & Handover FSM 请求均为零驱动。Gazebo 轮速 +15.1603 RPM、法向载荷 160.423 N、切力 222.001 N、接触轴力矩 +2.34661 Nm、驱动反力矩 −1.99281 Nm，接触流有 8 个候选点。MuJoCo 分别为 −0.000219 RPM、37.975 N、37.975 N、−0.19105 Nm、+0.19079 Nm，有 2 个正载点。两端驱动限矩均为 2 Nm。ODE 切力读数为各接触点切力模之和，MuJoCo 还计入 gross-slip 分支施加的显式力。

只用开发首次 200 ms 的四轮轮速 RMSE 选择九个胎形，另用独立平板数据定法向柔度。选出 0 mm 半平宽、66.322 ms 时间常数。开发误差由 1.01995 降至 0.79581 RPM，留出由 0.95298 增至 1.70254 RPM。开发首次牵引仍在第 16 拍，Gazebo 在第 60 拍，留出分别为 43 与 87 拍。各次独立试验保存原始时序与牵引时间，观察到 Gazebo 停稳释放拍有波动。

### 切向可行域与方形力帽

取 μFn=1，ODE 默认两切轴独立限制允许 (1,1)，禁止 (5/4,0)。设圆盘半径平方为 r²，前者要求 r²≥2，后者要求 r²<25/16，两条件不可同时满足。把 MuJoCo 金字塔的切轴相对 ODE 的 `dPlaneSpace` 切轴旋转 45°，切向系数换成 √2μ，则 |x+y|+|y−x|≤2a 等价于 max(|x|,|y|)≤a。`tests/v2_wheel_force.py` 对两条结论各给出一项 Z3 UNSAT 检验。开发前 200 ms，Gazebo 699/800 个轮毫秒的切力模和超过 μFn，MuJoCo 为 2/800。留出分别为 127/800 和 0/800。MuJoCo 的 gross-slip 使用前一物理步的负载，在瞬时载荷下降时可超过本步 μFn。 [Gazebo 接触轴定义](https://github.com/gazebosim/gazebo-classic/blob/gazebo11/deps/opende/src/joints/contact.cpp#L242-L265)

`square-pad` 在独立原生 MuJoCo 求解器中实现方形约束，同一物理步求解切向与法向力，以平板 4.93461 mm 压陷标定法向时间常数 82.417 ms，实测 4.93560 mm。四轮轮速 RMSE 开发从 1.01995 降至 0.85547 RPM，留出从 0.95298 降至 0.62229 RPM。仍有三项失败。开发切向力 RMSE 从 34.085 增至 41.466 N，首次牵引仍为 16/21 拍（Gazebo 两场为 60/87 拍），三档侧向牵引四轮支承占比仅 18.18% / 12.40% / 18.18%，低于原有 95% 门槛。原法向参数下的直接替换保存在 `square` 中。该实验限于台架。候选法向载荷、动态支承与黄金轨迹门禁仍待通过。

### 冻结材料与法向支承

按 SDF 车轮 kp=4050 N/m、kd=550 N·s/m、接触层 0.1 mm、最大修正速度 0.1 m/s，以及静态皮肤默认 kp=10¹²、kd=1，得到串联法向刚度 K=4049.999984 N/m、阻尼 C=551 N·s/m。单步长 h=1 ms 时 ERP=hK/(hK+C)=0.007296640，CFM=1/(hK+C)=0.0018016395。MuJoCo 的法向力行用 R=CFM/h=1.8016395 kg⁻¹、D=1/R 和 (v排深−Jv)/h；排深仅计超过接触层的部分，并钳至 0.1 m/s。实验同时更新 island 内的 R/D 与正则化摩擦系数。独立单元试验若只改全局缓存，求解器仍会读取已复制的旧岛内柔度；该次诊断保存在 `ode-normal-v1`，不作材料识别结果。 [Gazebo 材料组合](https://github.com/gazebosim/gazebo-classic/blob/gazebo11/gazebo/physics/ode/ODEPhysics.cc#L1031-L1041) [ODE 接触层与排深](https://github.com/gazebosim/gazebo-classic/blob/gazebo11/deps/opende/src/joints/contact.cpp#L116-L149)

冻结平板左前轮中位垂向载荷约 39.076 N、最大压陷约 4.935 mm，用 F/[K(δ−0.1 mm)] 反推有效并联接触数为 2.00。原 MuJoCo 胎冠稳定后每轮有四个正载点，每点约 9.6–9.9 N。按原生质量矩阵与法向雅可比算得四点有效质量为 4.48–5.09 kg，与柔度质量 D=6.87 kg 有别。直接映射材料并保留胎冠只压 2.594 mm，未达 3 mm。换用冻结 URDF 的圆柱后，稳定时每轮两点各承担 19.735 N，左前两点有效质量 4.496 / 5.465 kg。压陷 4.97265 mm，对照 Gazebo 的 4.93461 mm。μ / RPM 五组平板（1/50、0.55/35、0.30/25、0.30/50、1/25）均通过既有牵引、舵速与四轮接触门槛。

该方案先写入 `ode-normal-cylinder/registered.json`，再测开发与留出。开发法向轮载 RMSE 从 22.625 降至 15.858 N，留出从 22.342 降至 10.758 N；轮速 RMSE 则分别从 1.01995 增至 1.04984 RPM，从 0.95298 增至 2.20301 RPM。首个牵引为 27/21 拍，与 Gazebo 的 60/87 拍有差距。该模型只通过了静态标定，未进入生产。有载动态仍须联合表示法向柔度与两个独立切向力帽。四射线金字塔的四个独立对角惩罚无法精确表示同一合力的 ODE 法向柔度，因为同一单位法向、零切力有多种射线分配，两组相反射线成对分担与四条均分所得对角二次型不同；第三项 Z3 检验给出 UNSAT。精确联合模型需要对射线合力耦合正则化，或直接求解独立法向与两条受法向限幅的切向约束。

最后固定三项条件共同验证，使用冻结圆柱、同一材料常数和旋转 45° 的方形摩擦域。四条原生接触射线均选 Rᵢ=4×CFM/h，在纯法向且四条射线均摊时保留目标柔度。开发与留出前均已登记，未读取黄金轨迹。`ode-normal-cylinder-square` 的平板压陷为 4.97265 mm。五种牵引/舵速下四轮支承率仅为 20.66%、10.74%、13.22%、13.22%、20.66%。开发 / 留出轮速 RMSE 为 0.90511 / 1.77197 RPM，法向载荷 RMSE 为 17.876 / 10.800 N。首次牵引在 16 / 32 拍，对照 Gazebo 的 60 / 87 拍，各差 44 / 55 拍。联合替换亦未通过硬门禁。

### 独立刚体接触模型的复核

`golden/axis-contacts.tbdRO6OV` 在 MuJoCo 自身的刚体惯性、运动雅可比和原生接触点上，对法向弹簧阻尼、两个独立切向力帽、四轮电机力矩联合求解。使用归档圆柱几何和材料，取得平板压陷 4.973 mm，五档牵引、舵速和支承测试全部通过。后续 `golden/axis-audit.hc5zLOkz` 的复核将已经进入自由力的 URDF 阻尼只积分一次，投影与实积分速度最大差降到 8.9×10⁻¹⁶。开发／留出首次牵引为 71／87 拍，Gazebo 各三次实测的范围为 60–71／87–98 拍。留出法向载荷误差从约 22.3 降至 5.9 N，轮速 RMSE 在三次对照中均由 0.927–0.953 上升至 1.211–1.230 RPM。4,096 次迭代下开发 120/2,400、留出 46/2,400 物理步超出预登记残差；实验模型未进入正式仿真。 [MuJoCo 接触模型](https://mujoco.readthedocs.io/en/stable/computation/index.html) [Gazebo ODE 求解器源码](https://github.com/gazebosim/gazebo-classic/blob/gazebo11/deps/opende/src/quickstep.cpp)

`golden/acquisition-window.OdYUORV6` 的八次双端消融保存了采集时标、实物摇杆离散化及组合结果。两次仅使用真实 35 字节 Mode-Switch & Handover FSM 通道包时，前 483 拍的 RMS 为 29.50287／29.49331 mm。固定时标和真实输入的组合只有 411 个共同拍。两种含实物编码的配置都实测得到 20／300／1,020 ms。归档的 483 拍有 470 拍含实物通道无法精确表示的连续幅值，正式黄金继续使用已注册的连续接口。

### 原生考场中止

冻结 ODE 评分插件与独立考试插件并行加载，在末次 WorldUpdateEnd 各自写完后，下次 WorldUpdateBegin 在物理积分前结束该试次。`native-exam.ReXNygX7/test-post` 使用声明的虚拟障碍作独立动态故障注入。初始净空 67.000 mm，连续 1,578 个原生毫秒后在 52.923244 mm 处中止。最大逐毫秒角点位移 0.100381 mm，四轮持续支承，零碰撞。两个评分 CSV 的 4,278 帧完全一致，SHA-256 均为 `1767c5d66d0d2d2eaa3f0b37e957ca7d346592fdacd5dd99dfbbe6c9f8e38d62`。文件含放置过程；业务起点后有 1,578 帧，中止后新增帧数为零。此证据检验的是考场停止机制，四工况完赛结果另行验收。

## 复现

在 WSL `WingModeRL-22.04` 的 `~/wing_mujoco_ws` 运行。候选 Gazebo 插件由当前源码外置构建，记录中保存已加载二进制的路径、SHA-256 及归档插件指纹。各脚本均新建运行目录。

```bash
cd ~/wing_mujoco_ws
make golden
PYTHONPATH="$HOME/wing_tournament" .venv/bin/python -B "$PWD/tests/golden_timing_probe.py"
base="$HOME/wing_mujoco_runs/v2-fast-minimal-verified/golden"
run=$(mktemp -d "$base/diagnosis.XXXXXXXX")
.venv/bin/python -B -m tests.golden_wire_probe --out "$run/identical-wire"
.venv/bin/python -B -m tests.golden_wire_probe --independent --wheel-meter --out "$run/development"
.venv/bin/python -B -m tests.golden_wire_probe --independent --validation --wheel-meter --out "$run/validation"
.venv/bin/python -B -m tests.wheel_identification --bench "$run" --out "$run/identification"
.venv/bin/python -B -m tests.wheel_square_probe --fit-pad --bench "$run" --out "$run/square-pad"
.venv/bin/python -B -m tests.wheel_normal_probe --urdf-cylinder --bench "$run" --out "$run/ode-normal-cylinder"
.venv/bin/python -B -m tests.wheel_normal_probe --urdf-cylinder --ode-square --bench "$run" --out "$run/ode-normal-cylinder-square"
.venv/bin/python -B -m tests.native_exam_probe --out "$run/exam-failstop"
PYTHONPATH="$HOME/wing_mujoco_runs/v2-fast-minimal-verified/test-libs:$PWD" .venv/bin/python -B -m pytest -q tests/v2_wheel_force.py
```

两项线控诊断输出各自的 `comparison.json` 和原始 `wire.json.gz`。诊断命令成功退出表示采样、输入一致性及时间网格验证完成，这些同线控诊断保留各自的全精度数值，阶段验收使用同宏闭环回归。

### 同一翼面上的接触点分布

`golden/facet-audit.dqsp4hgX` 使用 MuJoCo 本身在相同刚体质量矩阵、执行器、材料和关节配置下，把翼面的一块 flex 网格换成 540 个 CAD 三角面的独立凸棱柱。1,620 个顶点的编译几何误差最大 0.0725 µm。开发／留出接触压力中心的平面误差由 12.98／12.99 降至 2.83／5.19 mm，留出轮速 RMSE 从 1.230 降至 0.355 RPM。开发首个牵引却提前到第 27 拍，留出到第 120 拍仍无牵引。两场分别有 1.405% 和 2.896% 正载力未能归于 CAD 三角顶面。该试验模型保留在诊断目录。归档 Gazebo 只保存逐轮候选点总数与合力，未记录每个点的法向载荷。

### 纵向滞后与轮速触发时刻

将原始相对 XY 差投影到 P1 进场方向及其法向，各拍仍按原来 20 ms 时轴计分。归档纵向／横向 RMS 为 14.989／1.262 mm。独立批 `cx1eecmo`、`0_wz0fk4`、`o823iqs3`、`nwo50mmq` 的纵向 RMS 为 30.417–30.447 mm，横向为 1.453–1.502 mm。MuJoCo 在 1.400、3.900、7.760 s 越过 50、250、500 mm；归档 Gazebo 为 1.620、4.120、7.960 s，这四次 Gazebo 均为 1.840、4.340、8.200 s。投影只用于定位误差来源。[同轴投影离线脚本](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/longitudinal.GjMhXxCp/decompose.py)

归档两端的控制序号、动作和时间网格保持一致。归档 Gazebo 第 36 拍绝对轮速峰值 0.342 RPM，第 37 拍可从约 12.44° 摆到 6.44°，第 49 拍进入直行加速。四次较慢的重放在第 36 拍右后轮达到 0.961–1.486 RPM，第 48 拍再次超过 0.5 RPM（0.514–0.883 RPM），随后需重新取得停稳窗；第 60 拍才进入直行加速。第 49 至 60 拍的十一拍正好占 220 ms。这解释了这一组重放多出的一个停稳窗口。

按冻结 SDK 的有限被动摆舵条款，在独立开发／留出原生台架测试了零牵引时继续摆舵的候选实现。首次牵引和跨引擎位置误差有所改善，但其 Gazebo 开发场在许可后 20 个原生毫秒内曾达到 7.803 RPM 且有三轮同时超过 0.5 RPM。留出场的被动区间最高 12.368 RPM。八个物理试次均保持 2,400/2,400 步四轮支承、零碰撞和零落翼。这条路径未通过预登记原生门槛，实验停在独立台架。[开发与留出原始证据](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/passive-closed.WlwPa8Hz/REPORT.md)

早一批 `regression.8zorb0ov` 在第 48 拍测得右后轮 0.495193 RPM，第 49 拍恢复牵引。50、250、500 mm 三条线的原生通过时刻分别为 1.607、4.105、7.953 s，归档分别为 1.607、4.105、7.952 s。尽管这些事件几乎重合，完整 483 拍仍为 15.04979707 / 2.90723577 mm。四个慢批次扣除首个牵引事件的 220 ms 差之后，到三条线的额外时间差为 −1、−1 至 0、+11 ms。所有正式评分沿用原始时轴。[逐拍轮速和过线原件](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/first-traction.lEIYKqhN/REPORT.md)

另一项开局试验用整数纳秒判定公开扫描的新鲜度，并纳入正好 20 ms 的边界。原先按浮点秒相减，同样的 20 ms 会落到界限两侧。预登记的两次独立试验分别只取得 7 拍和 81 拍配对，均未形成七个完整相同宏动作的 483 拍轨迹。该变体未进入功能分支。[预登记条件](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/receipt-age.gYYyAtCr/registered.json)

在 `465e4df` 的正式批 `regression.ix_6wfxo` 中，MuJoCo 完成 483 拍，Gazebo 的七宏分别获得 1、1、1、1、1、1、75 拍。前六宏均以陈旧点云触发净空警报，第七宏达到时限。两端只有最初两拍的宏请求相同；共同前缀的 23.21235 / 42.49528 mm 不能算入 483 拍验收。该黄金入口关闭全线入口制动监护。

开局 4.321 s 时最新点云采于 4.221 s，早于同代里程计首个姿态，虽有 10,319 个有效点仍无法配准。上一批完整重放的开局云龄同为 100 ms，但首份可用于入口的地图在第 20 ms 出现，本批在第 120 ms 出现。正式原件保留了控制端时戳、点云状态及动作，未同时采集逐帧原生雷达时标、DDS 到达时间、同一时刻的姿态和 IMU 配对状态。仅由这两批档案不能区分采集相位与传输延迟。[Gazebo 宏与原生回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.ix_6wfxo/golden/run.tqw_qoci/gazebo-sequence/summary.json)

随后在独立域的两个新 Gazebo 进程各登记一次 320 ms 开局，逐帧匹配原生 SensorUpdated、LaserScanStamped、ROS 回调、IMU、姿态历史和控制消费。两场各有六份扫描，每份 14,080 束，均按源时间戳匹配。两场的首份可配准点云均采于任务开始的 4.101 s，在控制器第一次消费旧云之后才产生；从原生更新到 ROS 回调分别经历 2.523 和 2.288 ms 墙钟。到 4.121 s 时，两份新云均已进入缓存并被注册，只经历一拍陈旧保护。两个短探针都没有出现正式 81 拍试次的 120 ms 开局延迟，不能据此外推延长壁钟等待可修复该次失败。[预登记](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/lidar-chain.qrG11Hdj/registration.json) [两组原生采集至消费的逐帧记录](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/lidar-chain.qrG11Hdj/analysis.json)

### 认领期间的公开位姿历史

在两个预登记的完整七宏试次中，独立候选把 Mode-Switch & Handover FSM 确认同代所有权后的三帧关节与 IMU 里程计历史保留到任务开局。首场取得 483 个同宏控制拍，跨引擎 RMS / 末差为 1.39372 / 1.58074 mm。用归档源码和原生库重建的 MuJoCo 在全部 483 拍与两场候选 MuJoCo 逐字节相同。首场 Gazebo 相对自身归档的 RMS 为 15.483 mm，首 12 拍原生 Mode-Switch & Handover FSM 摇杆仅第一拍完全一致。第二场只能配对 81 拍；其任务开局 3.901 s 和第二拍 3.921 s 都只有早于认领历史的 3.810 s 旧云，下一份被消费的云采于 4.009 s。使用更早位姿会让旧云在归档本应触发陈旧保护的首拍也获得配准。该方案两次试验的宏契约与精度未同时合格，保留在独立工作树。[两次实测、逐拍差和回放方法](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/owned-history.xuzFlhRq/REPORT.md)

原试次复位回执记录的上一份云采于 3.808 s，任务 3.901 s 开始，第二拍 3.921 s 已能配准。按严格 100 ms 周期外推得到 3.908 s，原件没有保存这份云的实际源时标。两次独立原生探针在跨复位时实际测到过 193 和 195 ms 的采集间隔。检查本机 Gazebo 11.15.1 CPU RaySensor 的头文件、运行库符号和实现后，只找到设置更新周期或清零最近测量时间的接口；保留原发布者连接时，强制更新可能产生额外扫描。该方法不足以保证复现原始 10 Hz 硬件时序。[已部署实现及原始回执核查](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/native-phase-api.LljpRp7y/REPORT.md)

## 连续两次独立重启

在 `8af17f7` 的正式批次 `regression.32694y36`，一键入口分别重启 Gazebo 和 MuJoCo 两次。每次均保留 MuJoCo 的 483 拍、Gazebo 的 485 拍原件，在两端连续的 483 拍同宏上评分。两次未经舍入的 RMS 均为 **15.112600913130946 mm**，末差均为 **2.9254848955033275 mm**。Mode-Switch & Handover FSM 三类换模在两引擎均为 20、300、1020 ms。[两次冷启动、Mode-Switch & Handover FSM 和时钟反例的 JUnit](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.32694y36/golden.xml)

旧高低 RMS 分支的差异始于第二个实际控制拍。相同姿态和零指令之后，首份公开航向差约 1.48×10⁻¹⁰ rad，导致第二拍实发请求微有差别。第 36 拍右后轮实测分别约 −0.370、−1.331 RPM。0.5 RPM 停稳锁随后使首次牵引相差 11 拍。锁与同动作评分规则保持原值。[冷启动对照及首次分岔](../../wing_mujoco_runs/v2-fast-minimal-verified/golden/cold-start.jGCuR2ax/REPORT.md)

新黄金台架以暂停状态启动，在首个 Mode-Switch & Handover FSM 回执可读后确认物理时钟已经前进。200 Hz IMU 逐份匹配真实 ROS 载荷和原生采集时刻，10 Hz 激光由同一物理时钟调度。八关节反馈取已完成的控制拍；现场插件在阻塞的 Mode-Switch & Handover FSM 调用返回后才发布该拍的 ROS 反馈。依据三个真实发布端提供的 QoS 接收。每次计分区间收到 1,941 份实发 IMU、97 份扫描和 486 份已完成的八关节反馈。未收齐时测试失败，保留原件。[台架实现和逐包断言](../tests/golden_clock/audit.py)

修复中的中间正式批次 `regression.vamrl3me` 首场在 3.920 s 时只收到截至 3.880 s 的关节消息，因此没有生成可计分的轨迹；同批第二场为 15.11281799662579 / 2.926315103895053 mm。它不能算作连续两次成功。[中间批回执](../../wing_mujoco_runs/v2-fast-minimal-verified/regression.vamrl3me/acceptance.md)
