# V2 不变量核验

对象为 WingModeRL-22.04 中的候选仿真控制器、两个原生后端和归档 M1 的公开接口。归档基线为 `2909484220a583eaacd1f59dcf8429ec097eaf23`，Gazebo 对照为 `f5b92390c29ddd800c200f8929e4251906992ee9`。监护与控制只读取公开传感数据。本文把模型结论、实现在正常接口上的反例和原生物理观测分别记录。

本表登记 34 项命题。14 项在列出的前提内给出证明，20 项给出反例。K1–K5 对应运动学，S1–S10 对应安全与停稳，T1 对应传输，A1–A9 对应动作与终止，E1–E5 对应引擎语义，V1–V4 对应 M1 价值与时长。

## 适用域与证据

控制周期 20 ms，单向附加延迟 0、20、40、60、80 ms，已注册物理剂量覆盖 μ=0.30 至 1.00、带载舵速 25 至 50 RPM。数值网络只对表列的两组签名权重及已校验的公开输入成立。真实车辆、未建模的地形与未知轮胎参数不在本次仿真证明域中。解析与 SMT 证明均在下表写明前提。可用 `make invariants` 从实际加载的库、归档数据和源码重算。单独运行 `python -m tests.v2_proofs` 输出各公式与两个模型的界。

| 编号 | 结论与前提 | 证明、反例与复现位置 |
|---|---|---|
| K1 已证明 | 运动学分配成功返回的四个绝对舵角各在车轮配置区间内，配置区间包含于 ±100°。支点线速度为零时保持该轮角与零转速。 | `vendor/chassis_sdk/src/kinematics.cpp` 中 `allocate_motion` 先检查范围，仅从范围内选角，返回前再调用 `validate_steering_path`。轮速符号与半周角共同反向，轮缘矢量不变。`test_four_wheel_allocator` 调用真实 C++ 分配器检验。 |
| K2 已证明 | 车体刚性运动从任一参考点换算到轮心与经车体原点换算等价。 | `tests/v2_proofs.py` 的 `body.reference-offset`。对两个坐标分量直接展开，所有实数平面 twist 均成立。 |
| K3 反例 | 原始最近解选角可瞬时翻号。前向速度从 +1e−8 变为 −1e−8 m/s，横向速度 0.12 m/s，四轮初始角为零时，原始解相差接近 180°。 | `test_raw_branch_cut_is_not_an_actuated_reference`。此处是等价运动学解的分支切换。控制约束作用于真实下发参考。归档全场原始／下发／实测峰值为 182.62°／6.00°／6.04°。 |
| K4 已证明 | 停稳插值的一拍位移不超过该拍角速度限额，且不越过初始角与目标角构成的合法区间。运动中的制动比例保持轮速符号，单拍减量不超过制动增量。 | `steer.stationary`、`traction.brake` 为实数转移的 UNSAT。移动时新候选由 `bounded` 逐轮核验，制动保持旧轮角。C++ 另处理浮点越步舍入，物理关节反馈独立记录。 |
| K5 已证明 | 对在冻结 H16 最大线速内的车体平移 (vx,vy)，Mode 2 与 Mode 5 的正、反向绕行请求还原到同一平移，无附加偏航。 | `gate_b.plant.encode_body_velocity` 用 atan2 选择舵向，超过半周合法区间的方向加 π 并翻转标量速度，两个负号抵消。零向量走零速分支。对 Mode 2 减速仅缩放速度，保持方向摇杆。`test_public_detour_translation_preserves_selected_mode_and_direction` 在真实 H16 映射上验证四象限、纯侧移与零速。 |
| S1 反例，已修复 | 重复一条 80 ms 的静止反馈，旧的共享仿真控制器在第 11 次调用时产生正向牵引。此前未经过 200 ms 的新物理样本。 | `tests/test_interlock_native.cpp`。修复 `ChassisSimControl::update`，相同采样时刻停止推进，间断或不合格反馈重新起算；新鲜连续样本恢复合法运动。修复前日志为 `interlock-before.log`。该调用反例不能单独归因于归档物理支承率下降。 |
| S2 已证明 | 停稳放行要求连续新物理样本、四轮均不超过 0.5 RPM，并满足 200 ms 的停稳间隔。 | `standstill.fresh-dwell-ms` 证明整数毫秒转移的必要条件；控制器采用纳秒量级的数值比较容差。归纳基为 reset 清空起点。离开停稳态或缺拍清空连续区间；重复时刻不推进。原生 `test_interlock_native.cpp` 在 25 RPM 舵速、先 80 ms 有残余轮速再漏一拍的输入上检查无牵引摆轮。原生 `release_interlock.cpp` 验证制动、故障、陈旧票据和交权。 |
| S3 反例，已修复 | MuJoCo 反馈适配器原先固定上报零故障位。静止车辆单个右前舵角为 101° 时，已发零牵引的停稳确认可能被错误放行；单个非首轮的 NaN 转速也可能被 Python 的 max 忽略。 | `test_mujoco_fault_mask_blocks_unhealthy_release` 用真实 LocalWire 并注入一个错误读数，核对 Gazebo 所用的八个故障位及停稳反馈。修于 `wing_mj/h16_bridge.py`。非有限数在上层 Session 另有拒收，故障位缺失则在本层已可复现。 |
| S4 已证明（条件域） | 在每个 1 ms 原生步，若车体投影盒的四对对应角点位移各 ≤3 mm，则任一凸组合点的位移也 ≤3 mm。因此两个盒的 Hausdorff 距离 ≤3 mm，到固定柱体或翼缘的净空单步降幅 ≤3 mm。在此域中，以 53 mm 中止可以守住 50 mm。 | 证明取对应凸组合后应用三角不等式。`gate_b/exam_geometry.h` 与 `gate_b/exam_stop.py`。首个 46.20712 mm 反例的实测四角单步最大位移 0.254 mm，1 ms 考场在 52.97043 mm 截停，比历史首次越线提前 99 ms。原生两引擎每个 1 ms 另验角点速度域。该 3 mm 是资格前提，不能外推为任意故障状态的无条件物理上界。 |
| S5 反例 | 一个未观测网格可与两种地形补全相容，分别允许通过和导致车体在制动段跨越安全线。 | `tests/v2_braking.py::test_one_blind_cell_has_two_clearance_outcomes` 使用同一组公开运动与观测。该点初始间隙约 62.9 mm，制动后约 48.2 mm。实车公开监护采用已观测证据与注册限速，逐毫秒真值考场独立裁决。 |
| S6 反例，已修复 | 已在 P5 驻留并满足位置要求，仍可能在 H16 回正时超过 0.5 RPM。MuJoCo 412 的终点真距为 1.783 mm，回正中单轮达到 0.544217 RPM，冻结 H16 撤销控制。 | `tests/v2_exit_alignment.py` 从实际采集的公开扫描重跑。修复位于 `gate_b/onboard_pose.py` 与 `gate_b/planning/model.py`。平移原语在公开终点邻域先对正后驻留，原 H16 与轮速门槛照常生效。独立开发试次成功交权，2.40 s，真距 3.523 mm、最低净空 719.743 mm。 |
| S7 反例，已修复 | 上一版原生停止票据只检查首尾时差。仅在 t=1.000 和 1.200 s 收到四轮静止、零牵引且健康反馈，旧票据便可放行下一 owner。MuJoCo 在中间 200 个真实物理步不出反馈，也给出相同错误确认。 | `tests/test_interlock_native.cpp` 与 `test_stop_ticket_needs_contiguous_native_receipts`。修复 `gate_interlock.hpp`、`gate_profile.hpp`、`wing_mj/h16_bridge.py`。缺一拍重建起点，补足十个连续 20 ms 间隔才允许交权。Z3 `ticket.consecutive-stop-receipts` 核验保留起点的归纳步骤。两个原生入口的修复前失败和修复后通过记录位于 `diagnostics/wire-gap.cuPutZHr`。 |
| S8 反例，已修复 | 轮子已经测出静止但仍有非零牵引参考时，此前的静止历史可能被用来批准换向。最小输入为 200 ms 正向 2.5 RPM、220 ms 首次写零、240 ms 反向请求，全程四轮测量均为零。旧控制器在 240 ms 即送出 −2.5 RPM；按冻结 SDK 的先写零再测量顺序，首个合格反馈为 240 ms，最早可在 440 ms 放行。 | `ChassisSimControl::update` 在非零牵引参考降至全零时清除先前起点。`tests/test_interlock_native.cpp` 同时验证 420 ms 前仍为零，以及 440 ms 真正恢复反牵引。冻结发行源码 `5d324254` 的 `src/chassis.cpp` 和 `src/chassis_runtime.cpp` 分别记录静止确认及零写事件。两引擎既有同源指令 966 拍回执上单独启用此修复，逐拍参考没有改变。独立试验证据为 `golden/fresh-time.OiagJAOM`。 |
| S9 反例，已修复 | Gazebo 的失控票据立即请求四舵四驱零速度。旧 MuJoCo 桥在 25 RPM 带载摆舵时接收同一类票据，四轮牵引归零，但位置保持环仍允许 2.617994 rad/s 的舵速；角度因惯性改变后会主动回摆。 | `test_control_loss_commands_zero_servo_velocity` 通过实际 `LocalWire.sendall` 发出票据并截取传给原生解算器的速限。修复 `wing_mj/h16_bridge.py`、`wing_mj/physics.py`；故障当拍和下一拍的四舵四驱都请求零速度，保留有限制动扭矩和真实惯性。`diagnostics/fault-actuation.BQkPs2bo` 保存修复前失败及同初态物理诊断。 |
| S10 反例，已修复 | 入口只有勘测先验支承、朝前无传感覆盖时，旧制动监护把低速请求用于核验实际动量。一个真实 SectorMap 接受的后向回波已足以复现：请求向前 0.04 m/s，实测向前 0.12 m/s，或实测向前 0.04 m/s 并以 0.18 rad/s 转动。两种情况下旧监护都继续发出请求。 | `tests/v2_braking.py::test_entry_prior_checks_actual_momentum_before_issuing_a_capped_request` 使用发布 H16 单位换算。修复 `gate_b/motion_guard.py::braking_sweep`，只有入口先验时，实测运动和请求均须落在 0.08 m/s、0.12 rad/s 限额内；等于上限的健康输入仍被接受。有传感支承的其他分支独立核验。原始红绿日志在 `diagnostics/entry-momentum.l7GZDRQM`。 |
| T1 已证明 | 同代次 FIFO 包按原顺序送达，提前、暂停或代次复位均不能提前交付旧包。 | `gate_b/transport_delay.py` 任意时刻仅弹出队首满足 `source_ns+delay_ns<=now_ns` 的元素；入队严格递增、reset 创建空队列、代次不符即拒绝。`delay.fifo` 与双链 Hypothesis 测试。 |
| A1 已证明 | 每个完成 reset 的非终止状态至少有一个合法动作。非终止时若前六项均不可行则开 A6；A6 存在本身不保证前进。 | `gate_b/actions.py::progress_mask` 及 `tests/v2_terminal.py::test_mask_totality_and_terminal_exclusion`。归档 176 场 58,651 个实际决策请求也未见空掩码或执行禁用项。 |
| A2 反例，已修复 | 旧环境在终止后仍返回非空动作掩码；固定模式禁用策略掩码时，回退也可能选中物理禁用项。 | `test_fixed_no_mask_and_terminal_reset`。修复 `gate_b/env.py`。终止态返回全假；非终止回退只在物理许可集中选取；reset 开始新代次。 |
| A3 反例 | P1 公开驻留通过不能无条件推出真距 ≤30 mm。旧 B4 标称 1617404133 公开距 28.746 mm 时继续驻留，原生窗最大 30.676 mm。 | `test_p1_public_hold_does_not_stop_in_outer_capture_band`。候选公开捕获半径收为 23 mm；若同步估计误差 ≤7 mm，则三角不等式推出真距 ≤30 mm。7 mm 是证明的前提，尚不能从这个单场推断整个运行域满足此前提。 |
| A4 反例，传感可观测性反例/边界 | P5 的标签不可见。公开里程计进入 8 mm 捕获区并停稳，独立物理评分仍可能超过 50 mm。 | `test_p5_public_capture_is_not_a_truth_certificate` 重放真实场次；已核验一处终态真距在 105 至 108 mm。历史定位实验中，独立 MuJoCo 207 的相同初始偏置下，仅用里程计时真距 53.390 mm，启用公开锚图后成功交权、真距 6.355 mm；Gazebo 208 的对应消融为 54.894 mm 与 26.392 mm。多候选竞争时保持弃权；独立 Gazebo 无偏置样例在 30 s 窗内超时。6 场归档缺少延迟轮速尾段，重跑另列新轨迹，不能回填旧证据。 |
| A5 反例，已修复 | 公开 P1 距离 28.746 mm、航向误差零、标签新鲜，旧候选规划模型仍把新控制器的持续进场预测成驻留。 | `test_candidate_planner_matches_outer_p1_capture_boundary`。预测监护配置的 Plant 与候选规划器共用 23 mm 捕获判据，23–30 mm 外环继续进场。归档直达配置用 30 mm 的公开捕获条件和独立的 30 mm 真值判定。签名的旧 actor 用其原始源码重放。 |
| A6 反例 | 给定已知 P1 失格、P5 驻留几何合格及最终提前报到标志，原评分记录不足以唯一恢复 80 ms 延迟尾段的 P5 轮速判定。 | `test_delayed_native_rpm_tail_cannot_be_inferred_from_release_flag` 校验六个原生文件的 SHA-256 与字段。将未记录峰值分别取 0 和 0.501 RPM，SMT 在相同已知评分布尔量下得到两个 SAT 见证。新采候选运行保留原生 20 ms 转速及 1 ms 几何；原六场均列为「历史归档不可判定（非 V2 缺陷）」。 |
| A7 已证明 | 对冻结交权门槛，如果每 20 ms 的 H16 反馈在同一代次严格延迟 d 拍、无缺拍，且交权须连续 26 拍四轮 ≤0.5 RPM，则交权前 26 个原生控制时刻中最早的 26−d 个也满足轮速红线（0 ≤ d ≤ 25）。六个原案 d=4，逐案覆盖 22 拍。 | 设交权时刻为第 k 拍。公开判据使用的原生拍集合为 [k−25−d,k−d]，与待验证窗 [k−25,k] 的交集为 [k−25,k−d]。冻结行程、交权和观测的时间轴由 `tests/v2_historical_rpm.py::delayed_prefix` 核验；`test_delayed_prefix_rejects_wrong_clock_identity_and_handover` 覆盖身份、传输和交权错误。下文逐案列出余下四拍。 |
| A8 已证明（公开平面几何） | 在已选直线的本拍，将公开终点残差投影到登记航向后的横向绝对分量不超过 8 mm。 | 横向分量的绝对值 ≤ abs(dx sin e) + abs(dy)。获取时 abs(dx)≤0.22 m、abs(dy)≤0.004 m、abs(e)≤1°，有 abs(sin e)≤π/180<0.018；保持时直接检验两项之和≤0.008 m。`tests/v2_proofs.py` 的 `dock.run-in-lateral-budget` 验证否定式 UNSAT。`test_dock_line_acquisition_and_release` 验证正反向进入与退出。该式约束当前观测，P5 真距及驻留继续独立计分。 |
| E1 已证明 | 对相同姿态和时序输入，两评分接口按米、弧度和纳秒表达同一组水平坐标；20 个原生 1 ms 步构成 1 个控制拍。 | 从 pose 的位置/欧拉角分量和 `rad/s=RPM×2π/60` 逐项代入接口。`test_sensor_world_body_frames` 检查旋转，`test_native_step_score_is_equivalent` 给两原生评分适配器喂入同一物理窗。`test_gazebo_mujoco_dose_units_and_full_steer` 对真实 MuJoCo 原生步、Gazebo URDF 四轮参数与归档带载读数检验单位。两个引擎的接触轨迹另行实跑，接口等价不推出动力学轨迹相等。 |
| E2 反例 | 各切向力分别受 μFn 限制的 ODE 方形可行域与原 MuJoCo 各向同性圆锥不等价。归一化反例为 (1,1) 和 (1.25,0)。 | `tests/v2_wheel_force.py` 的两个 UNSAT 核验分别排除圆盘同时保留这两个判定、证实将金字塔切轴旋转 45° 且系数乘 √2 可以表达同一方形。开发模型改善了两组轮速 RMSE；首牵引时刻和开发切向力仍超出对齐目标，未上线。 |
| E3 反例 | 相同种子和同一采集时标的公开 IMU 样本，在 20 ms 决策边界前后抵达可改变积分航向。 | `tests/golden_timing_probe.py` 在归档源码上将同一条 4.117 s 的 IMU 样本分别在 4.121 s 决策前后送达，积分值为 1.2×10⁻⁵ rad 和零。`test_archived_sensor_delivery_changes_a_control_decision` 自动复现。固定滞后窗口和实物摇杆量化均经过独立双端复测，仍未达到黄金门槛。 |
| E4 反例 | 相同数值 H16 指令、SDK 包和前期四轮支承不能推出相同的被动轮速或第一次允许牵引的拍号。 | `tests/golden_wire_probe.py --independent --wheel-meter` 在同一个 90° 带载摆舵初态观察到第 10 拍 Gazebo 右后轮 15.019 RPM、MuJoCo 各轮低于 0.002 RPM。冻结物理的额外开发／留出台架和改进接触模型详见 `docs/golden_regression.md`。 |
| V1 已证明 | 归档两个 M1 的原始价值头绝对值上界分别为 142、151，时间残差上界为 286、268 s。 | `tests/v2_proofs.py::network_bounds`。对每个已签名 FP32 仿射层用绝对权重传播区间，ReLU 不增大绝对值；每层最多 100 项，按 1.001 倍和绝对下溢余量向外包络。输入上界 1.000002 涵盖公开接口校验容差。实际叶价值另含 20 倍缩放及几何势函数。 |
| V2 已证明 | 残差裁剪后的非终止预测时长为正且不超过剩余时长。实际引擎每次成功推进至少消耗一个物理控制拍，任务硬截止给出有限的决策次数。 | `m1.clamped-duration`、`episode.deadline-rank`。保持仿真时钟推进时，135 s 内最多 6,750 个 20 ms 决策。此命题允许有限次无效切换及超时。 |
| V3 反例，已修复 | 在一个实际可达的切换边界，旧 M1 模型在新动作仍处于强制停稳窗时给它记入 20.049 mm 位移。该误差会进入候选动作排序。 | `tests/v2_m1.py::test_no_translation_inside_compulsory_halt`。权重 591832，固定源验证回合 00006，第 4508 号决策，合法候选 A5 的 0.22 s 窗。修复 `gate_b/planning/model.py::project`，新动作只在交权可完成后贡献运动。冻结 M1 同一输入仍通过原哈希源码和隔离 actor 复现原动作。此反例证明预测错误，未声称该拍实际选择了 A5。 |
| V4 已证明 | M1 几何叶势函数在公开状态域有界。两坐标分量各至多 8Q m，两个路标之差的向量范数至多 16√2 Q m，航向误差绝对值至多 π。 | 取 Q=1.000002。由 `PublicHorizon.remaining_m/phi`，势函数绝对值 ≤24√2 Q/0.22+π/0.30 <166；结合 V1，两个签名模型的叶价值绝对值分别 ≤3,006、3,186。 |

## 有限样本搜索与门禁

`python -m tests.v2_m1_audit` 验证原始决策记录的 SHA-256，再搜索全部 32 场 M1。8,839 个决策中，285 个位于公开 P5 半米邻域；最长两动作交替为 A5 → A6 → A5，同一段公开距离从 399 mm 减至 232 mm。全局最优性不能从这些样本推出。

在上述 285 个公开 P5 输入上，两套签名 actor 逐个复现了原始首选动作。只把移动换模平移分支的后继预测改为 V3 的停稳模型，重新评分后首选动作改变 0/285。V3 的 20.049 mm 反例已经复现；在这批输入中没有观察到首选动作反转。原始回合、输入筛选和逐次计算脚本保存在 `diagnostics/m1-ranking.rRzfIcdc`。

针对 43 场提前报到的逐例分类为仅 P1 18 场、仅 P5 18 场、两者均失败 1 场、确定 P1 失败且 P5 证据不足 6 场。证明脚本返回 UNSAT、反例测试通过，分别表示给定模型中的定理成立、缺陷或修复可以重现。六份历史缺件单列为「历史归档不可判定（非 V2 缺陷）」。V2 阶段放行另行核验实时同宏 483 拍的 RMS ≤15.50 mm、末差 ≤3.50 mm，以及四个工况的完赛、零碰撞、零落翼和 50 mm 净空。

完整 43 条分类和独立几何窗见 `evidence/sim2sim/fast/early-finish-audit.csv`。`.venv/bin/python -m wing_mj.fast_early --out "$(mktemp -d)"` 从已签名原生归档复算。发布版 `vendor/h16/chassis_tools/h16/control.py` 的运动换模路径先 HALT，收到操作完成和停稳反馈、摇杆回中才更新模式。停稳快切另要求流空闲、四个驱动无故障及新鲜反馈。`test_released_h16_feedback_and_stop_service` 在原 ROS IDL 上运行原 Python H16，验证旧票据、重复反馈、重置与故障设备。

## 原始轮速补证

`make regression` 在 `original-delayed-rpm.json` 中逐案记录六个原始驻留窗的 `archive_status`。缺少其余四拍轮速时列为「历史归档不可判定（非 V2 缺陷）」，该结果允许继续验收。补齐四拍且均在限内可确认历史轮速合格；任一已核验的超限原始读数即可确认历史轮速失格。后两项均归入历史判定。若原件摘要、代次、位姿或延迟前缀矛盾，或同拍原件读数冲突，测试立即报错。[历史原件校验](../tests/v2_historical_rpm.py) [专项回归入口](../tests/test_golden_regression.py)

归档原生插件按积分区间开始时刻记载 WorldUpdateEnd，每个 H16 反馈时刻对应提前 1 ms 标记的同一个已完成物理步。原始 ScorerTape 包含四轮实测转速和六维位姿，程序按受试场次、种子、代次、采集时刻及六维姿态与原始签名 CSV 核对。完整的 26 拍原件可还原精确峰值。对六个延迟场，签名的交权和 FIFO 回执另证明了 22 拍的轮速上界，提供末四拍的原始读数即可补齐判定。已保留转速的归档成功场作为正对照。若另有原始 ScorerTape，可用 `WING_V2_ORIGINAL_TELEMETRY` 指向按原试次相对目录存放的副本。每个缺失文件及历史原生指纹都写入本批 `original-delayed-rpm.json`。独立重跑的同种子数据只记为新试次。

归档 `2909484` 的调度器仅为 −30° 平行布局的标称、低摩擦及 B2/B4/M1/M2 打开逐拍记录。六个原案均为极端组合、对角布局、种子 1617404133。逐案对读原始采集调用、已签名的 `sim2sim.json` 和磁盘内容，176 个封账场中 12 个写出了逐拍控制记录，六个原案的采集开关均为关闭。它们的宏动作日志在各自 26 个目标时刻分别命中零份轮速。核验原生轨迹哈希时保留了六场全部身份与文件路径。可在工作区运行下列命令复核采集器选择和原件。

```bash
base="$HOME/wing_mujoco_runs/v2-fast-minimal-verified"
.venv/bin/python "$base/diagnostics/original-recorder.mOhjelgu/verify.py"
git show 2909484:wing_mj/fast_campaign.py | sed -n '95,99p;139,144p'
git show 2909484:gate_b/plant.py | sed -n '109,111p;511,514p;605,607p'
```

## 停稳反例的原生物理后果

在 μ=0.30、25 RPM 舵机的真实 MuJoCo 翼面上，经过 80 ms 的反馈 FIFO，在同一个物理瞬间向控制器提交 12 次同一个静止样本，仅将末次参考发往执行器，然后恢复每拍一次的正常更新。归档原生库在第 11 份副本开始给直行牵引，第 12 份达到 5 RPM。候选库保持零牵引。改为横移请求时，旧库在这一瞬间将原始近零参考推进到 8.594°，候选保持原角。横移后 1,000 个原生毫秒中，归档／候选的四轮支承分别为 990／1,000 步，任意连续 100 ms 内的最少四轮支承为 94／100 步。直行两端均为 1,000／1,000。四场均无碰撞，最低净空 2.56 m。两次独立运行得到相同汇总。这是共享控制器入口处的故障注入，归档竞赛现场是否发生过相同重复调用仍取决于原始收发记录。

在仓库目录执行以下命令可重跑该物理反例，程序创建新的证据目录。

```bash
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 .venv/bin/python -B "$HOME/wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/interlock-plant.gCot8LDv/compare.py"
```

## 低摩擦工况的短段预刹证书（历史预测监护配置）

独立候选 `2589607` 在 70 mm 优选路径全部不通时，验证 0.30 s 的直接通路和最长 1 s 的新请求。两段均需可观测、通过 50 mm 净空要求、没有障碍、落差和遮挡。指令同时限制到平移 10 mm/s、偏航 0.025 rad/s 和原指令幅值的 25%，随后使用实测动量单独检查能否停稳。13 项定向用例可在对应提交运行 `python -m pytest -q tests/v2_public_creep.py`。

预登记的四个原工况及四对新种子试验中，完赛从 3/8 升到 4/8，唯一新增完赛为原种子 MuJoCo 低摩擦，135 s 超时变为 132.34 s 完赛。共 539 个采用该方案的控制拍都保存公开路径证书、制动结论和实际送达期间的原生位姿。两个新种子的 Gazebo 仍均超时：净空分别从 166.740 降至 156.182 mm、152.964 降至 124.354 mm。第一对实际使用新规则 0 拍，第二对使用 329 拍。16 次试验都保持零碰撞和至少 91.709 mm 净空。带记录的程序与独立产品补丁在原低摩擦场的 132,340 个原生步逐位相同。逐场结果位于证据根 `diagnostics/narrow-fcb-comparison.json`。

完整候选批 `regression.0_wz0fk4` 的 Gazebo 慢舵场使用了 108 拍短段通行。首次执行后实体净空 145.679 mm，末次执行后 119.639 mm。5.924 s 后，公开监护处于 `unknown_hull`，1 ms 考场在任务 76.104 s、实体净空 52.993 mm 时中止。后续原生帧为零。这些证据确定了指令的实际顺序，单次非确定性 Gazebo 对照无法证明触停的唯一原因。

## 20 ms 停稳读数与原生步的差别

S2 与 S8 约束控制器实际收到的四轮采样。在 Gazebo 开发台架的同一真实回合，首次牵引前 200 ms 的 11 组公开轮速最大为 0.204282 RPM。两组反馈之间，右后轮在相对第 1,172 ms 的原生值为 −7.481689 RPM；201 个毫秒中有 18 帧至少一轮超过 0.5 RPM。独立 MuJoCo 留出回合在第 200 和 220 ms 之间，右前轮第 201 ms 达 +3.439529 RPM；其 11 组公开采样最大 0.158371 RPM，原生 60 帧至少一轮超过 0.5 RPM。每个峰与两侧公开采样均来自同一回合；数据不足以断言真实车辆有同样的瞬时轮动。逐轮原生证据的离线复现命令如下。

```bash
base="$HOME/wing_mujoco_runs/v2-fast-minimal-verified"
PYTHONPATH="$PWD" .venv/bin/python -B "$base/golden/fresh-time.OiagJAOM/native200.py"
```

## 入口先验与实测动量

仅在入口有勘测先验、前向制动扫掠没有新传感见证的分支，原本用计划速度代替了对实测速度的限额检查。原生 MuJoCo 从静止正常起步后，仅向公开处理器传送每个真实扫描的一个后向回波。2.140 s 时，取自 3,388 个回波的一束形成前方壳体见证 0 格，50 个轮胎支承格全来自先验，实测车速 0.080006484 m/s，原版仍继续发出限内请求。验证的 76 拍中出现了 14 次纯先验下的越限放行。1,520 个原生步均四轮支承，零碰撞，最低原生净空 2.60517 m。四个完整传感入口的 789、491、554、554 拍与上一批正式 MuJoCo 的位姿、四轮转速和接触逐项一致，原路线中没有触发此分支。它是稀疏传感故障下的可达反例。[原生反例与全传感对照脚本](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/entry-momentum-5e46037/entry_probe.py)

相同的原生故障注入在 `465e4df` 的 2.140 s 触发安全停止，当拍送达执行器，2.420 s 完成停稳。1,240 个原生步全部四轮支承、零接触，最小净空 2.63964 m。四场旧 Gazebo 档案分别有 70、59、88、69 拍同时满足实测平移超限和请求限内，但当时只保存了请求的 0.30 s 预审，未保存实测动量扫掠中是否存在传感见证。由这些帧不能断言实际走过纯先验放行分支。[同输入修复后原生回执](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/entry-momentum-5e46037/one_beam-nominal-fixed.px9l77s3/check.json) [Gazebo 原件复核](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/entry-momentum-5e46037/gazebo-original-screen.json)

### 六个历史 P5 窗的可观测量

冻结 `2909484` 在连续 500 ms 的公开四轮反馈均 ≤0.5 RPM 后才请求交权。六个原案均有签名的交权源时刻和定长 80 ms 观测链。设交权源时刻为 T，驻留判定使用 T−500 至 T 每 20 ms 的反馈，实际测量源时刻为 T−580 至 T−80。它与须验证的原生驻留窗交叠在 T−500 至 T−80，共 22 拍。每场剩余的原始编码器时刻为 T−60、T−40、T−20 和 T。已证明的前缀只给出轮速上界，没有给出其逐拍数值。

原生 1 ms 记录的 `travel_*` 是悬架行程，六个实际编译模型都没有该悬架关节。501 个驻留毫秒均四轮支承；记录的法向合力及最大穿透量不能确定轮轴角速度。用另一场有编码器的低摩擦 B2 盲验：在四轮接触的第 46.901 s，给重构器提供实际舵角和六维车体位姿，按无滑滚动推得 0.21843 RPM，实测 4.85975 RPM。该帧发生在运动段，仅用于检验由车体运动推断轮速的通用规则。六个 P5 原案的剩余帧按批准口径归于「历史归档不可判定（非 V2 缺陷）」。[原件字段与盲测复算](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/original-physical-observability/audit.py) [逐案结果](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/original-physical-observability/report.json)

下表为同一场景种子 1617404133 的六个原试次。时刻使用各自 Gazebo 仿真时钟，同一行需要四轮原始转速。

| 方法 | 训练种子 | 缺失的四个原生 H16 反馈时刻（s） |
|---|---:|---|
| B3 | — | 98.381、98.401、98.421、98.441 |
| B5 | 386761 | 124.461、124.481、124.501、124.521 |
| B5 | 591832 | 122.421、122.441、122.461、122.481 |
| M1 | 591832 | 98.601、98.621、98.641、98.661 |
| M1-no-residual | 386761 | 125.461、125.481、125.501、125.521 |
| M2 | 386761 | 100.361、100.381、100.401、100.421 |

## 可选预测监护配置的途经点扫掠与共用传感时钟

| 编号 | 结论与前提 | 反例、修复与复现 |
|---|---|---|
| A9 反例，已修复 | 当前 0.30 s 停车扫掠安全，且这一运动可进入途经点的到达盘时，1.50 s 扫掠中盘外的障碍仍会使旧绕障器另选航线。 | 固定公开请求和地图回执的最小反例见 `tests/test_invariants.py::test_transit_preview_requires_a_visible_preferred_stopping_sweep`。在真实极端场，68.960 s 的公开输出首次分岔，69.041 s 的原生姿态首次分岔。 |
| E5 反例，已修复 | ROS IMU 发布头与该条消息对应的原生连杆采集时刻可相差 1 ms。用发布头选择控制时刻的新鲜反馈会改变闭环。 | 将十个实测 IMU 分量及对应发布头与原生消息逐份配对。存在错配、重复、漏包时，黄金台架拒绝为该回合签发同步回执。`tests/test_golden_sensor_clock.py` 包含回调乱序、时标矛盾和漏包三个反例。两次独立冷启动另由 `tests/test_golden_regression.py::test_identical_actions_483_ticks` 验证。 |

`gate_b/motion_guard.py::obstacle_preview` 仅在 50 mm 原检查已授权且可见、请求的 0.30 s 终点距途经点不超过 28 mm、70 mm 近程再检查也已授权且可见时，才向绕障器传回近程证据。以上任一项失败或正在最终进场时，继续使用 1.50 s 的前视。下发前仍分别审查实测动量和请求。登记种子 4832991 的 MuJoCo 极端场由 135 s 超时变为 131.52 s 完赛，其 P5 窗口的 501 份姿态最大真距 6.328 mm，26 份四轮回执峰值 0.000527 RPM。独立留出 4833012 的同工况仍超时。[成对原生归因和反例](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/mu-causal-9f055d5/REPORT.md)

## A4 补充证据：传感可观测性反例/边界

同一公开交权规则下，以下两段实测均有连续 500 ms 的四轮低速回执。表中公开距离来自车载里程计，真距来自独立 MuJoCo 考官，峰值取驻留窗内全部 26 组四轮编码器读数。

| 场景种子 / 工况 | 公开 P5 距离（mm） | 同拍 P5 真距（mm） | 驻留轮速峰值（RPM） |
|---|---:|---:|---:|
| 4832991 / 极端 | 7.000010 | 96.711736 | 0.000258241 |
| 4833012 / 低摩 | 7.976695 | 150.420990 | 0.000192658 |

因此公开距离 ≤8 mm 且轮速连续合格仍不能推出真距 ≤50 mm。该结论只针对由现有里程计和轮速推断绝对位置，不能单凭真距超限判定交权状态机有缺陷。直达路线使用公开数据请求 H16 退出，独立考官将真距超限的交权记为提前结束。未达标试次保留在完赛率分母中。[逐场时间戳、公开姿态、真值与四轮读数](../../wing_mujoco_runs/v2-fast-minimal-verified/diagnostics/mu-causal-9f055d5/hybrid-drop/p5-8mm-real-counterexamples.json)


### 直达路线的安全判定

直达配置使用归档的公开近程避障规则。平移请求先按 0.30 s 行程检查，障碍判定使用已扣 24 mm 测量余量、栅格和路径离散余量后的 9.2 mm 阈值。该数值属于传感格网，无法单独证明实体净空。另一个可选预测监护会对实测动量和请求附加 50 mm 制动扫掠，对旁路寻找 70 mm 余量。日志记录实际启用的规则。

八场均启用独立 1 ms 原生考官，逐毫秒检查柱体和翼缘。53 mm 触停线含 3 mm 单步角点位移预算，考官介入即判试次失败。验收对所有试次复算实体净空 ≥50 mm、零碰撞和零落翼，另列 ≥70 mm 的场数。策略无法读取原生几何。两种控制配置的完赛率分别记录。


### P1 捕获与直达路线的因果对照

直达配置恢复归档公开 P1 的 30 mm 捕获规则。预测监护配置仍适用 23 mm 的公开捕获试验，以及 A3 的 7 mm 条件余量。两种配置的独立原生裁判均要求 P1 真距 ≤30 mm 和规定轮速驻留。实际动作和交权使用相同的公开捕获规则。

在同一 MuJoCo 慢舵种子 4832991 中，归档行程与第一版直达恢复在前 9.500 s 的原生物理轨迹逐点一致。仿真时钟 10.660 s 时，两者仍发出相同的公开横移请求。下一拍，归档进入 P1 停车，23 mm 版本继续执行约 24.0 mm/s 的前向指令。第一版最终在 P3 前约 44.7 mm 被同一公开支承规则重复拦停。该场后半程的差异先于 P5。归档此场用时 114.04 s，第一版于 135 s 超时。真实 P1 与 P5 在各自时刻由独立考官复核。
