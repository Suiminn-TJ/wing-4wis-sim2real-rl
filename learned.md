# 面向机翼巡检的四舵四驱底盘换模决策与仿真验证

## 工作边界

- Windows 调试与实车目录只读。工作区位于 F 盘 WSL2 Ubuntu 的 ext4。迁移输入以逐文件 SHA-256 定位。上游 Git HEAD 无法单独还原当前工作树。
- 训练只在上层选择模式或机动。保持 SDK 运动学、连续流和 H16 的运动中换模、停稳快切、正常退出回正语义。每个 SMDP 动作记录实际仿真持续时间。停稳和回正均依赖新鲜四轮实际反馈。
- 连续速度、标定代价两步搜索和 BC 预热加掩码 RL 共享观测、延迟、限幅与终止条件。Gazebo 真值位姿、动态真值 TF 和隐藏域参数仅供评分。原车模吞吐测试可以消费真值核对运动，报告中注明用途。
- 舵速 50 RPM、平滑参数和几何取冻结 YAML。轮地摩擦、受载轮径、带载减速与通信延迟需要独立标定。每次实验记录软件版本、YAML、碰撞几何、雷达负荷、物理步长和种子。
- 构建最多两个并行编译任务，本轮基线一次只运行一个 gzserver。多实例补测须另行验收。阶段三提交验收结果，Git 工作树保留未提交和未推送状态；阶段四经审核后归档。

## 增量一验收基线与复现经验

- 2026-11-27 在 F 盘 WSL ext4 的独立工作区完成无头压测。首次 CMake 通过 Windows PATH 找到 `/mnt/f/anaconda3/Library/cmake`，混入不匹配的 Protobuf 头文件。复现时使用 `bench/build.sh` 限定的 Linux PATH 和全新构建目录，仿真与训练使用独立前缀。[首次构建记录](evidence/environment/colcon-initial-failure.txt)
- 原翼面出生姿态 `(-42,-94,4.25,0)` 在 16,600 帧里右前轮零接触。压测改用 `(-42.49,-94.54,4.255,0.4)`（米、弧度），静态预检 16,362 帧四轮同时接触。压测出生点与业务起始标记需分别标定，路线沿线仍须检查轮地接触。[原姿态](evidence/runs/wing-smoke-01/physics.txt) · [复查](evidence/runs/wing-supported-01/physics.txt)
- 原 C919 碰撞网格、ODE 1 ms 无更新率上限、CPU ray 440×32 @ 10 Hz 且实际订阅 XYZ；3 回合预热后 50 × 30 仿真秒。1,500.00 仿真秒 / 1,029.14 墙钟秒，单实例端到端 RTF **1.458×**、P10 **1.419×**、活动段 **1.483×**。8/50 回合低于 1.43×，gzserver 峰值 RSS 1.67 GiB，swap 使用为零。端到端均值低于新设的 1.5× 实操余量线。接入正式业务后需同负荷复测。[逐回合摘要](evidence/runs/wing-full-50/summary.json)
- 五个共同种子、原网格的开关对照中，每物理步活动墙钟从 114.16 增至 695.04 µs。CPU ray 启用及点云传输、订阅与处理的增量占开启时活动墙钟的 **83.6%**，计算式为 `(695.04 − 114.16) / 695.04`。这个口径包含调度，尚无单函数 CPU 采样归因。[配对数据](evidence/paired-comparison.json)
- 减面将 119,128 面降为 95,280 面，只在局部保护区内保持 405 个原始面；区外最大顶点位移 0.099969 m，约 **0.10 m**。减面体仅限性能归因，正式训练和路线/净空验收使用原碰撞网格。[几何核验](evidence/scene/geometry.json)

## 阶段四归档与校验

清理前已复核阶段三清单全部 86 项和冻结输入全部 38 项。原验收报告、通过与失败样本、环境锁、几何核验及复现实验入口均保留。`evidence/review-sha256.txt` 记录验收当时的快照，其 SHA-256 为 `a5bc262b7f21117778eefd1fa6e9360ecaa9034f5e82dff3a717f5a3286d01cb`。其中的构建插件、三个生成 world 和减面 STL 已清理，`learned.md` 与 `.gitignore` 已按归档要求更新。归档内容在仓库根目录用 `sha256sum -c evidence/archive-sha256.txt` 复核。重测按阶段三报告先生成场景，再构建；world 含工作区绝对路径，比较其字节哈希需相同根路径。

## 门禁 A 实测

- 裸仿真保持原 C919 碰撞、1 ms ODE 和 CPU ray。相同 6 种子对 1/2/3 实例的总 RTF 是 1.274 / 2.497 / 3.326×。正式三实例 50/50，1,500.0 仿真秒 / 438.148 墙钟秒 = 3.424×，最低可用 6.20 GiB，swap 为零。三实例同步进程树另测计时窗 RSS 5.757 GiB、平均 3.28 vCPU。报告必须注明回合吞吐与单世界速度、裸仿真与 H16 闭环各自的计时边界。[选档](evidence/gate-a/throughput/decision.json) · [同步采样](evidence/gate-a/throughput/resources-3/summary.json)
- H16 时限、停稳窗和回正确认以同一代次的仿真时间判定。已停稳快切次帧 0.020 s，运动中换模 0.300 s。仅右前轮初值 +15° 在三种速度下都用 1.300 s 完成退出。四轮同为 +90° 时被动驱动轮超过 0.5 RPM，保留保护退出。跟踪容差 0.15 rad，回正命令上限 0.500 rad/s，实测 ODE 瞬时值可达 0.50122 rad/s。策略同域负控须同时检查 odom、动态及静态真值 TF、状态服务、原生 Gazebo 和评分文件，并保留可用的自回环正控。[H16 实测](evidence/gate-a/h16/summary.json) · [隔离实测](evidence/gate-a/mission/runs/m1-boundary/truth-boundary.json)
- 进场用 ID 1、已知走廊和带误差的地图先验。四趟共 285,480 个 1 ms 物理步，352 步四轮同时接触且全部在进场段；进入巡检四段后为零。−30° 两趟均满足 P1/P5 门槛；−40° 种子 102 的 P5 真值误差 36.08 mm，策略估计 11.61 mm。保留过早终止及脱离接触样本。几何投影、足迹净空和四轮动态支承各须独立验收。[主路线接触](evidence/gate-a/mission/runs/m1-route30/score/contact-windows.json) · [对照路线接触](evidence/gate-a/mission/runs/m1-route40/score/contact-windows.json)
- 首回合前在未接管状态推进物理，等待新鲜陀螺和至少两帧点云、非空 XYZ；异步 DDS 启动曾造成 0 云帧和 9/202 新鲜陀螺。发现感知不齐时以同种子重测整个方法对，并留存原轨迹。P4 对角舵态的几何规则 6 胜、1 平、3 负，同向 10 胜，跨态中位节时优势降低 2.11 s。种子 202 翻转时选错多花 1.00 s、最小净空少 0.965 mm；严格全程四轮支承的合格配对为 0/46。[复验](evidence/gate-a/mission/sensor-replay.json) · [配对数据](evidence/gate-a/figures/paired-seeds.csv)

## 门禁 A 物理补丁与门禁 B

- 两个独立冻结的物参都通过平地实测。4050/550 的柔顺胎四轮静态轴心高度约 48.565 mm，对应 4.935 mm 胎压陷。±8 mm 微悬架的轮胎压陷约 0.536 mm，连同弹簧总挠度 5.69 mm。只读取 ODE 的 kp 或用 minDepth 充当压陷量会给出错误解释。负载曲线仍待实胎标定。[轮心复核](evidence/gate-b/physics/flat-hub-geometry.json)
- 在 −30° 主线 101/102 上，柔顺胎四轮同接触为 99.451% / 99.640%，微悬架均为 100%。对角 P4/202 更新为支点转快 2.52 s / 1.52 s。恢复原刚性轮、保留同一复测程序后，同向支点快 1.36 s，对角中心快 0.28 s。更换接触模型须复验控制排序，当前双门槛冻结正式训练。微悬架在 P2 静置的俯仰摆幅达 2.87°，主线瞬时四轮向上力均超过 1 N 的时间仅约 43%–45%，需单列接触点、载荷与姿态。[物理复核](evidence/gate-b/patch/suspension/joint-patch-review.json) · [同期刚性控制](evidence/gate-b/patch/contemporary-rigid/summary.json)
- 最后一次调姿后清空缓存，以仿真采样时戳、发布端 DDS 时间和世界代次一起过滤迟到包。进场全 +90° 用 CAD+52 mm 放置，按真实 200 ms 停稳才接管。若旧场景 STOP 13 仿真秒仍不能释放，保存实际 RPM、相位、所有权，完整关闭该世界，再以原种子在新世界重试一次。各槽同步等待时物理时钟停住；隔离仿真套接字的 5 s 墙钟等待足以让正常槽误断开，并发模式单独设为 120 s。H16 的停稳、换模和所有任务硬上限仍用仿真时间。[实际释放与重建](evidence/gate-b/contract/real-three-04/reset-recovery.jsonl) · [传输层暂停测试](evidence/gate-b/contract/lockstep-pause.json)
- SB3/contrib 同锁 2.8.0，torch 保持 2.7.1+cu118。部署 Actor 只接受 100 维已缩放公开输入和七位掩码，真实净空仅用于评分与训练 Critic。原始舵角、已生效参考和真实角的单拍跳变要分开统计，累计超差按时间去除多轮重叠。P4 近柱的 0.9 m 激光盲区用未知扇区保守处理。[部署隔离](evidence/gate-b/learning/deployment-boundary.json) · [安全评分](evidence/gate-b/contract/checks.json)
- 按 A0/A1/A5 轮转错相测三槽真实业务，三个 30 s 窗口共用 56.786 墙钟秒，RTF 1.585×。同期固定动作对照仅 1.033×。三槽最高 RSS 7.532 GiB、平均 2.122 vCPU。A5 在近距点云未知时执行保护保持并在 20 ms 返回，避免零输出动作占用整个决策时限。H16 制动与换模计入决策总时长，原语的主动上限从所选模式进入执行后累计。[业务负载](evidence/gate-b/contract/real-three-07/summary.json) · [原生末拍核对](evidence/gate-b/contract/real-three-07/native-throughput.json)

## 同步 chassis_sdk_release 5d324254 后的仿真契约

- 远端 main 的固定提交为 `5d3242541cac39ce410e35aa6b33d4d0bdba015d`。WSL 最小副本 18 文件中有 7 个变化。三条 ROS 消息、两条服务和运动学源码与上一版逐字节一致。流步结果增加四轮静止转向意图，重编所有 C++ 调用方。[双侧 SHA-256](evidence/tournament/upstream-5d324254/comparison.json) · [新冻结清单](evidence/tournament/upstream-5d324254/vendor-SHA256SUMS)
- 实验偏航上限为 0.30 rad/s；高档 H16 的满杆上限为 π rad/s。上层先在物理单位内限幅，再按该档实际增益编码。模式 2 用方向杆表示蟹行方位角。三档共 33 项用例经上游 H16、ROS 服务和原生分配器复核。[杆量与服务实收](evidence/tournament/physical-units-5d324254/service-loop.json)
- 全局 STOP 撤销持权。一次真实约 5 RPM 行驶中，服务在 3.481 s 撤权，四轮从 3.521 s 起低于 0.5 RPM，3.721 s 完成停车票据，3.781 s 得到 H16 确认。控制失联产生独立的故障锁存，reset 不能充当维护复位。静止卡舵单测在首次限幅后 1.02 s 触发，0.0004 rad 往复抖动没有延长计时。[停车实测](evidence/tournament/upstream-5d324254/stop-real-01/stop.json) · [无进展测试](evidence/tournament/upstream-5d324254/physical-interlock-cpp.json)
- −30° 进场采用方案 1。原起点、种子 6011、前 3 秒，B1/B2 原生端点位移为 152.2/177.6 mm。实际障碍和跌落仍有否决权，进场走廊对未知区限 0.08 m/s、0.12 rad/s。A3/A4 继续要求完整扫掠证据。[入口复测](evidence/tournament/upstream-5d324254/entry-real-01/result.json)
- 实走进场后，原 P4 两种初角允许 A3，预登记危险姿态拒绝 A3 并允许 A4。三段主动运动期间的原生实转分别为 −14.285°、−9.823°、+11.808°，随后因公开证据到期停车。三段共 5220/5220 个原生步四轮接触。P4/202 既有排序负结果保留在原物理归档。[新基线 P4 数据](evidence/tournament/upstream-5d324254/p4/复核.md)

- 同一套新插件上，0.5×、1× 和不限制实时率三档均测得已停换模当拍受理、20 ms 后收到反馈，运动换模 0.30 s，退出回正 1.02 s。15°/90°压力用例在回正期间超过 0.5 RPM，均触发保护中止；两次在同世界用独立维护客户端重新走上游手势、停稳及释放才可继续。暂停恢复和 reset 迟到帧拒绝通过。[三档实测及压力用例](evidence/tournament/upstream-5d324254/h16-real-02/results.json)
- 经最终 worker 逐槽重验，90 仿真秒用了 49.921 墙钟秒，总 RTF 为 1.803×，最低可用内存 5.11 GiB。正式采集使用这套柔顺胎与服务版本。[三槽数据](evidence/tournament/upstream-5d324254/business-three-final/summary.json) · [新基线放行记录](evidence/tournament/upstream-5d324254/release.json)

## 里程碑 2 开发标定与原始舵角证据

- −30° 独立开发种子 381001–381012 完成 12 趟，每趟 135 仿真秒超时。9 趟用于拟合，3 趟用于验证。剔除硬上限截断的末决策后，B4 标定得到 878 个训练耗时标签和 299 个验证标签。验证平均绝对误差从先验的 0.1713 s 降至 0.1067 s。路线采集没有执行 A3/A4 或成功退出回正，退出耗时沿用独立 H16 实测。公开状态解码须先转为 float64 再乘机械角量程，避免四轮恰在 ±100° 时引入越限。[真实标定](evidence/tournament/algorithms/b4-fit.json) · [冻结规划器与边界验证](evidence/tournament/algorithms/planning-formal-b4.json)
- SDK 拒绝某拍选角时，保留原始反馈、错误码和缺测状态，再消费服务端返回的真实停车或故障。不能用评分器异常替代业务终态。原始跳变只在相邻两拍均有有效选角时计入。B2 独立种子 381101 的前 3 s 共 150 个区间，148 对可比较，原始、下发和真实单拍峰值依次为 0.7083°、6.0000°、5.9889°。四轮任一轮超差累计 0 s。逐拍 CSV 可独立重算。[越限测试](evidence/tournament/algorithms/raw-rejection.json) · [实际舵角序列](evidence/tournament/algorithms/b2-tick-series/steering.csv)
- B4 跨巡检航点时，候选分支必须共用同一目标和剩余路段。旧教师的三个回合均在 135 s 超时，共 405 仿真秒。它们的场景种子、初角、逐拍轨迹与终局已单列归档。按审核决定，新教师独立采满 25,000 个回合，旧账不改写。[旧教师收据](evidence/tournament/algorithms/teacher-r1-closeout.json)
- 1,000 回合由三槽分成 334 批。KL 退火以实际批次首尾计，首批系数 0.1、末批 0，最后一批保留 PPO 更新。去参数预热仍使用同一教师锚点。[CUDA 恢复与退火检查](evidence/tournament/algorithms/learning-r2-cuda.json)
- 修正版本让每个搜索分支都以同一公开目标和后续路段计算剩余代价，并在对位完成前计入待付的驻留与回正。在 12 趟开发数据中，首个巡检段有 50 个航向已齐且仍需移动的公开快照。旧教师在其中 27 个选择中心转，修正后为 0 个。新教师单动作耗时验证 MAE 为 0.11369 s，模型 SHA-256 为 `7fa9398841253841cabce26b45789ec13c382d45063f44f0674f47ac1b04af9c`。M1 训练保留真实奖励及其势函数分量，部署侧以公开势函数换算叶价值。[配对快照](evidence/tournament/algorithms/revised-teacher/planning-waypoints-candidate-02.json) · [M1 价值契约](evidence/tournament/algorithms/revised-teacher/planning-m1-gauge-candidate-02.json)
- 新教师三槽开发复测从原始进场起点出发，三趟均通过公开 P1 切换，在 135 s 超时，分别执行 96、101、102 个决策。航向已齐且距门槛 30–300 mm 时，三趟的重复原地对齐累计最长连续时间均为 0 s。该复测只验证原退化已消除。严格三事件搜索在远离目标且接近硬截止时仍可能偏好短动作。[三趟真实终态](evidence/tournament/algorithms/revised-teacher/physical-candidate-02.json) · [固定截止反事实](evidence/tournament/algorithms/revised-teacher/planning-near-deadline-limit.json)
- −30°、B5 主配置、训练种子 7321 的前 100 回合都将公开目标推进到 P5。1 ms 车体中心真值依次命中五个 30 mm 圆盘的回合数为 100、97、90、8、0。盲区限速时间中位数为 133.80 s，截止时距 P5 中位数为 2.246 m。解读超时需把公开航点、真实位置和实际保护分支对在同一时钟上。[训练回合路径和距离预算](evidence/tournament/algorithms/b5-primary-7321-bc/b5-first100-route-budget.json)

## 暂停打擂后的板端开发复核

三例最终开发复核均在 135 s 超时，正式训练保持停止。截止时车体距 P5 分别为 787.7、27.8、376.7 mm，同刻公开定位误差为 17.9、10.5、10.3 mm。第二例已进入位置圆盘，航向仍差 11.0°。诊断必须分别保留任务剩余距离、同钟定位误差、点云可用性和支点实际转角。记录盲区限速分支还须复核该拍是否真的限幅。折返处保存每格最后真实见证的龄期、累计行程和遮挡状态，才能判断记忆何时失效。[三例实测与预算](evidence/onboard-map-repair/修复诊断与压缩预算.md)


## 聚焦八小时打擂的终点与训练口径

- P1 用 AprilTag 进场对位，独立验收要求平面距离 ≤30 mm、真实航向误差 ≤3°，四驱 ≤0.5 RPM 驻留 0.5 s。巡检段保持登记探测朝向。P5 没有终点标签，控制器以公开定位距离 ≤8 mm 收口。P5 独立真值位置容差按审阅决定取 ≤50 mm，真实终向 ≤3°、停稳驻留及 H16 回正交权继续计入完赛。
- 口径在查看三例开发结果后、正式留出派发前确定。三种子的回正交权耗时依次为 86.10、91.42、91.08 s，独立 P5 真距为 22.07、36.35、14.19 mm。11.755 m 巡检段结束时，公开定位与同拍真值分别相差 14.59、28.46、18.76 mm。保留原 30 mm 下的 2/3 结果以及 50 mm 下的重评记录。正式逐回合保留精确数值 `true_p5_mm`，包括业务失败。
- P4 绕行在公开轮里程计中锁存子目标与绕行侧，并按净进展重规划。若已获证的短停车扫掠可以进入既定过境航点圆，优先执行原指令。381002 的 A5 绕行用时从 22.58 s 降至 2.42 s，后一趟累计行程 162.94 mm、净位移 162.41 mm。A3/A4 的选用由任务几何和公开掩码决定，首批示教放行无支点例数要求。
- 冻结三槽柔顺胎和 B4-08。首个初始化为 240 个训练回合加 72 个配对评测回合。B5 主配置与去舵角匹配示教各 24，M1 与去残差配置共用 48 个实采，M2 主配置与去舵角各 72。四个静态基线与五个学习配置使用相同留出清单。−30° 用于训练，−40° 仅评测。含启动、优化、恢复与评测等开销，正式批次共用 8 小时墙钟截止时间。

[新规逐帧重评](evidence/focused-inspection/release-50mm/score.json) · [冻结实验协议](evidence/focused-inspection/frozen-protocol.json)

## 里程碑 2 聚焦打擂实测

- 批次 `m2-focus8h-01` 用三个仿真实例完成 240 个训练回合与 72 个正式留出回合，原调度墙钟为 4 小时 49 分 31 秒。初始化 7321 的训练用时 3 小时 31 分 59 秒。按冻结的第二种子准入公式，剩余墙钟不足以容纳一轮完整训练及其配对评测。
- 固定四个共同情景后，B3 和 M2 去舵角各完成 8/8，B2 和 B4 各完成 7/8，M1 去残差完成 1/8。B1、B5、M1、M2 主配置均为 0/8。M1 八例终点真距都进入 50 mm，八例均未发起 P5 自动退出；仅报告终距会遗漏这类任务失败。−40° 的两例提前报到均未通过独立 P1 验收。读取消融结果时保留训练初始化与匹配示教的影响。
- 留出实测覆盖 8,628,020 个 1 ms 物理步，零缺步。7/72 例的最小净空低于 50 mm 软阈值。8/72 例四轮同时接触率低于 95%，均在 −40°。B1/−40°/87003 超时，非轮车体触翼累计 1.374 s，需与业务碰撞、落翼终止分别记录。全部四轮在 20 ms 控制拍的跟踪超差累计为零。B2 的原始选角最大单拍变化为 125.605°，经限速后的下发与实测分别为 6.000° 和 6.016°。
- 新建隔离工作区时，迁移评测须先从冻结场景生成 `build/gate-scene/gate-minus40.world` 并核验物理参数与网格哈希。本轮首次启动该路线时有三个基础设施失败，已原样保留；沿原时钟、冻结模型和原场景身份重放后补齐。单初始化、每路线四场景的配对区间只描述本批次。

[正式报告](evidence/milestone2-focus-tournament/m2-focus8h-01/REPORT.md) · [逐场景终局与安全指标](evidence/milestone2-focus-tournament/m2-focus8h-01/per-scenario.csv)
