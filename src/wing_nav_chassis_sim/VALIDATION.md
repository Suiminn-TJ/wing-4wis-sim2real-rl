# 四轮独立转向底盘模型验收记录

2026-11-25，仿真模型层。Windows 原项目为 `codex/simplify-control-20261115@0ae98f1` 工作树。板端为 LubanCat、ROS 2 Humble、Gazebo Classic 11.10.2，复用板端正式底盘仓库 `a405808` 的两个纯计算源文件。

| 项目 | 实际证据 |
| --- | --- |
| 几何核对 | 板端与本地四轮坐标、轮半径、传动比和转向上下限一致。轮宽来自厂家资料。最终 xacro SHA-256 为 `3d9919cad9addfc48b9edaedd64bb69f5ce03e341bf055900f4167cb9be0994d` |
| 运动指令分配 | 本机 C++17 用 SDK 数学源码编译并执行控制层检查，覆盖起步、过零换向、横向分配、制动、限幅、带残余轮速的摆轮条件及非法输入。这一级使用关节反馈样本 |
| 板端构建 | 独立目录 `/tmp/wing-chassis-model.gz116ViB`。最终日志 `compile-final.log` 实收 `1 package finished [47.2s]`，安装前缀在该目录下的 `install/wing_nav_chassis_sim`。所建动态库 SHA-256 为 `81f656079e035a58dcdad75b0d922f7594899b290d3c8a27669a756740019c43` |
| 模型转换 | 板端 xacro 展开得到 13,752 字节的 URDF，`gz sdf -p` 生成 20,794 字节 SDF。检查四个转向关节、四个滚动关节，以及新底盘、IMU、Velodyne 三个插件的名称 |
| Gazebo 实际加载 | 从 `chassis.launch.py` 读取板端正式 YAML，在 Xvfb 平地场景实收 `Successfully spawned entity [robot1]`。gzserver 记录新底盘插件名和 `/robot1/cmd_vel → /robot1/odom`，原 Velodyne 插件报告 ready。日志 `spawn-only.log`。第一次限时退出时同时中断 Xvfb 和 launch，gzserver 随后报告 XIO 与 mutex 断言。插件 ready 本身不能证明收到点云 |
| 翼面出生高度 | 按同源 STL 的地图变换，实际逐三角形计算四个圆柱轮所需的水平无穿透轮轴高度。四轮下界分别为 4.227986、4.232783、4.225596、4.231917 m。建议起始 4.25 m，最大下界处有 17.2 mm 余量。碰撞场景相同且飞机姿态对齐时适用，真实落地姿态待验 |
| 平地静置接口 | 独立 ROS 域 95，出生 x=0.30、y=−0.20、z=0.06 m。实收首条里程计 x=0.300、y=−0.200、z=0.0581361 m；这条样本不能判断已稳定落地。同时实收 `/robot1/joint_states` 包含 fl/fr/rl/rr 的全部八个转向及滚动关节。分别见 `stationary-odom.log`、`stationary-joints.log`。第二次先退出 launch 再释放 Xvfb，`stationary-launch.log` 记录 gzserver 正常退出；两个随 launch 中断的 ROS 节点报告 −2 |
| 11.10.2 雷达 | 新模型使用原 Velodyne 插件，RELIABLE 订阅 `/robot1/velodyne_points` 在从启动开始的 31 秒窗口内未收到首帧（超时码 124）。这与旧版原生 scan 传输故障相符 |
| 11.15.1 原探针 | 据板端更新后的 `BASELINE.md`，独立 Gazebo 11.15.1、RoboStack Humble、Velodyne 2.0.3 中，原探针连续收到 81 帧；方箱试验收到 78 帧，每帧 7,180 个有限 XYZ，其中 320–321 个命中箱体近侧面。两次采样后正常退出 |
| **11.15.1 新底盘雷达** | 使用本包真实展开的 URDF，在临时传感器试验副本里固定整车，保留轮组、雷达安装几何和原 Velodyne 插件，移除该前缀暂缺的驱动与 IMU 插件。独立域 94，CPU ray 10 Hz、440×32；方箱边长 0.5 m，箱心在雷达正前方 2 m。订阅实际 `/robot1/velodyne_points`，逐帧校验 `robot1/velodyne_base_link`，仅按 XYZ 字段读取。收到 **71 帧**，时间戳从 0.559 到 7.567 s 严格递增（间隔 0.085–0.121 s）。每帧有 **6,948 个有限点，其中 320 个命中方箱近侧表面**。已核对所加载的 11.15.1 前缀中的 Velodyne 库，gzserver 与 Xvfb 都以 0 退出。原始输出在临时目录 `lidar-model/probe.log` |
| 11.15.1 整车依赖 | 只使用 `deps/classic-fixed/env` 对新插件执行 CMake 配置，首个失败为 `find_package(nav_msgs)`，见临时目录 `configure-fixed.log`。系统 Humble 的 11.10.2 构建成功不能代替此项。完整 TF 链、单车运动、上层导航直行及转弯到点、人工停止待验收 |

整车称重、受载轮径、惯量、轮胎与机翼的摩擦、传感器外参均待补测。该模型现阶段用于运动接口、关节、坐标与导航集成验证。机翼附着力、打滑、倾覆和实际制动距离需另行标定。

本轮板端 Gazebo 验证时模型保持静置。远程传输运动验证客户端的自动审批两次超时，未执行带速度指令的平地运动或停止试验。板端 Codex 后续按 README 的顺序接手。
