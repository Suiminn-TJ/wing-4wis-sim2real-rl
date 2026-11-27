# 机翼 robot1 的四轮独立转向底盘

此包替代交接说明中用于 `robot1` 的 Scout 车模和滑移转向插件。目标环境为 ROS 2 Humble、Gazebo Classic 11 和 ODE。板端原始 ROS 1 仿真源码、地图、导航算法与权重继续用作对照。此包只控制 Gazebo 中的关节。

## 几何依据

| 项目 | 模型采用值 | 依据 |
| --- | --- | --- |
| 坐标原点 | 四转向轴矩形中心、轮轴高度，x 向车头、y 向左、z 向上 | 底盘 SDK 的 XY 约定，Z 是本模型定义 |
| 轴距、轮距 | 370 mm、260 mm | 用户确认安装几何，板端四轮 YAML 一致 |
| 四轮中心 XY | FL (+185,+130)、FR (+185,−130)、RL (−185,+130)、RR (−185,−130) mm | 转向轴在地面的投影与接地中心重合 |
| 轮径、轮胎宽度 | 107 mm、41 mm | ZLLG40ASM100-S V2.03 厂家标称公差分别为 ±2 mm、±1 mm，受载半径待测 |
| 转向行程、驱动传动比 | 以前向为零，每轮 ±100°，直驱 1:1 | 当前底盘配置 |
| 底板平面、厚度 | 约 500 × 400 mm、70 mm | 平面外廓按底盘图估读，厚度为仿真假设 |
| 质量与接触 | 车身 10 kg，每个轮组按 1.5 kg 分配，带传感器总计 16.11 kg | 1.5 kg 为厂家轮毂总成标称值，0.5 kg 旋转件与 1 kg 转向件的分配、车身质量、惯量、摩擦均待辨识 |
| 雷达与 IMU | 相对轮轴中心 z 分别取 +0.20 m、+0.10 m，水平居中 | 仿真安装位姿，实车外参待测 |

预览见同目录 `chassis_model.png`。修改外廓、惯量、轮宽或安装位姿使用 `urdf/chassis.urdf.xacro`。启动时传入正式 YAML 可只读取得当前四轮几何、转角、速度和超时参数。Windows 基线的偏航上限为 0.30 rad/s，板端提交 `a405808` 配置为 π rad/s，模型独立默认值按板端设置。仿真关节采用车体物理方向，电机接线符号与现场零位只用于实车。

## 板端 Codex 收件

从 ZIP 所在的 `/home/cat` 执行。交接 ZIP 名为 `wing_nav_chassis_model_20261125.zip`，校验值由外部交接消息提供。下面的独立工作区首次使用时创建。如果已经存在，先检查其中开发内容及校验清单。

```bash
cd /home/cat
sha256sum wing_nav_chassis_model_20261125.zip
mkdir /home/cat/wing_nav_chassis_model_ws
cd /home/cat/wing_nav_chassis_model_ws
mkdir src
python3 -m zipfile -e /home/cat/wing_nav_chassis_model_20261125.zip src
(cd src/wing_nav_chassis_sim && sha256sum --quiet -c SHA256SUMS)
```

## 目标环境和已验收的构建

**机翼导航使用 Gazebo Classic 11.15.1。** 板端 `/home/cat/wing_nav_handoff/ros2_ws/BASELINE.md` 已记录原雷达探针连续 81 帧及方箱 78 帧的两项验收。成功环境是 `deps/classic-fixed/env`（RoboStack Humble）。前述 ZIP 的源码适用于该 Gazebo 系列，但原探针前缀只安装了它自身所需的包。实际对完整新底盘执行 CMake 配置时，首个缺项是 `nav_msgs`，该前缀里还未找到 `tf2_ros`、`robot_state_publisher`、`xacro`、完整的 `gazebo_plugins` 和 `ros2`、`colcon` 入口。

新底盘自身的雷达也已在 11.15.1 中以静置模型实收 71 帧，每帧 320 个点命中已知方箱近侧面。板端 Codex 的下一项开发是在以 11.15.1 为基线的独立开发前缀补齐 `package.xml` 声明的依赖和构建工具，在新的 build/install 目录重新编译本包，接着验证运动与雷达同时工作。使用与 `ros2_ws/tmp/ray_link_fixed_env.bash` 相同的 Gazebo 资源、插件和 SDF 环境，实际核对加载的库来自同一前缀。该脚本最后会启动原探针，只取它的环境设置用于新场景。新前缀中用相同的 `colcon build` 命令构建。

以下是在已有 **11.10.2** 中复现已验证的底盘平地生成、关节和里程计的命令。在刚才解压得到的模型工作区下执行。旧版保留作车模构建与接口对照。

```bash
source /home/cat/wing_nav_handoff/ros2_ws/gazebo_classic_env.bash
export CMAKE_BUILD_PARALLEL_LEVEL=2
colcon build --base-paths src --packages-select wing_nav_chassis_sim \
  --cmake-args -DCHASSIS_SDK_SOURCE_DIR=/home/cat/chassis_sdk_release/chassis_sdk -DCMAKE_BUILD_TYPE=Release
source install/local_setup.bash
ros2 pkg prefix wing_nav_chassis_sim
```

编译只读取该 SDK 的头文件及 `src/kinematics.cpp`、`src/stream.cpp`，使用其四轮速度分配与连续目标计算。生成的 Gazebo 插件对各个关节施加有限力矩的速度目标。板端无需复制整个底盘仓库、CAN 配置、厂家动态库或零位文件。控制与反馈发生在同一个仿真模型内。

## 使用新底盘

新终端先加载上面的 Gazebo 环境和本包的 `install/local_setup.bash`。在同一组仿真终端中选择空闲的本机 ROS 域及 Gazebo master；若板端无显示会话，沿用已验证的 Xvfb 环境。下面从独立平地开始。

```bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=96
export GAZEBO_MASTER_URI=http://127.0.0.1:15496 GAZEBO_IP=127.0.0.1
ros2 launch wing_nav_chassis_sim chassis.launch.py \
  chassis_config:=/home/cat/chassis_sdk_release/chassis_sdk/config/chassis.rk3588.yaml
```

有图形会话时加 `gui:=true`。默认加载原 Velodyne ROS 2 CPU ray 插件。可用 `enable_lidar:=false` 单独隔离底盘调试，此模式无法验收激光输入。

将模型接入机翼任务时，在机场 ROS 2 场景的启动终端先加载本包环境，让已启动的 Gazebo 服务端能找到 `libwing_nav_chassis_sim.so`。场景只生成一次飞机。原 `robot1_putn.launch` 中 Scout 的生成入口和附带的 `world_to_odom` 由本包替换。将机翼发射文件的 ROS 2 版本包含这个 launch，传入 `start_gazebo:=false`、目标出生点的 `x/y/z/yaw` 和同一底盘配置。机场场景已经在运行时，可从相同仿真域直接调用，例如：

```bash
ros2 launch wing_nav_chassis_sim chassis.launch.py start_gazebo:=false \
  chassis_config:=/home/cat/chassis_sdk_release/chassis_sdk/config/chassis.rk3588.yaml \
  x:=-42 y:=-94 z:=4.25 yaw:=0
```

示例的 4.25 m 仅适用于碰撞体采用原 `c919_single.stl` 并与 `stl2pcd.cpp` 对齐的场景。其顶点世界坐标为 `(50*x-50, 50*y-100, 50*z+0.1)`。在例中的 XY、航向下，四个转向轴下方最高表面分别约为 4.174、4.179、4.171、4.178 m。最高值加标称轮半径为 4.2325 m，4.25 m 给水平生成的车留约 17 mm 间隙。原 Scout 的 4.43 m 仅供比较。若碰撞网格、缩放或飞机姿态有变，重新计算落点，核对静置后的四轮接触与里程计高度。

| 接口 | 新模型行为 |
| --- | --- |
| `/robot1/cmd_vel` | 接收 `geometry_msgs/Twist`。原 MPC 可继续发送 linear.x 和 angular.z。linear.y 可用于单独验证横移 |
| `/robot1/joint_states` | 发布四个转向关节及四个滚动关节的实际仿真反馈 |
| `/robot1/odom` | 发布 Gazebo 真值位姿及车体坐标系速度 |
| TF | `world → robot1/odom` 为恒等变换。`robot1/odom → robot1/base_link` 为动态真值，已含出生位姿。RSP 发布轮组、`base_footprint` 及传感器坐标 |
| `/robot1/velodyne_points`、`/robot1/imu` | 原点云话题名与 IMU 接口，雷达数据帧使用 `robot1/velodyne_base_link`。读取 XYZ 时按字段名选取，避免把 ring 等异构字段混为一种数值类型 |

原地图工具如依赖“出生时的 odom 原点”，请明确使用它所需的出生变换。当前 PCD 首选原 `stl2pcd.cpp` 的 world 坐标输出。原 `local_obs.cpp` 仍用 Scout 的固定自体过滤区间，机翼导航验证时记录该影响，待首轮闭环通过后再决定是否调整。

## 板端接手的验收顺序

1. 先读板端原交接区的 `ros2_ws/BASELINE.md` 与本包 `VALIDATION.md`。原 ZIP 中关于 Scout 的描述仅作历史基线。
2. 平地检查持续递增的时钟、八个真实关节状态、唯一的底盘速度订阅者，以及从 world 到车体和雷达的 TF。分别检查直行、带转弯运动、横移、零速指令与失联后的仿真停稳。
3. 在机翼碰撞面与既有地图正确对齐后检查静置姿态、四轮接触、出生偏置和雷达点云的实际内容。实收多帧有效点云后，再连接单车导航上层。
4. 继续原约定的单车直线和转弯到点验收，记录真实轨迹、平面终点误差（门槛 0.3 m）、人工退出后实际停稳，以及相应的日志。在模型层得到的运动数据不能代替到点验收。
