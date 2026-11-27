cmake_minimum_required(VERSION 3.16)
project(wing_nav_chassis_sim LANGUAGES CXX)
find_package(ament_cmake REQUIRED)
find_package(gazebo_dev REQUIRED)
find_package(gazebo_ros REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# 仅编译现有 SDK 的两个纯计算文件。仿真进程不装载真实硬件后端。
set(CHASSIS_SDK_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../chassis_sdk_release/chassis_sdk"
    CACHE PATH "Directory containing the existing chassis SDK include/ and src/")
if(NOT EXISTS "${CHASSIS_SDK_SOURCE_DIR}/src/stream.cpp")
  message(FATAL_ERROR "Set -DCHASSIS_SDK_SOURCE_DIR to the chassis_sdk source directory")
endif()
add_library(${PROJECT_NAME} SHARED src/chassis_sim_plugin.cpp
  "${CHASSIS_SDK_SOURCE_DIR}/src/kinematics.cpp"
  "${CHASSIS_SDK_SOURCE_DIR}/src/stream.cpp")
target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_17)
target_include_directories(${PROJECT_NAME} PRIVATE "${CHASSIS_SDK_SOURCE_DIR}/include")
ament_target_dependencies(${PROJECT_NAME} gazebo_dev gazebo_ros rclcpp geometry_msgs nav_msgs sensor_msgs tf2_ros)
install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION lib)
install(DIRECTORY launch urdf worlds DESTINATION share/${PROJECT_NAME})
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/env-hooks/gazebo_plugin_path.dsv.in")
ament_package()
