#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?use the frozen wing-sim environment}"
export PATH="$CONDA_PREFIX/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CMAKE_BUILD_PARALLEL_LEVEL=1
out="$PWD/build/gate-h16"
mkdir -p "$out"
colcon --log-base "$out/log" build --base-paths src --packages-select chassis_ros wing_nav_chassis_sim \
  --executor sequential --build-base "$out/colcon" --install-base "$out/install" \
  --cmake-args "-DCHASSIS_SDK_SOURCE_DIR=$PWD/vendor/chassis_sdk" -DCMAKE_BUILD_TYPE=Release
