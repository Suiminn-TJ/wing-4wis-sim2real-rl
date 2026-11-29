#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?run under the wing-sim prefix}"
export PATH="$CONDA_PREFIX/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
build="$PWD/build/gate-h16-dr"
cmake -S src/wing_nav_chassis_sim -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCHASSIS_SDK_SOURCE_DIR="$PWD/vendor/chassis_sdk"
cmake --build "$build" --clean-first --parallel 1 --target wing_nav_chassis_sim
"${CXX:-c++}" -O1 -std=c++17 -fPIC -shared gate_m3/traction_probe.cpp \
    $(pkg-config --cflags --libs gazebo) -std=c++17 -o "$build/libgate_m3_traction_probe.so"
