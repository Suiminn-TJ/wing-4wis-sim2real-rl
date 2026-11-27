#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p build/gate-b
"${CXX:-c++}" -std=c++17 -fPIC -shared -O2 -Ivendor/chassis_sdk/include \
    gate_b/native.cpp vendor/chassis_sdk/src/kinematics.cpp -o build/gate-b/libgate_allocator.so
