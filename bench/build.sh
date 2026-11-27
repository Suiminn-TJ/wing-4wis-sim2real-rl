#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?Activate the RoboStack wing-sim environment}"
export PATH="$CONDA_PREFIX/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CMAKE_BUILD_PARALLEL_LEVEL=2
mkdir -p evidence/environment build
colcon build --build-base build/colcon --base-paths src --packages-select wing_nav_chassis_sim --executor sequential \
    --cmake-args "-DCHASSIS_SDK_SOURCE_DIR=$PWD/vendor/chassis_sdk" -DCMAKE_BUILD_TYPE=Release \
    > evidence/environment/colcon-build.log 2>&1 || { tail -n 12 evidence/environment/colcon-build.log; exit 1; }
grep -E 'Finished|Summary' evidence/environment/colcon-build.log
source install/local_setup.bash
python - <<'PY'
import os, shlex, subprocess
flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "gazebo"], text=True)
compiler = shlex.split(os.environ.get("CXX", "c++"))
subprocess.run([*compiler, "bench/physics_probe.cc", *shlex.split(flags), "-std=c++17",
                "-O1", "-pthread", "-o", "build/physics_probe"], check=True)
PY
{
    python -c 'import subprocess; p=subprocess.run(["gzserver","--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); print(p.stdout.strip()); assert p.returncode in (0,255) and "11.15.1" in p.stdout'
    pkg-config --modversion gazebo
    ros2 pkg prefix wing_nav_chassis_sim
    ros2 pkg prefix velodyne_gazebo_plugins
    python --version
    cmake --version
    ldd install/wing_nav_chassis_sim/lib/libwing_nav_chassis_sim.so
} > evidence/environment/build-runtime.txt
if grep -q 'not found' evidence/environment/build-runtime.txt; then
    cat evidence/environment/build-runtime.txt
    exit 1
fi
head -n 8 evidence/environment/build-runtime.txt
