#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?Run through the existing wing-sim micromamba prefix}"
export PATH="$CONDA_PREFIX/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export GAZEBO_MODEL_DATABASE_URI="" LIBGL_ALWAYS_SOFTWARE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source "$CONDA_PREFIX/share/gazebo-11/setup.sh"
archive="$HOME/wing_tournament"
source "$archive/build/gate-h16/install/local_setup.bash"
export GAZEBO_PLUGIN_PATH="$archive/build/gate-scene:$archive/build/gate-h16/install/wing_nav_chassis_sim/lib:$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/gazebo-11/plugins:${GAZEBO_PLUGIN_PATH:-}"
export PYTHONPATH="$PWD:$PWD/bench:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
exec xvfb-run -a -s "-screen 0 800x600x24" python -u -B -m "${WING_SIM_ENTRY:-gate_a.run}" "$@"
