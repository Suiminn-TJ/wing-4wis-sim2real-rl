#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?Launch through the wing-sim micromamba environment}"
export GAZEBO_MODEL_DATABASE_URI=""
export PATH="$CONDA_PREFIX/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CMAKE_BUILD_PARALLEL_LEVEL=2
export LIBGL_ALWAYS_SOFTWARE=1
if [[ -f "$CONDA_PREFIX/share/gazebo-11/setup.sh" ]]; then
    source "$CONDA_PREFIX/share/gazebo-11/setup.sh"
fi
export GAZEBO_PLUGIN_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/gazebo-11/plugins:${GAZEBO_PLUGIN_PATH:-}"
source install/local_setup.bash
exec xvfb-run -a -s "-screen 0 800x600x24" python bench/run_headless.py "$@"
