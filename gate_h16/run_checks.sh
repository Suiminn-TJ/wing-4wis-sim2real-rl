#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
: "${CONDA_PREFIX:?use micromamba run -p the frozen wing-sim prefix}"
export PATH="$CONDA_PREFIX/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export GAZEBO_MODEL_DATABASE_URI="" LIBGL_ALWAYS_SOFTWARE=1 PYTHONDONTWRITEBYTECODE=1
if [[ -f "$CONDA_PREFIX/share/gazebo-11/setup.sh" ]]; then
  source "$CONDA_PREFIX/share/gazebo-11/setup.sh"
fi
export GAZEBO_PLUGIN_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib/gazebo-11/plugins:${GAZEBO_PLUGIN_PATH:-}"
source build/gate-h16/install/local_setup.bash
exec python -B -m gate_h16.launch_checks "$@"
