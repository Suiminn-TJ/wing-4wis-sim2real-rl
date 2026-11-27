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
install_base="${WING_BARE_INSTALL:-$PWD/install}"
for arg in "$@"; do
    [[ "$arg" == --cohort ]] || continue
    commit=8a4204e45063421d68053e10876ddd5f95643f69
    frozen="$PWD/build/bare-$commit"
    if [[ -f "$frozen/source-commit" ]] && [[ "$(cat "$frozen/source-commit")" == "$commit" ]]; then
        (cd "$PWD" && sha256sum -c "$frozen/plugin.sha256" >/dev/null)
        install_base="$frozen/install"
    else
        expected=$(python -B -c 'import json; print(json.load(open("evidence/gate-a/throughput/measured-bare-plugin.json"))["measured_plugin_sha256"])')
        actual=$(sha256sum "$install_base/wing_nav_chassis_sim/lib/libwing_nav_chassis_sim.so")
        if [[ "${actual%% *}" != "$expected" ]]; then
            echo "Bare plugin hash mismatch: build commit $commit with bash bench/build_bare.sh" >&2
            exit 1
        fi
    fi
    cfg=vendor/chassis_sdk/config/chassis.rk3588.yaml
    if [[ -f "$frozen/source/$cfg" ]]; then
        export WING_BARE_CONFIG="$frozen/source/$cfg"
    else
        export WING_BARE_CONFIG="$PWD/$cfg"
    fi
    if [[ "$(git hash-object "$WING_BARE_CONFIG")" != "$(git rev-parse "$commit:$cfg")" ]]; then
        echo "Measured configuration mismatch: run bash bench/build_bare.sh --prepare-only" >&2
        exit 1
    fi
    export WING_EXPECT_BARE_LIBRARY="$install_base/wing_nav_chassis_sim/lib/libwing_nav_chassis_sim.so"
    break
done
source "$install_base/local_setup.bash"
if [[ -n "${WING_X_DISPLAY:-}" ]]; then
    exec xvfb-run -n "$WING_X_DISPLAY" -s "-screen 0 800x600x24" python bench/run_headless.py "$@"
fi
exec xvfb-run -a -s "-screen 0 800x600x24" python bench/run_headless.py "$@"
