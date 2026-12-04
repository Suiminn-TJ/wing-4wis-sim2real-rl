#!/usr/bin/env bash
# Reproduce the measured bare Gazebo package independently of the Gate A mode-arbiter overlay.
set -eo pipefail
cd "$(dirname "$0")/.."
commit=8a4204e45063421d68053e10876ddd5f95643f69
frozen="$PWD/build/bare-$commit"
case "${1:-}" in ""|--prepare-only) ;; *) echo "usage: bash bench/build_bare.sh [--prepare-only]" >&2; exit 2 ;; esac
mkdir -p "$frozen/source" "$frozen/evidence" evidence/gate-a/throughput
git archive "$commit" -- src/wing_nav_chassis_sim vendor/chassis_sdk |
    tar -x -C "$frozen/source"
# List only committed, selected files and verify extracted byte identity on repeated builds.
git ls-tree -r --name-only "$commit" -- src/wing_nav_chassis_sim vendor/chassis_sdk |
    while IFS= read -r name; do
        test "$(git hash-object "$frozen/source/$name")" = "$(git rev-parse "$commit:$name")"
    done
python3 -B - <<'PY'
from bench.scene.prepare import WING, make_world
from pathlib import Path
world = Path("evidence/gate-a/throughput/wing-original.world")
make_world(WING, world)
assert WING.as_uri() in world.read_text()
PY
if [[ "${1:-}" == --prepare-only ]]; then
    echo "Verified $commit, exported src and SDK, regenerated the original wing world."
    exit 0
fi
export WING_BARE_SRC="$frozen/source/src/wing_nav_chassis_sim"
export WING_BARE_SDK="$frozen/source/vendor/chassis_sdk"
export WING_BARE_LOG_BASE="$frozen/log"
export WING_BARE_BUILD_BASE="$frozen/colcon"
export WING_BARE_INSTALL="$frozen/install"
export WING_BUILD_EVIDENCE="$frozen/evidence"
bash bench/build.sh
sha256sum "$WING_BARE_INSTALL/wing_nav_chassis_sim/lib/libwing_nav_chassis_sim.so" > "$frozen/plugin.sha256"
printf '%s\n' "$commit" > "$frozen/source-commit"
cat "$frozen/plugin.sha256"
