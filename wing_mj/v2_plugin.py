"""Build and attest the research Gazebo plugin separately from the released chassis."""
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = Path.home() / ".local/wing-sim"
BUILD_ROOT = Path.home() / "wing_mujoco_runs/v2-fast-minimal-verified/plugin"
LIB_NAME = "libwing_nav_chassis_sim.so"
SELECTION = "WING_V2_GAZEBO_MANIFEST"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    package = ROOT / "src/wing_nav_chassis_sim"
    sdk = ROOT / "vendor/chassis_sdk"
    sources = [package / "CMakeLists.txt", package / "package.xml", Path(__file__),
               *sorted((package / "src").glob("*.cpp")), *sorted((package / "src").glob("*.hpp")),
               sdk / "src/kinematics.cpp", sdk / "src/stream.cpp", *sorted((sdk / "include").rglob("*.hpp"))]
    return {str(p.relative_to(ROOT)): sha(p) for p in sources}


def checked_manifest(path):
    path = Path(path).resolve()
    record = json.loads(path.read_bytes())
    if record["sources"] != source_hashes() or record["binary_sha256"] != sha(path.parent / LIB_NAME):
        raise ValueError(f"candidate Gazebo sources or plugin differ from {path}")
    return record


def build_manifest():
    inputs = source_hashes()
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    build = BUILD_ROOT / fingerprint / "gate-h16-dr"
    build.mkdir(parents=True, exist_ok=True)
    path = build / "candidate.json"
    with (build / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            checked_manifest(path)
            return path
        cmake = [str(Path.home() / ".local/bin/micromamba"), "run", "-p", str(PREFIX), "cmake"]
        env = {**os.environ, "PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": ""}
        with (build / "build.log").open("a") as log:
            for args in (["-S", "src/wing_nav_chassis_sim", "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                          f"-DCHASSIS_SDK_SOURCE_DIR={ROOT / 'vendor/chassis_sdk'}"],
                         ["--build", str(build), "--parallel", "1", "--target", "wing_nav_chassis_sim"]):
                subprocess.run(cmake + args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if inputs != source_hashes():
            raise RuntimeError("candidate sources changed while building the Gazebo plugin")
        record = {"sources": inputs, "binary_sha256": sha(build / LIB_NAME)}
        temporary = build / f".candidate-{os.getpid()}.json"
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(path)
    return path


if __name__ == "__main__":
    print(build_manifest())
