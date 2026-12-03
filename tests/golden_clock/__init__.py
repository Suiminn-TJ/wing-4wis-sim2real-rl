"""Compile the installed Gazebo 11 clock adapter for the native seven-macro fixture."""
import fcntl
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

from wing_mj.v2_plugin import PREFIX, sha


def build_clock():
    source = Path(__file__).resolve().parent
    targets = {"owner.cc": "owner.so", "NativeClock.cc": "native-clock.so", "ImuStamp.cpp": "actual-stamp.so"}
    inputs = {n: sha(source / n) for n in (*targets, "__init__.py")}
    inputs["libgazebo_sensors.so"] = sha(PREFIX / "lib/libgazebo_sensors.so")
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    build = Path.home() / "wing_mujoco_runs/v2-fast-minimal-verified/golden-clock" / key
    build.mkdir(parents=True, exist_ok=True)
    manifest = build / "manifest.json"
    with (build / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.is_file():
            record = json.loads(manifest.read_bytes())
            if record["inputs"] != inputs or any(sha(build / name) != digest for name, digest in record["binaries"].items()):
                raise RuntimeError(f"golden clock build changed: {manifest}")
            return build
        runner = [str(Path.home() / ".local/bin/micromamba"), "run", "-p", str(PREFIX)]
        gazebo = shlex.split(subprocess.check_output(runner + ["pkg-config", "--cflags", "--libs", "gazebo"], text=True))
        with (build / "build.log").open("w") as log:
            for name, target in targets.items():
                flags = [] if name == "owner.cc" else gazebo
                subprocess.run(runner + ["g++", "-std=c++17", "-O2", "-fPIC", "-shared",
                               str(source / name), "-o", str(build / target), *flags, "-ldl"],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        record = {"inputs": inputs, "binaries": {n: sha(build / n) for n in targets.values()}}
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(manifest)
    return build
