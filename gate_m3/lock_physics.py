"""Generate or check signed DR expansions offline using the archived nominal spawn."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

from gate_b.tournament_profile import digest, expand_and_archive, inspect_sdf, profile
from .physical import BUILD, LIBRARY, LOCK, PROFILES, ROOT, key, transform_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    # This exact URDF is a tracked release input; profile() verifies the vendor
    # and geometry sources and transform_model verifies the nominal spawn bytes.
    nominal = (ROOT / "evidence/tournament/upstream-5d324254/business-three-final/"
               "engine-2-8d68dfb2e684414eb39ab9a17447a3f3/spawn.urdf").read_text()
    base = profile()
    inputs = [*sorted((ROOT / "src/wing_nav_chassis_sim/src").glob("*.hpp")),
              ROOT / "src/wing_nav_chassis_sim/src/chassis_sim_plugin.cpp",
              ROOT / "src/wing_nav_chassis_sim/CMakeLists.txt",
              ROOT / "src/wing_nav_chassis_sim/launch/chassis.launch.py",
              *(ROOT / "gate_m3" / name for name in ("physical.py", "chassis_dr.launch.py",
                                                      "traction_probe.cpp", "build_physics.sh"))]
    compiled_plugin = LIBRARY.read_bytes()
    for marker in (b"WING_M3_WHEEL_READBACK", b"physical_steering_rpm", b"missing ODE wheel friction"):
        if marker not in compiled_plugin:
            raise ValueError(f"missing required code in compiled DR plugin: {marker!r}")
    if digest(compiled_plugin) in base["runtime_artifacts"].values():
        raise ValueError("DR plugin has nominal binary bytes")
    result = dict(baseline_manifest_sha256=digest(
        (ROOT / "evidence/tournament/physics-manifest.json").read_bytes()),
        plugin_sha256=digest(compiled_plugin),
        traction_probe_sha256=digest((BUILD / "libgate_m3_traction_probe.so").read_bytes()),
        inputs={str(f.relative_to(ROOT)): digest(f.read_bytes()) for f in inputs}, models={})
    if args.write:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
    for mu, rpm in PROFILES:
        name = key(mu, rpm)
        urdf = transform_model(nominal, (mu, rpm))
        with tempfile.TemporaryDirectory() as tmp:
            sdf = expand_and_archive(Path(tmp), urdf)
        result["models"][name] = definition = dict(compiled_sdf_sha256=digest(sdf),
                                                   urdf_sha256=digest(urdf.encode()))
        inspect_sdf(sdf, {**base, **definition, "wheel_friction": {"mu":mu, "mu2":mu}})
        archive = LOCK.parent / (name + ".sdf.gz")
        if args.write:
            archive.write_bytes(gzip.compress(sdf, mtime=0))
        elif gzip.decompress(archive.read_bytes()) != sdf:
            raise ValueError(f"{name} SDF differs from archive")
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.write:
        LOCK.write_text(content)
    elif LOCK.read_text() != content:
        raise ValueError("DR lock file does not match source, compiled artifact, or expanded SDF")
    print(digest(content.encode()), *result["models"])


if __name__ == "__main__":
    main()
