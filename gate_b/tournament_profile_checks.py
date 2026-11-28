"""Re-expand the installed launch input and exercise tournament physics rejections offline."""
import argparse
import gzip
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import xacro
from ament_index_python.packages import get_package_share_directory

from .tournament_profile import ROOT, apply_profile, expand_and_archive, inspect_sdf, inspect_world, profile


def rejects(call):
    try:
        call()
    except ValueError as exc:
        return str(exc)
    raise AssertionError("wrong physical input accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    definition = profile()
    apply_profile(definition, os.environ)
    share = Path(get_package_share_directory("wing_nav_chassis_sim"))
    spec = importlib.util.spec_from_file_location("chassis_launch", share / "launch/chassis.launch.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    mappings = launch.chassis_parameters(ROOT / "vendor/chassis_sdk/config/chassis.rk3588.yaml")
    mappings["enable_lidar"] = "true"
    urdf = xacro.process_file(str(share / "urdf/chassis.urdf.xacro"), mappings=mappings).toxml()
    with tempfile.TemporaryDirectory() as tmp:
        compiled = expand_and_archive(Path(tmp), urdf)
    evidence = {"source": "installed xacro and gz sdf -p, offline; no physics world launched",
                "positive": inspect_sdf(compiled, definition)}
    wrong_joint = compiled.replace(b"<kp>4050</kp>", b"<kp>4049</kp>", 1)
    directory = ROOT / "evidence/gate-b/physics"
    evidence["negative"] = {
        "spring": rejects(lambda: inspect_sdf(gzip.decompress((directory / "spring-4800.sdf.gz").read_bytes()), definition)),
        "archived_rigid": rejects(lambda: inspect_sdf(gzip.decompress((directory / "archived-rigid.sdf.gz").read_bytes()), definition)),
        "one_bad_wheel": rejects(lambda: inspect_sdf(wrong_joint, definition)),
        "conflicting_environment": rejects(lambda: apply_profile(definition, {"WING_TIRE_KD": "100"}))}
    evidence["world"] = inspect_world(ROOT / "build/gate-scene/gate-minus30.world", definition)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(evidence, f, indent=2)
        f.write("\n")
    print(json.dumps({"positive":evidence["positive"]["compiled_sdf_sha256"], "rejections":len(evidence["negative"])}))


if __name__ == "__main__":
    main()
