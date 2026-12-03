"""Verify the approved rubber tire on the spawn input of each tournament world."""
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

from wing_mj.gazebo_archive import ARCHIVE as ROOT
MANIFEST = ROOT / "evidence/tournament/physics-manifest.json"
TOPIC = "/robot1/robot_description"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def profile():
    definition = json.loads(MANIFEST.read_bytes())
    for name, expected in definition["inputs"].items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f"frozen input differs: {name}")
    return definition


def apply_profile(definition, environment):
    frozen = definition["environment"]
    for name, expected in frozen.items():
        if name in environment and float(environment[name]) != float(expected):
            raise ValueError(f"{name}={environment[name]!r} conflicts with {definition['profile']}")
    environment.update(frozen)


def inspect_sdf(raw, definition):
    model = ET.fromstring(raw).find("model")
    wheels = {}
    for wheel in definition["wheels"]:
        coll = model.find(f"link[@name='{wheel}_wheel_link']/collision")
        if coll is None:
            raise ValueError(f"missing {wheel} collision")
        actual = {key: float(coll.findtext("surface/contact/ode/" + key))
                  for key in definition["wheel_contact_ode"]}
        friction = {key: float(coll.findtext("surface/friction/ode/" + key))
                    for key in definition["wheel_friction"]}
        radius = float(coll.findtext("geometry/cylinder/radius"))
        if (actual != definition["wheel_contact_ode"] or friction != definition["wheel_friction"]
                or radius != definition["wheel_radius_m"]):
            raise ValueError(f"{wheel} physics differs: {actual}, {friction}, radius={radius}")
        wheels[wheel] = dict(contact=actual, friction=friction, radius_m=radius)
    springs = [j.get("name") for j in model.findall("joint")
               if "suspension" in j.get("name", "") or j.get("type") == "prismatic"]
    mass = sum(float(m.text) for m in model.findall("link/inertial/mass"))
    if len(springs) != definition["suspension_joints"] or not math.isclose(mass, definition["model_mass_kg"]):
        raise ValueError(f"spring joints {springs} or chassis mass {mass} differs")
    from gate_m3.physical import frozen_description
    checksum = digest(frozen_description(raw, definition))
    if checksum != definition["compiled_sdf_sha256"]:
        raise ValueError(f"expanded SDF {checksum} differs from frozen {definition['compiled_sdf_sha256']}")
    return dict(wheels=wheels, springs=springs, mass_kg=mass, compiled_sdf_sha256=digest(raw))


def inspect_world(path, definition):
    world = ET.parse(path).find("world")
    ode = world.find("physics")
    step = float(ode.findtext("max_step_size"))
    if ode.get("type") != definition["world_physics"] or step != definition["physics_step_s"]:
        raise ValueError(f"wrong world solver or step size in {path}")
    mesh = world.find(".//collision[@name='skin']/geometry/mesh")
    uri = urlparse(mesh.findtext("uri"))
    original = ROOT / "assets/scene/airplane_formation_control/worlds/c919_single.stl"
    if (uri.scheme != "file" or uri.netloc or Path(unquote(uri.path)).resolve() != original
            or [float(v) for v in mesh.findtext("scale").split()] != [50., 50., 50.]):
        raise ValueError("wing collision is not the frozen full-resolution mesh and scale")
    return dict(world_sha256=digest(path.read_bytes()), solver=ode.get("type"), step_s=step,
                collision_mesh_sha256=definition["inputs"][str(original.relative_to(ROOT))])


def read_spawn_description():
    # spawn_entity consumes this exact transient-local String from the live RSP.
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import String

    context = Context()
    rclpy.init(context=context)
    node = rclpy.create_node("tournament_spawn_attestation", context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    try:
        samples = []
        qos = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=QoSReliabilityPolicy.RELIABLE)
        node.create_subscription(String, TOPIC, lambda msg: samples.append(msg.data), qos)
        deadline = time.monotonic() + 8.
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.05)
            if samples:
                publishers = node.get_publishers_info_by_topic(TOPIC)
                names = sorted(p.node_namespace.rstrip("/") + "/" + p.node_name for p in publishers)
                if names == ["/robot1/robot_state_publisher"]:
                    return samples[-1], names
        raise TimeoutError("no unique robot1 state publisher supplied the spawn description")
    finally:
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown(context=context)


def expand_and_archive(directory, urdf):
    with (directory / "spawn.urdf").open("x") as f:
        f.write(urdf)
    cmd = subprocess.run(["gz", "sdf", "-p", str(directory / "spawn.urdf")],
                         capture_output=True, timeout=20, check=True)
    with gzip.open(directory / "spawn.sdf.gz", "wb") as f:
        f.write(cmd.stdout)
    return cmd.stdout


@contextmanager
def profiled_world(args, run_dir, *, calibration_world=None):
    from gate_a.run import world

    definition = profile()
    apply_profile(definition, os.environ)
    from gate_m3 import physical
    pair = physical.settings()
    launch = None
    if pair is not None:
        definition = physical.locked_definition(definition, pair)
        launch = physical.ROOT / "gate_m3/chassis_dr.launch.py"
        os.environ["WING_M3_WHEEL_READBACK"] = str(Path(run_dir).resolve() / "ode-wheels.csv")
    with world(args, run_dir, chassis_launch=launch, calibration_world=calibration_world) as endpoints:
        run_dir = Path(run_dir)
        path = run_dir / "physics-attestation.json"
        record = dict(profile=definition["profile"], domain=args.domain,
                      manifest_sha256=digest(MANIFEST.read_bytes()), validated=False,
                      topic=TOPIC, source="live spawn description expanded by gz sdf -p")
        try:
            runtime = json.loads((run_dir / "runtime.json").read_text())
            record.update(inspect_world(Path(runtime["world"]), definition))
            urdf, publishers = read_spawn_description()
            record.update(publishers=publishers, urdf_sha256=digest(urdf.encode()),
                          server_pid=runtime["server_pid"], engine_process=os.getpid())
            if "candidate_plugin" in definition:
                record.update({key: definition[key] for key in
                               ("candidate_plugin", "candidate_manifest_sha256", "archived_plugin_sha256")})
            if digest(physical.frozen_description(urdf.encode(), definition)) != definition["urdf_sha256"]:
                raise ValueError(f"published URDF {record['urdf_sha256']} differs from expected {definition['urdf_sha256']}")
            loaded = {Path(name).name: Path(name) for name in runtime["library_maps"]}
            record["runtime_sha256"] = {}
            for name, expected in definition["runtime_artifacts"].items():
                binary = ROOT / name
                if binary.name.startswith(("libwing_nav", "libgate_scene")) and loaded.get(binary.name) != binary.resolve():
                    raise ValueError(f"wrong loaded Gazebo library: {binary}")
                actual = digest(binary.read_bytes())
                if actual != expected:
                    raise ValueError(f"runtime binary differs from release: {binary}")
                record["runtime_sha256"][name] = actual
            compiled = expand_and_archive(run_dir, urdf)
            record.update(inspect_sdf(compiled, definition))
            if pair is not None:
                record["actuator"] = physical.inspect_actuator(compiled, definition)
                record["ode_readback"] = physical.verify_readback(run_dir / "ode-wheels.csv", pair)
            record["validated"] = True
        except Exception as exc:
            record["error"] = repr(exc)
            raise
        finally:
            with path.open("x") as f:
                json.dump(record, f, indent=2, allow_nan=False)
                f.write("\n")
        yield endpoints
