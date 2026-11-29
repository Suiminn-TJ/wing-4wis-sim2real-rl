"""Private simulation-only overlay on the signed four-wheel model."""
import csv
import json
import math
import os
import xml.etree.ElementTree as ET

from gate_b.tournament_profile import ROOT, digest

BUILD = ROOT / "build/gate-h16-dr"
LIBRARY = BUILD / "libwing_nav_chassis_sim.so"
LOCK = ROOT / "evidence/milestone3/physical-models.json"
PROFILES = ((1., 50.), (.55, 50.), (.30, 50.), (1., 35.), (1., 25.), (.30, 25.))
WHEELS = ("fl", "fr", "rl", "rr")


def settings(environ=None):
    if environ is None:
        environ = os.environ
    mu, rpm = (environ.get(key) for key in ("WING_M3_MU", "WING_M3_STEER_RPM"))
    if mu is None and rpm is None:
        return None
    if mu is None or rpm is None:
        raise ValueError("both physical parameters are required")
    pair = (float(mu), float(rpm))
    if pair not in PROFILES:
        raise ValueError(f"unregistered physical conditions {pair}")
    return pair


def key(mu, rpm):
    return f"mu{mu:g}-rpm{rpm:g}"


def transform_model(nominal, pair=None):
    if pair is None:
        pair = settings()
    mu, rpm = pair
    base = json.loads((ROOT / "evidence/tournament/physics-manifest.json").read_bytes())
    if digest(nominal.encode()) != base["urdf_sha256"]:
        raise ValueError("DR overlay requires the exact signed rubber URDF")
    model = ET.fromstring(nominal)
    for name in WHEELS:
        wheel = model.find(f"gazebo[@reference='{name}_wheel_link']")
        for direction in ("mu1", "mu2"):
            field = wheel.find(direction)
            if field is None or float(field.text) != 1.:
                raise ValueError(f"unexpected nominal {name} friction")
            field.text = str(mu)
    plugin = model.find("gazebo/plugin[@name='wing_nav_chassis']")
    if plugin.get("filename") != LIBRARY.name or not math.isclose(
            float(plugin.findtext("steering_rate")), math.tau * 50 / 60):
        raise ValueError("nominal actuator reference changed")
    # Use the absolute library path: the nominal plugin shares its basename.
    plugin.set("filename", str(LIBRARY))
    ET.SubElement(plugin, "physical_steering_rpm").text = str(rpm)
    return ET.tostring(model, encoding="unicode")


def locked_definition(base, pair):
    mu, rpm = pair
    lock = json.loads(LOCK.read_bytes())
    if digest((ROOT / "evidence/tournament/physics-manifest.json").read_bytes()) != lock["baseline_manifest_sha256"]:
        raise ValueError("DR lock references a different nominal release")
    item = lock["models"][key(*pair)]
    for name, expected in lock["inputs"].items():
        if digest((ROOT / name).read_bytes()) != expected:
            raise ValueError(f"DR model input changed: {name}")
    original = "build/gate-h16/install/wing_nav_chassis_sim/lib/libwing_nav_chassis_sim.so"
    artifacts = {f: h for f, h in base["runtime_artifacts"].items() if f != original}
    artifacts[str(LIBRARY.relative_to(ROOT))] = lock["plugin_sha256"]
    return {**base, **item, "profile": "rubber-4050/" + key(*pair),
            "wheel_friction": {"mu": mu, "mu2": mu}, "runtime_artifacts": artifacts,
            "physical_steering_rpm": rpm, "physical_lock_sha256": digest(LOCK.read_bytes())}


def inspect_actuator(sdf, definition):
    model = ET.fromstring(sdf).find("model")
    plugin = model.find("plugin[@name='wing_nav_chassis']")
    rpm = float(plugin.findtext("physical_steering_rpm"))
    reference = float(plugin.findtext("steering_rate")) * 60 / math.tau
    if (plugin.get("filename") != str(LIBRARY) or rpm != definition["physical_steering_rpm"]
            or not math.isclose(reference, 50., abs_tol=1e-9)):
        raise ValueError("incorrect running motor limits or SDK reference")
    return dict(sdk_reference_rpm=reference, ode_motor_rpm=rpm,
                model_lock_sha256=definition["physical_lock_sha256"])

def verify_readback(path, pair):
    mu, rpm = pair
    with path.open() as source:
        wheels = {r["wheel"]: {k: float(v) for k, v in r.items() if k != "wheel"}
                  for r in csv.DictReader(source)}
    if tuple(wheels) != WHEELS:
        raise ValueError("incomplete runtime ODE readback")
    for name, actual in wheels.items():
        for field, target in (("mu", mu), ("mu2", mu), ("physical_rpm", rpm), ("sdk_reference_rpm", 50.)):
            if not math.isclose(actual[field], target, abs_tol=1e-6):
                raise ValueError(f"running {name} {field}={actual[field]} expected {target}")
    return wheels
