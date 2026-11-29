"""Calibrate lateral ODE traction and loaded wheel steering on an independent flat pad."""
import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from gate_b.tournament_profile import digest, profiled_world
from gate_h16.session import Session
from gate_h16.units import H16Units
from gate_scene.calibrate_wheels import advance, place
from .physical import BUILD, LOCK, ROOT, WHEELS, settings


def fixture(directory, angle):
    world = ET.parse(ROOT / f"build/gate-scene/gate-minus{abs(angle)}.world")
    plane = world.find("world/model[@name='ground_plane']")
    pose = plane.find("pose")
    if pose is None:
        pose = ET.SubElement(plane, "pose")
    pose.text = "0 0 1 0 0 0"
    lib = BUILD / "libgate_m3_traction_probe.so"
    if digest(lib.read_bytes()) != json.loads(LOCK.read_bytes())["traction_probe_sha256"]:
        raise ValueError("calibration probe differs from physics lock")
    plugin = ET.SubElement(world.find("world"), "plugin", name="lateral_load_probe", filename=str(lib))
    ET.SubElement(plugin, "trace").text = str(directory / "force-steering.csv")
    path = directory / "calibration.world"
    world.write(path, encoding="utf-8", xml_declaration=True)
    return path


def measure(sim):
    row = place(sim, sim.read(), (240., 240., 1.074, 0.))
    row = advance(sim, row, 1.8, switch="stop")
    for _ in range(150):
        if sim.control.phase == "drive":
            break
        sim.tick(mode=5)
        row = sim.read()
    else:
        raise RuntimeError("H16 did not release Mode 5 on the calibration pad")
    units = H16Units.from_session(sim)
    row = advance(sim, row, 1.8, **units.encode(5, left_mps=.28))
    sim.tick(switch="stop")


def summarize(out, pair):
    mu, rpm = pair
    with (out / "force-steering.csv").open() as f:
        data = list(csv.DictReader(f))
    def col(name):
        return np.array([float(row[name]) for row in data])
    t = col("t")
    if len(t) < 3500 or not np.allclose(np.diff(t), .001, atol=1e-7):
        raise ValueError("incomplete native calibration samples")
    # Lateral test force is mass-weighted and applied midway between the COM
    # and pad. Ignore initial settling and pulse edges.
    use = (t >= 2.055) & (t <= 2.175)
    mass = 16.11
    input_accel = float(col("fy_n")[use].mean() / mass)
    if not math.isclose(input_accel, 13.5, abs_tol=1e-6):
        raise ValueError("incorrect applied force")
    observed_accel = float(np.polyfit(t[use], col("vy")[use], 1)[0])
    measured = (input_accel - observed_accel)/9.8
    result = dict(wheel_mu=mu,physical_rpm=rpm,applied_lateral_N=mass*input_accel,
                  mass_kg=mass,window_s=[2.055,2.175],samples=int(use.sum()),
                  com_a_y_mps2=observed_accel,measured_traction_mu=measured,
                  crest_roll_deg=float(np.rad2deg(np.max(abs(col("roll")[use])))),
                  pulse_displacement_m=float(col("y")[use][-1]-col("y")[use][0]),
                  steering={}, physical_readback=json.loads((out/"physics-attestation.json").read_text())["ode_readback"])
    for name in WHEELS:
        angle, rate = col(name+"_angle"), col(name+"_rate")
        ramp = (t > 3.25) & (abs(angle) > math.radians(5)) & (abs(angle) < math.radians(70))
        if not ramp.any():
            raise ValueError(f"missing loaded steering sweep for {name}")
        peak = float(np.quantile(abs(rate[ramp]), .95))
        result["steering"][name] = dict(samples=int(ramp.sum()),p95_rad_s=peak,
                                     p95_rpm=peak*60/math.tau, angle_range_deg=np.rad2deg(
                                         [np.min(angle[ramp]), np.max(angle[ramp])]).tolist())
    # The load must be carried by four tires, with no lateral force from the
    # airport mesh. Align the two native logs by entry onto the distant pad.
    with (out / "contacts.csv").open() as f:
        contacts = [r for r in csv.DictReader(f) if abs(float(r["x"])-240.) < 5.]
    if not contacts:
        raise ValueError("missing independent post-ODE flat-pad contacts")
    first = int(contacts[0]["sim_ns"])
    checked = [r for r in contacts if 2.055 <= (int(r["sim_ns"])-first)*1e-9 <= 2.175]
    if not checked:
        raise ValueError("no independent contact samples during lateral loading")
    support = float(np.mean([int(r["ground_mask"]) == 15 and int(r["mask"]) == 0 for r in checked]))
    vertical = [sum(float(r["up_"+w]) for w in WHEELS) for r in checked]
    result.update(four_tire_ground_fraction=float(support), mean_vertical_N=float(np.mean(vertical)))
    result["traction_identified"] = abs(mu-measured) <= .09 and support >= .95
    result["steering_identified"] = all(abs(x["p95_rpm"]-rpm) <= 2 for x in result["steering"].values())
    result["checks_passed"] = result["traction_identified"] and result["steering_identified"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--angle", choices=(-30,-40), type=int, default=-30)
    parser.add_argument("--domain", type=int, required=True)
    args = parser.parse_args()
    pair = settings()
    if pair is None:
        parser.error("specify WING_M3_MU and WING_M3_STEER_RPM")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with profiled_world(args, out, calibration_world=fixture(out,args.angle)) as (address, _):
        with Session(address) as sim:
            measure(sim)
    result = summarize(out, pair)
    (out/"measured.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result), flush=True)
    if not result["checks_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
