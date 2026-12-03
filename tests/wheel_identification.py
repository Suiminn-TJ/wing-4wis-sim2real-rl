"""Identify contact shape on a separate physical bench using native wheel measurements."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from tests.golden_wire_probe import dump, run_backend
from tests.wheel_meter import samples

WIDTHS_M = (0., .0025, .005, .0075, .010, .0125, .015, .0175, .020)
METRICS = ("rpm", "normal_n", "tangent_n", "drive_reaction_nm", "contact_spin_nm")
NATIVE_MS = 200


def signal(folder, gazebo=False):
    wire, rows, _, _ = samples(folder, gazebo)
    traction = next((k for k, row in enumerate(wire["rows"], 1)
                     if max(map(abs, row["target_rpm"])) > .5), None)
    if traction is not None and (traction - 1)*20 < NATIVE_MS:
        raise ValueError("wheel identification overlaps powered commands", folder)
    rows = rows[:4*NATIVE_MS]
    return rows, traction


def comparison(folder, target):
    source, traction = signal(folder)
    errors = {key: math.sqrt(mean((float(s[key])-float(t[key]))**2 for s,t in zip(source,target,strict=True)))
              for key in METRICS}
    return dict(first_traction_tick=traction, rmse=errors)


def main():
    from wing_mj import physics, physics_calibrate as cal
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench", type=Path, required=True, help="contains development/validation metered benches")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    development, target_traction = signal(args.bench/"development/gazebo", gazebo=True)
    # Predeclared rule: minimize first 200 unpowered milliseconds of wheel
    # speed RMSE across all four wheels. No route, validation or golden data.
    default = comparison(args.bench/"development/mujoco", development)
    calibration = Path(__file__).resolve().parents[1]/"evidence/gate-b/physics/rubber-4050/calibration.json"
    with calibration.open() as f:
        pad_target = median(json.load(f)["results"]["level"]["depth_mm_median"])
    original_model = physics.model_xml

    def candidate(width, tc):
        physics.TREAD_HALF_FLAT = width
        def model(angle, flat, requested_tc, impedance, tile=None):
            return original_model(angle, flat, tc, impedance, tile)
        physics.model_xml = model
        physics._compiled.cache_clear()

    fits = []
    for width in WIDTHS_M:
        where = args.out/f"{width*1000:g}mm"
        where.mkdir()
        tc = .072
        candidate(width, tc)
        tc *= math.sqrt(pad_target/mean(cal.pad(where)["sag_mm"]))
        candidate(width, tc)
        sag = mean(cal.pad(where)["sag_mm"])
        if not 3 <= sag <= 6:
            raise ValueError(("independent static pad failed", sag))
        run_backend("mujoco", where/"development", True, meter=True)
        fits.append(dict(width_m=width, tc_s=tc, pad_mm=sag,
                         **comparison(where/"development", development)))
    chosen = min(fits, key=lambda r: r["rmse"]["rpm"])
    dump(args.out/"development-fit.json", dict(criterion="minimum four-wheel native RPM RMSE in first 200ms",
        target_traction=target_traction, default=default, candidates=fits, selected=chosen))
    # Only now open the held-out 30 degree request from a different reset.
    validation, heldout_traction = signal(args.bench/"validation/gazebo", gazebo=True)
    candidate(chosen["width_m"], chosen["tc_s"])
    run_backend("mujoco", args.out/"validation", True, validation=True, meter=True)
    result = dict(target_traction=heldout_traction, default=comparison(args.bench/"validation/mujoco", validation),
                  selected=comparison(args.out/"validation", validation))
    dump(args.out/"validation.json", result)
    print(json.dumps(dict(selected=chosen, validation=result), allow_nan=False))


if __name__ == "__main__":
    main()
