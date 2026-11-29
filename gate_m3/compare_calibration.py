"""Join independent calibration runs and test physical ordering at matched conditions."""
import argparse
import json
from pathlib import Path

from gate_b.tournament_profile import digest
from .physical import PROFILES, WHEELS, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs, sources = {}, {}
    for directory in args.dirs:
        source = directory / "measured.json"
        summary = json.loads(source.read_bytes())
        pair = (summary["wheel_mu"], summary["physical_rpm"])
        if pair in runs:
            raise ValueError(f"duplicate {pair}")
        runs[pair] = summary
        sources[key(*pair)] = digest(source.read_bytes())
    if set(runs) != set(PROFILES):
        raise ValueError("six signed physical combinations required")
    checks = {}
    for a,b in (((1.,50.),(.55,50.)), ((.55,50.),(.30,50.)), ((1.,25.),(.30,25.))):
        checks[f"traction_{key(*a)}>{key(*b)}"] = (
            runs[a]["measured_traction_mu"] > runs[b]["measured_traction_mu"])
    for a,b in (((1.,50.),(1.,35.)), ((1.,35.),(1.,25.)), ((.30,50.),(.30,25.))):
        for w in WHEELS:
            checks[f"steering_{w}_{key(*a)}>{key(*b)}"] = (
                runs[a]["steering"][w]["p95_rpm"] > runs[b]["steering"][w]["p95_rpm"])
    report = dict(passed=all(checks.values()) and all(r["checks_passed"] for r in runs.values()),
                  checks=checks, measured_json_sha256=sources, runs={})
    for pair, r in runs.items():
        report["runs"][key(*pair)] = {field:r[field] for field in (
            "wheel_mu","physical_rpm","measured_traction_mu","four_tire_ground_fraction",
            "mean_vertical_N","com_a_y_mps2","crest_roll_deg","steering","checks_passed")}
    with args.out.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(report["passed"], args.out)


if __name__ == "__main__":
    main()
