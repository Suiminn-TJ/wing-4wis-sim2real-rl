"""Rerun the six archived cases with missing native RPM in a separate 2909484 source export."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys


def decoded_hash(path):
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="isolated git archive of 2909484 with its original allocator library")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--slot", type=int, choices=range(5), default=4)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    root = args.output.resolve()
    sys.path.insert(0, str(source))
    from wing_mj import fast_campaign as campaign
    from wing_mj.fast_early import inspect
    from wing_mj.protocol import RUN

    if root == RUN.resolve() or RUN.resolve() in root.parents or source == root or source in root.parents:
        raise ValueError("replay output must be separate from the archived sources and formal results")
    report_dir = source / "evidence/sim2sim/fast"
    audit = json.loads((report_dir / "early-finish-audit.json").read_bytes())
    targets = [row for row in audit["rows"] if row["p5_qualified"] is None]
    if len(targets) != 6:
        raise ValueError("expected exactly six archived cases with missing wheel RPM")
    archived = RUN / "fast-target"
    original_simulate = campaign.simulate
    def traced_simulate(*args):
        os.environ["WING_SIM2SIM_TRACE"] = "1"
        return original_simulate(*args)
    campaign.simulate = traced_simulate
    for old in targets:
        key = old["method"], old["train_seed"], old["scenario_seed"], old["condition"]
        campaign.execute(key, root, args.slot)
        matches = [record for p in (root / old["condition"] / old["method"]).glob("attempts/*/attempt-*/sim2sim.json")
                   if (record := campaign.read(p))["train_seed"] == old["train_seed"]
                   and record["scenario_seed"] == old["scenario_seed"]]
        row, = matches
        new_native = (root / row["trace"]).parent / campaign.read((root / row["trace"]).parent / "native-window.json")["source"]
        row["controls"] = str((new_native.parent / "controls.jsonl.gz").relative_to(root))
        if row["reason"] in ("success", "early_finish"):
            new = inspect(root, row)
        else:
            new = {"reason": row["reason"], "p5_qualified": None}
        old_native = archived / old["native_source"]
        identical = decoded_hash(new_native) == decoded_hash(old_native)
        result = dict(key=list(key), original_native_hash=old["native_sha256"],
                      new_native=str(new_native), identical_native_csv=identical,
                      original_p5_qualified=None, repeated_case=new,
                      min_clearance_m=row["min_clearance_m"], outcome=row["reason"])
        path = (root / row["trace"]).parent / "missing-rpm-replay.json"
        campaign.dump(path, result)
        print(key, row["reason"], "matching native trace", identical,
              "independent P5 replay", new["p5_qualified"], file=sys.stderr, flush=True)
        if row["min_clearance_m"] < .05 or row["reason"] in ("collision", "off_wing"):
            raise RuntimeError(f"archived-case rerun breached safety at {path}")

if __name__ == "__main__":
    main()
