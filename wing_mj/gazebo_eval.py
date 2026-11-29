"""Run one registered zero-shot target case on the archived Gazebo runtime, in this fork."""
import argparse
import json
import os
from pathlib import Path

from gate_b.tournament_eval.run import work_case
from gate_b.tournament_eval.bundle import locate, verify, sha

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "evidence/sim2sim/target-protocol.json"
ARCHIVED = ROOT / "evidence/milestone3-final/bundles"
STATIC = {"B2", "B3", "B4"}


def registered_case(run_root, bundles, method, train_seed, scenario_seed, condition, slot):
    """Per-process target runner; the caller reserves slot 0, 1, or 2 for the entire call."""
    protocol = json.loads(PROTOCOL.read_text())
    if method not in protocol["methods"] or slot not in range(protocol["max_concurrent_worlds"]):
        raise ValueError("unregistered method or slot")
    if method in STATIC or method == "B5-archived":
        if train_seed is not None:
            raise ValueError("archived method needs no new training seed")
        deployed_method, deployed_fit = ("B5", 7321) if method == "B5-archived" else (method, None)
        releases = ARCHIVED
    else:
        if train_seed not in protocol["fits"]:
            raise ValueError("unregistered training initialization")
        deployed_method, deployed_fit, releases = method, train_seed, Path(bundles).resolve()
    scene, = [s for s in protocol["scenarios"] if s["seed"] == scenario_seed]
    mu, rpm, delay = scene["fields"][condition]
    manifest = locate(releases, deployed_method, deployed_fit)
    verify(manifest, deployed_method, deployed_fit)
    release = json.loads((PROTOCOL.parent / "target-release.json").read_text())
    entry = release["artifacts"][method]
    expected = entry["archive_sha256"] if train_seed is None else entry[str(train_seed)]["manifest_sha256"]
    if expected != sha(manifest) or sha(PROTOCOL) != release["target_protocol_sha256"]:
        raise ValueError("model or target conditions differ from the pre-target release")
    case = dict(method=deployed_method, train_seed=deployed_fit, route_angle=scene["angle"],
                layout=scene["layout"], seed=scenario_seed)
    # This tape belongs to the private scorer; it is never mounted into the actor jail.
    sample = next(s for s in protocol["scenarios"] if s["angle"] == -30 and s["layout"] == "parallel")
    annotated = (scenario_seed == sample["seed"] and condition in {"nominal","friction"}
                 and method in {"B2","B4","M1","M2"})
    env = dict(WING_M3_MU=str(mu), WING_M3_STEER_RPM=str(rpm), WING_GATE_DELAY_MS=str(delay),
               WING_SIM2SIM_TRACE="1" if annotated else "0")
    previous = {k: os.environ.get(k) for k in env}
    root = Path(run_root).resolve()
    area = root / condition / method
    try:
        os.environ.update(env)
        ledger = area / "ledger.jsonl"
        sealed = []
        if ledger.exists():
            import fcntl
            with ledger.open() as f:
                fcntl.flock(f,fcntl.LOCK_SH)
                sealed = [r for r in map(json.loads,f) if r["reason"] != "infrastructure_error"
                          and all(r.get(k)==v for k,v in case.items())]
        if len(sealed)>1:
            raise ValueError("multiple final outcomes for the same frozen case")
        row = (json.loads((area / sealed[0]["trace"]).read_bytes()) if sealed
               else work_case(area,case,slot,releases))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    trial = (area / row["trace"]).parent
    release_hash = sha(manifest)
    deployment = json.loads((trial / "deployment.json").read_text())
    if deployment["identity"]["manifest_sha256"] != release_hash:
        raise RuntimeError("sealed attempt used different weights")
    attest, = trial.glob("engine-*/physics-attestation.json")
    if not json.loads(attest.read_text())["validated"]:
        raise RuntimeError("missing Gazebo physical attestation")
    trace = list(trial.glob("engine-*/controls.jsonl.gz")) if annotated else []
    if annotated and len(trace) != 1:
        raise RuntimeError("representative trial lacks a scorer tape")
    if method == "M2-no-steer":
        hidden = (*range(8), *range(52,56), *range(68,72), *range(84,88))
        with (trial / "decisions.jsonl").open() as file:
            for line in file:
                event = json.loads(line)
                if event["op"] == "request" and any(event["public"][i] != 0. for i in hidden):
                    raise RuntimeError("steering reached the ablated deployed actor")
    record = dict(row, method=method, train_seed=train_seed, deployed_fit=deployed_fit,
                  scenario_seed=scenario_seed, condition=condition, mu=mu, steer_rpm=rpm,
                  delay_ms=delay, protocol_sha256=sha(PROTOCOL), release_sha256=release_hash,
                  trace=str((area / row["trace"]).relative_to(root)),
                  controls=str(trace[0].relative_to(root)) if trace else None,
                  decisions_log=str((trial / "decisions.jsonl").relative_to(root)))
    dest = trial / "sim2sim.json"
    if dest.exists() and json.loads(dest.read_text()) != record:
        raise RuntimeError("cannot reuse a case with changed target identity")
    dest.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True, type=Path)
    p.add_argument("--bundles", required=True, type=Path)
    p.add_argument("--method", required=True)
    p.add_argument("--train-seed", type=int)
    p.add_argument("--scenario-seed", required=True, type=int)
    p.add_argument("--condition", required=True)
    p.add_argument("--slot", required=True, type=int)
    args = p.parse_args()
    print(json.dumps(registered_case(**vars(args)), allow_nan=False))


if __name__ == "__main__":
    main()
