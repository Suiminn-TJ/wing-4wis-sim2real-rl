"""Frozen nominal ingress sequence. Run with the host-side Gym interpreter."""
import argparse
import json
from pathlib import Path

from gate_b.worker import make_env

ACTIONS = (5, 5, 5, 5, 0, 5, 5)
SEED = 483021


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    with make_env(0, -30, run_root=args.out, training=False) as env:
        obs, _ = env.reset(seed=SEED, options={"layout": "parallel"})
        for serial, requested in enumerate(ACTIONS, 1):
            mask = env.action_masks()
            if not mask[requested]:
                raise RuntimeError(f"pre-registered choice {serial}/{requested} is masked: {mask}")
            obs, reward, done, truncated, info = env.step(requested)
            m = info["physics"]
            records.append(dict(serial=serial, action=requested, mask_before=mask.tolist(),
                                elapsed_s=info["elapsed_s"], tau_s=info["tau_s"],
                                active_s=m["option_active_s"], end=m["option_end"],
                                full_steps=m["native_four_wheel_steps"], native_steps=m["native_scored_steps"],
                                public_steer_rad=env.packet["public"]["angles"],
                                public_wheel_rpm=env.packet["public"]["rpm"]))
            if truncated or done:
                raise RuntimeError(f"short sequence ended early at {serial}: {info['reason']}")
    import gzip
    tape, = args.out.rglob("controls.jsonl.gz")
    with gzip.open(tape, "rt") as f:
        for line in f:
            tick = json.loads(line)
            record = records[tick["serial"] - 1]
            record.update(true_pose=tick["true_pose"], true_min_clearance_m=min(
                record.get("true_min_clearance_m", float("inf")), tick["true_clearance_m"]))
    result = dict(route=-30, seed=SEED, layout="parallel", actions=ACTIONS, events=records)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
