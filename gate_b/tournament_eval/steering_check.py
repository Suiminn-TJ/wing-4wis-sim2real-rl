"""Independent short Mode 5 scorer regression on the signed, original -30 degree entry."""
import argparse
import json
from pathlib import Path

from gate_b.steering_trace import verify
from gate_b.worker import make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = make_env(slot=0, angle=-30, run_root=root, limit_s=3., training=False, steering_trace=True)
    try:
        env.reset(seed=381101, options={"layout":"parallel"})
        while True:
            _, _, done, truncated, info = env.step(5)
            if done or truncated:
                break
        epoch = env.packet["generation"]
        eng = env.driver.out
    finally:
        env.close()
    replay = verify(eng/"steering.csv", epoch[1], info["physics"])
    if (truncated or info["reason"] != "timeout" or replay["control_intervals"] != 150
            or not replay["raw_comparable_intervals"]):
        raise RuntimeError("short B2 probe did not produce comparable real commands")
    data = dict(source="development only, real Gazebo Mode 5", route=-30, seed=381101,
                generation=epoch, trace=str((eng/"steering.csv").relative_to(root)), replay=replay)
    (root/"check.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    main()
