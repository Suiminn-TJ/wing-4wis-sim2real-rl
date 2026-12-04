"""Compare same-host PPO throughput, measured 3D fine-tuning and transfer outcomes."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def compare(baseline, curriculum, transfer):
    old = read(baseline)
    planar = read(curriculum/"vector.json")
    native = read(curriculum/"native.json")
    target = read(transfer)
    if (old["episodes"] < 100 or planar["episodes"] != 2565 or native["episodes"] != 285
            or old["episodes"] != sum(row["episodes"] for row in old["waves"])
            or native["episodes"] != sum(row["episodes"] for row in native["waves"])):
        raise ValueError("incomplete PPO budgets")
    old_rate=old["macro_steps_per_s"]
    base=old["extrapolated_2850_wall_s"]
    measured=planar["wall_s"]+native["wall_s"]
    upper=base/native["wall_s"]
    speed=base/measured
    vector=planar["macro_steps_per_s"]/old_rate
    native_rate=sum(row["steps"] for row in native["waves"])/native["wall_s"]
    return dict(baseline_episodes=old["episodes"], baseline_macro_steps_per_s=old_rate,
                baseline_wall_s=old["wall_s"], baseline_extrapolated_2850_wall_s=base,
                vector_episodes=planar["episodes"], vector_device=planar["device"],
                vector_macro_steps_per_s=planar["macro_steps_per_s"],
                vector_macro_steps_with_ppo_per_s=planar["end_to_end_macro_steps_per_s"],
                vector_rollout_speedup=vector, vector_training_speedup=planar["end_to_end_macro_steps_per_s"]/old_rate,
                native_episodes=native["episodes"], native_wall_s=native["wall_s"], native_macro_steps_per_s=native_rate,
                native_macro_step_speedup=native_rate/old_rate,
                measured_rollout_and_updates_wall_s=measured, end_to_end_speedup=speed,
                amdahl_bound_with_measured_native_s=upper, fraction_of_amdahl_bound=speed/upper,
                verified_transfer=target["passed"], transfer=target["comparisons"],
                passed=vector>=100. and speed>=.98*upper and target["passed"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline",type=Path,required=True)
    cli.add_argument("--curriculum",type=Path,required=True)
    cli.add_argument("--transfer",type=Path,required=True)
    args=cli.parse_args()
    report=compare(args.baseline,args.curriculum,args.transfer)
    print(json.dumps(report,allow_nan=False,indent=2))
    raise SystemExit(0 if report["passed"] else 1)
