"""Source-domain registration. Identities are independent of process completion order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/sim2sim"
RUN = Path.home() / "wing_mujoco_runs" / "sim2sim-01"
FIT_SEEDS = (386761, 591832, 745319)
ANGLES = (-30, -40)
PROFILES = ("nominal", "friction", "steer", "delay", "extreme")
FIT_METHODS = ("B5", "M1", "M1-no-residual", "M2", "M2-no-steer")
TEACHER = ROOT/"evidence/milestone3-final/bundles/B4/static/model.json"


def seed_for(*parts):
    label = "/".join(map(str, ("wing-sim2sim-v1", *parts)))
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "big") & 0x7fffffff


def training_case(fit, stream, index):
    seed = seed_for("train", fit, stream, index)
    dr = np.random.default_rng(seed_for("dose", fit, stream, index))
    mu, rpm, ms = sample_training_domain(dr)
    return dict(seed=seed, angle=-30, layout=("parallel","diagonal")[index%2], mu=mu, steer_rpm=rpm, delay_ms=ms)


def sample_training_domain(rng):
    # Include dry controls and individually severe exposures. Hold out a volume
    # around the simultaneous extreme, not just one floating-point coordinate.
    if rng.random()<.10:
        return 1.,50.,0
    while True:
        mu = float(rng.uniform(.30,1.))
        rpm = float(rng.uniform(25.,50.))
        delay = int(rng.choice([0,20,40,60,80]))
        if not (mu<=.40 and rpm<=30. and delay>=60):
            return mu,rpm,delay


def validation_cases():
    cases=[]
    for i in range(16):
        rng=np.random.default_rng(seed_for("validation-dose",i))
        mu,rpm,delay=sample_training_domain(rng)
        cases.append(dict(seed=seed_for("validation",i),angle=-30,layout=("parallel","diagonal")[i%2],
                          mu=mu,steer_rpm=rpm,delay_ms=delay))
    return cases


def target_cases():
    cases=[]
    for angle in ANGLES:
        for layout in ("parallel","diagonal"):
            flip=np.random.default_rng(seed_for("target-doses",angle,layout)).integers(2,size=3)
            for i in range(2):
                seed=seed_for("unseen-gazebo",angle,layout,i)
                cases.append(dict(seed=seed,angle=angle,layout=layout,
                    fields=dict(nominal=[1.,50,0],friction=[(.3,.55)[i^flip[0]],50,0],
                                steer=[1.,(25,35)[i^flip[1]],0],delay=[1.,50,(40,80)[i^flip[2]]],
                                extreme=[.30,25,80])))
    return cases


def freeze(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_bytes())!=value:
            raise ValueError(f"changed registration {path}")
    else:
        with path.open("x") as f:
            json.dump(value,f,indent=2,allow_nan=False);f.write("\n")


def memory_kib():
    return int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))


def main():
    import os
    # Budget 1.5 GiB per physics worker until measured, leave 3 GiB for host
    # services/learner. A live per-wave check stops admitting on pressure.
    workers=max(1,min(6,len(os.sched_getaffinity(0))//2,(memory_kib()-3*1024**2)//(1536*1024)))
    source=dict(archive="f5b92390c29ddd800c200f8929e4251906992ee9",sdk="5d324254",
      train_seeds=list(FIT_SEEDS),train_angle=-30,validation=validation_cases(),
      teacher_sha256=hashlib.sha256(TEACHER.read_bytes()).hexdigest(),
      dr=dict(friction=[.30,1.],servo_rpm=[25,50],one_way_delay_ms=[0,20,40,60,80],
              withheld="mu<=0.40 AND steer_rpm<=30 AND delay_ms>=60",dry_control_probability=.10),
      training=dict(B5={"budget":500,"demonstrations":100,"dagger_rounds":4,"episodes_per_round":100},
          M1={"budget":600,"validation_fraction":.25,"no_residual_shares_data_and_value":True},
          M2={"minimum":500,"maximum":1000,"batch_episodes":20,"validation_every":100,
              "variants":["primary","no_steering"],"kl_initial":.1,"jsrl_initial_decisions":6}),
      selection="Use MuJoCo validation only. Select by qualified successes, then capped-time IQM. "
                "After 500 episodes stop PPO if three validation checkpoints improve neither success count nor time by at least 2 s. "
                "At maximum budget report a non-plateau honestly.",
      calibration=dict(integration_s=.001, control_s=.02, static_sag_m=[.003,.006],
        support_min_each=.99, max_event_delta_s=.06, max_common_trace_horizontal_rms_m=.03,
        max_common_trace_endpoint_m=.05,max_option_time_delta_s=.30,
        note="Relative trajectories are aligned at takeover, same acquisition epoch. Report absolute displacement too. "
             "Use the physical gates before training. Do not match the Gazebo policy outcome by tuning on target seeds."),
      target_policy="No updates or model selection using target trajectories.",max_workers=int(workers),reserve_kib=2*1024**2)
    # Stable registrations also allow restarts when free host memory changes.
    source_file=OUT/"source-protocol.json"
    if source_file.exists():
        source["max_workers"]=json.loads(source_file.read_bytes())["max_workers"]
    freeze(source_file,source)
    target=target_cases()
    ids={c["seed"] for c in target}
    previous=json.loads((ROOT/"evidence/milestone3-final/registration.json").read_bytes())
    assert len(ids)==len(target) and not ids.intersection(s[2] for s in previous["scenarios"])
    assert not ids.intersection(c["seed"] for c in validation_cases())
    assert all(training_case(fit,k,i)["seed"] not in ids for fit in FIT_SEEDS for k in ("B5","M1","M2") for i in range(1000))
    freeze(OUT/"target-protocol.json",dict(scenarios=target,fits=list(FIT_SEEDS),bootstrap=10000,bootstrap_seed=1911405,
        methods=["B2","B3","B4","B5-archived",*FIT_METHODS],source_only_checkpoint_selection=True,
        representatives="First registered -30 parallel seed, nominal and friction. Use the same disturbance case for all four timelines. "
                        "Best M1/M2 initialization chosen on source validation before observing target outcomes.",
        failure_cap_s=135.,max_concurrent_worlds=3))
    print("registered",workers,"workers;",len(target),"paired target scenes")


if __name__=="__main__":
    main()
