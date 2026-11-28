"""Registration and admission for the independent eight-hour tournament."""
import json
import os
from pathlib import Path
import time

from .episode_store import atomic_json, read, sha

PROJECT=Path(__file__).resolve().parents[2]
RUNS=Path.home()/"wing_tournament_runs"
SCHEMA="wing-focus-8h-v1"
SEEDS=(7321,9413)
METHODS=("B1","B2","B3","B4","B5","M1","M2","M1-no-residual","M2-no-steer")
STATIC=METHODS[:4]
PREV=PROJECT/"evidence/tournament/protocol.json"
RELEASE=PROJECT/"evidence/tournament/upstream-5d324254/release.json"
BOOT=Path("/proc/sys/kernel/random/boot_id")
HOURS=8*3600
PATCH_GATE=PROJECT/"evidence/focused-inspection/repair-02/offline-gate.json"
PRIOR_BATCH=PROJECT/"evidence/milestone2-focus-tournament/m2-focus8h-01/receipts"


def location(root):
    root=Path(root).absolute()
    if root!=root.resolve() or root.parent!=RUNS or not root.name.startswith("m2-focus8h-"):
        raise ValueError("choose a fresh direct WSL run directory named m2-focus8h-*")
    return root


def config(repaired=True):
    # Read only the pre-existing scenario registration, never its outcome files.
    registered=read(PREV)["training"]["held_out"]
    keep=[]
    for item in registered:
        if sum(r["layout"]==item["layout"] for r in keep)<2:
            keep.append(item)
        if len(keep)==4:break
    if len({r["seed"] for r in keep})!=4 or {r["layout"] for r in keep}!={"parallel","diagonal"}:
        raise ValueError("frozen paired evaluation scenario registration changed")
    protocol=dict(schema=SCHEMA,wall_limit_s=HOURS,maximum_slots=3,training_route=-30,transfer_only=-40,
        terminal_acceptance=dict(p1_true_position_m=.030,p1_true_heading_deg=3.,p1_true_dwell_s=.5,
            p1_max_wheel_rpm=.5,p5_public_position_m=.008,p5_true_position_m=.050,
            p5_true_heading_deg=3.,p5_true_dwell_s=.5,p5_max_wheel_rpm=.5,p5_h16_exit="centered_and_released",
            true_p5_mm="native planar distance at the exact terminal stamp for every physical attempt, including early_finish"),
        methods=list(METHODS),training=dict(seeds=list(SEEDS),demonstrations=12,dagger_rounds=4,
            dagger_episodes_per_round=3,m1_episodes=48,m2_episodes=72,selection_seeds=[],held_out=keep),
        m1_scene_base=5400000,training_scene_namespace=6888,episodes_per_seed=240,
        first_demonstration_batch=3,demonstration_gate=False,paired_evaluation=dict(routes=[-30,-40],scenarios=keep,
            checkpoints="final only",decision="fixed before any held-out access"),
        eval_episode_wall_floor_s=75,second_seed_margin=1.20,finish_reserve_s=120,
        previous_protocol_sha256=sha(PREV))
    if repaired:
        protocol["repair_revision"]="focused-02"
        protocol["training"]["bc_sampling"]="episode cap and stage/action balancing; see offline gate"
        protocol["paired_evaluation"]["decision"]="paired repeat of the four previously inspected scenarios per route; final checkpoints"
    return protocol


def remaining(clock):
    now=time.time_ns()
    if now<clock["started_utc_ns"]:raise RuntimeError("wall clock precedes registered start")
    elapsed=(now-clock["started_utc_ns"])*1e-9
    if BOOT.read_text().strip()==clock["boot"]:
        elapsed=max(elapsed,time.clock_gettime(time.CLOCK_BOOTTIME)-clock["start_boottime_s"])
    return max(0.,HOURS-elapsed)


def open_clock(root):
    root=location(root)
    root.mkdir(exist_ok=True)
    path=root/"clock.json"
    if not path.exists():
        if any(root.iterdir()):raise ValueError("new focus root already contains unregistered files")
        atomic_json(path,dict(schema=SCHEMA,root=str(root),started_utc_ns=time.time_ns(),
            start_boottime_s=time.clock_gettime(time.CLOCK_BOOTTIME),boot=BOOT.read_text().strip()))
    clock=read(path)
    if clock["schema"]!=SCHEMA or clock["root"]!=str(root):raise ValueError("clock belongs to another batch")
    return clock


def bound(root):
    root=location(root)
    p=read(root/"focus-protocol.json")
    release=read(root/"teacher-release.json")
    if p!=config("offline_gate_sha256" in release) or release["protocol_sha256"]!=sha(root/"focus-protocol.json"):
        raise ValueError("focused preregistration changed")
    if (release["schema"]!=SCHEMA or release["root"]!=str(root)
            or sha(Path(release["model"]))!=release["model_sha256"]
            or sha(Path(release["development_root"])/"score.json")!=release["score_sha256"]
            or sha(Path(release["development_root"])/"score-policy.json")!=release["score_policy_sha256"]
            or sha(Path(release["development_root"])/"source-lock.json")!=release["development_sources_sha256"]):
        raise ValueError("frozen focused expert or development receipt changed")
    if "offline_gate_sha256" in release and sha(PATCH_GATE)!=release["offline_gate_sha256"]:
        raise ValueError("signed offline qualification changed")
    if remaining(read(root/"clock.json"))<=0:raise TimeoutError("8h campaign deadline reached")
    return p,release


def frozen(root,name,value):
    path=root/name
    if path.exists():
        if read(path)!=value:raise ValueError(f"frozen value differs: {path}")
    else:atomic_json(path,value)


def verify_cases(reg,score,model_sha):
    required=[381001,381002,381003]
    if not score.get("development_only") or not score.get("passed"):
        raise ValueError("three physical B4 development cases must pass the P5 50 mm reassessment")
    if reg["model_sha256"]!=model_sha or reg["seeds"]!=required or reg["angle"]!=-30:
        raise ValueError("reviewed teacher or development scenarios changed")
    cases=score["cases"]
    if [row["seed"] for row in cases]!=required or [row["layout"] for row in cases]!=reg["layouts"]:
        raise ValueError("three complete physical case receipts in registered order are required")
    for row in cases:
        if not (row["qualified"] and 0<row["elapsed_s"]<95 and 0<=row["final_p5_truth_m"]<=.050
                and 0<=row["final_true_yaw_error_deg"]<=3 and row["p5_exit"]=="centered_and_released"):
            raise ValueError("development case missed an approved final physical criterion")


def verify_patch(dev, model):
    """Bind a corrected controller to its own offline qualification and the original physical evidence."""
    prior=read(PRIOR_BATCH/"teacher-release.json")
    for name,key in (("score.json","score_sha256"),("source-lock.json","development_sources_sha256"),
                     ("score-policy.json","score_policy_sha256")):
        if sha(dev/name)!=prior[key]:
            raise ValueError(f"original physical gate changed: {name}")
    gate=read(PATCH_GATE)
    if (not gate["passed"] or gate["model_sha256"]!=sha(model)
            or gate["prior_teacher_sha256"]!=prior["model_sha256"]
            or sha(model.parent/"timing.json")!=sha(dev/"bundles/B4/static/timing.json")):
        raise ValueError("offline release is not for this expert and calibration")
    for name,expected in {**gate["sources"],**gate["checks"]}.items():
        if sha(PROJECT/name)!=expected:
            raise ValueError(f"corrected execution or offline evidence changed: {name}")
    return gate


def verify_inputs(dev,model,calibration):
    from gate_b.tournament import Stages
    from gate_b.planning import load_expert
    from gate_b.tournament_eval.bundle import verify
    dev=Path(dev).resolve(strict=True);model=Path(model).resolve(strict=True)
    calibration=Path(calibration).resolve(strict=True)
    expected_dev=RUNS/"m2-focus-dev"/"three-seeds-02-p5-truth50-v1"
    if dev!=expected_dev.resolve() or not any(model.is_relative_to(RUNS/name) for name in ("m2-focus-dev","m2-repair-dev")):
        raise ValueError("use the focused P5 50 mm development reassessment and registered B4 fit")
    from gate_b.tournament_eval.p5_rescore import verify as verify_reassessment
    reg=read(dev/"registration.json")
    score=read(dev/"score.json")
    patched=sha(model)!=reg["model_sha256"]
    correction=verify_patch(dev,model) if patched else None
    if not patched and verify_reassessment(dev)!=score:
        raise ValueError("independent physical reassessment disagrees with its receipt")
    verify_cases(reg,score,reg["model_sha256"])
    required_policy=dict(schema="wing-p5-truth50-v1",p1_truth_m=.03,p5_truth_m=.05,public_p5_m=.008,
                         true_yaw_deg=3.,stopped_rpm=.5,dwell_s=.5,exclusive_elapsed_s=95.,
                         requires_centered_and_released=True)
    policy=read(dev/"score-policy.json")
    if any(policy.get(k)!=value for k,value in required_policy.items()):
        raise ValueError("development reassessment used a different scoring policy")
    manifest=dev/"bundles/B4/static/manifest.json"
    b=verify(manifest,"B4",None)
    if sha(manifest.parent/b["entry"])!=reg["model_sha256"]:raise ValueError("archived B4 weights differ from physical gate")
    fitdir=model.parent.parent
    if not Stages.fitted(fitdir,calibration,"b4",None):raise ValueError("the twelve signed calibration episodes are incomplete")
    load_expert(model)
    lockfile=dev/"source-lock.json"
    lock=read(lockfile)
    for expected in ("gate_b/plant.py","gate_b/onboard_pose.py","gate_b/scan.py","gate_b/planning/policy.py"):
        if expected not in lock["source_sha256"]:raise ValueError(f"missing execution source lock {expected}")
    for name,expected in lock["source_sha256"].items():
        path=(PROJECT/name).resolve(strict=True)
        if correction:expected=correction["sources"].get(name,expected)
        if not path.is_relative_to(PROJECT) or sha(path)!=expected:raise ValueError(f"registered execution source changed: {name}")
    physical=read(RELEASE)
    if not all(physical.get(k) for k in ("physical_pass","p0_pass","formal_training_released")) or not all(physical["checks"].values()):
        raise ValueError("signed physical/P0 verification is required")
    for name,expected in physical["sha256"].items():
        if sha(PROJECT/name)!=expected:raise ValueError(f"physical release evidence changed: {name}")
    src=read(PROJECT/"evidence/tournament/upstream-5d324254/final-build.json")
    for name,expected in {**src["binary_sha256"],**src["source_sha256"]}.items():
        if sha(PROJECT/name)!=expected:raise ValueError(f"signed SDK/build changed: {name}")
    original=RUNS/"m2-focus-dev"/"three-seeds-02"/"score.json"
    measured=read(original)
    elapsed=[row["elapsed_s"] for row in score["cases"]]
    if (len(measured["cases"])!=3 or any(abs(a-b["elapsed_s"])>1e-7 for a,b in zip(elapsed,measured["cases"]))
            or measured["wall_s"]<=0):
        raise ValueError("physical developer throughput must use the original measured cases")
    return dict(**({"offline_gate_sha256":sha(PATCH_GATE),"development_model_sha256":reg["model_sha256"]} if patched else {}),
        schema=SCHEMA,development_root=str(dev),original_score_sha256=sha(original),
        physical_reference_wall_s=measured["wall_s"],physical_reference_sim_s=sum(elapsed),
        model=str(model),model_sha256=sha(model),fit_sha256=sha(fitdir/"fit.json"),calibration=str(calibration),
        score_sha256=sha(dev/"score.json"),score_policy_sha256=sha(dev/"score-policy.json"),development_sources_sha256=sha(lockfile),
        deployment_sha256=correction["deployment_sha256"] if patched else sha(manifest),physical_release_sha256=sha(RELEASE))


def admit(root,dev,model,calibration):
    root=location(root)
    inputs=verify_inputs(dev,model,calibration)
    frozen(root,"focus-protocol.json",config("offline_gate_sha256" in inputs))
    frozen(root,"teacher-release.json",dict(**inputs,root=str(root),protocol_sha256=sha(root/"focus-protocol.json")))


def safe_output(root,path):
    path=Path(path).absolute()
    if path!=path.resolve() or not path.is_relative_to(location(root)):
        raise ValueError("focused artifacts must stay inside this run")
    return path
