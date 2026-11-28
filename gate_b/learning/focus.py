"""Run and resume the focused eight-hour tournament inside one isolated WSL directory."""
import argparse
import time
import os
import signal
import subprocess
import sys
from pathlib import Path

from .episode_store import atomic_json, read, sha
from .focus_protocol import (METHODS, PROJECT, RELEASE, SEEDS, STATIC, admit, bound, config, frozen,
                             location, open_clock, remaining, safe_output)
from .focus_watch import commands, reconcile


def cmd(module,*args):
    return [sys.executable,"-B","-m",module,*map(str,args)]


def source_lock(root):
    paths=[]
    for name in ("gate_a","gate_b","gate_scene","gate_h16"):
        paths.extend(p for p in (PROJECT/name).rglob("*.py") if "__pycache__" not in p.parts)
    paths.extend(PROJECT/p for p in ("gate_a/run.sh","gate_b/tournament_eval/jail.sh","evidence/tournament/physics-manifest.json"))
    locked={str(p.relative_to(PROJECT)):sha(p) for p in paths}
    frozen(root,"execution-lock.json",dict(files=locked,teacher_sha256=sha(root/"teacher-release.json"),
                                          protocol_sha256=sha(root/"focus-protocol.json")))


def prepare_runtime(root, release):
    from .focus_protocol import PATCH_GATE
    from .episode_store import synced_replace

    if "offline_gate_sha256" not in release:
        return
    frozen(root, "offline-gate.json", read(PATCH_GATE))
    checks=read(PATCH_GATE)["checks"]
    for name, digest in checks.items():
        receipt=root/"repair-checks"/Path(name).name
        if not receipt.exists():
            synced_replace(receipt,lambda f:f.write((PROJECT/name).read_bytes()))
        if sha(receipt)!=digest:
            raise ValueError(f"offline receipt copy differs: {name}")
    lock=root/"environment.lock"
    if not lock.exists():
        packages=subprocess.check_output([sys.executable,"-B","-m","pip","freeze","--local"])
        synced_replace(lock,lambda f:f.write(packages))
    worlds={}
    for angle in (-30,-40):
        path=PROJECT/f"build/gate-scene/gate-minus{abs(angle)}.world"
        if not path.exists():
            subprocess.run([sys.executable,"-B","-m","gate_scene.world","--angle",str(angle),"--output",str(path)],cwd=PROJECT,check=True)
        worlds[str(angle)]=sha(path)
    if worlds!=read(PATCH_GATE)["worlds"]:
        raise ValueError("simulator world differs from the qualified registration")
    if not (root/"reproduction.json").exists():
        baseline=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip()
        frozen(root,"reproduction.json",dict(baseline_git=baseline,branch="phase2/focused-inspection",
               venv=sys.prefix,gazebo_env=str(Path.home()/".local/wing-sim"), environment_lock_sha256=sha(lock),
               formal_root=str(root), protocol_sha256=sha(root/"focus-protocol.json"),worlds=worlds,
               resume_command=f"{sys.executable} -B -m gate_b.learning.focus run {root}"))


def training_job(root,method,variant,seed):
    import torch
    from .run import run
    from .training_job import assignments
    protocol,release=bound(root)
    if seed not in protocol["training"]["seeds"] or method not in ("b5","m2") or variant not in ("primary","no-steering"):
        raise ValueError("unknown focused learning job")
    if not torch.cuda.is_available():raise RuntimeError("the registered CUDA device is unavailable")
    out=safe_output(root,root/"learning"/method/variant/str(seed))
    warm=(safe_output(root,root/"learning/b5"/variant/str(seed)) if method=="m2" else None)
    job=dict(method=method,variant=variant,seed=seed,angle=-30,source="gazebo",device="cuda",focus_root=str(root),
             expert_loader="gate_b.planning:load_expert",calibration=release["model"],calibration_sha256=release["model_sha256"],
             calibration_fit_sha256=release["fit_sha256"],release_sha256=sha(root/"teacher-release.json"),
             protocol_sha256=sha(root/"focus-protocol.json"),code_sha256=sha(root/"execution-lock.json"),
             warm=str(warm) if warm else None)
    return run(out,job,assignments(seed,method,protocol))


def fitted(root,release,seed):
    dest=root/"m1-models"/str(seed)
    data=root/"m1-data"/str(seed)
    if not (dest/"fit.json").is_file():return False
    fit=read(dest/"fit.json")
    if (fit["kind"]!="m1" or fit["train_seed"]!=seed or fit["release_sha256"]!=sha(RELEASE)
            or fit["focus_protocol_sha256"]!=sha(root/"focus-protocol.json")
            or fit["focus_teacher_release_sha256"]!=sha(root/"teacher-release.json")
            or len(fit["episodes"])!=48 or {r["episode"] for r in fit["episodes"]}!=set(range(48))):
        raise ValueError("M1 must use exactly the preregistered 48 focused trajectories")
    if fit["training_expert_sha256"]!=release["model_sha256"]:
        raise ValueError("M1 fit used a different training expert")
    for row in fit["episodes"]:
        if sha(data/"episodes"/f'{row["episode"]:04d}.npz')!=row["sha256"]:raise ValueError("M1 trajectory changed")
    for method in ("m1","m1-no-residual"):
        if sha(dest/method/"model.json")!=fit["model_sha256"][method]:raise ValueError("M1 deployment changed")
    return True


def complete_learning(root,method,variant,seed):
    out=safe_output(root,root/"learning"/method/variant/str(seed))
    if not (out/"training.json").is_file():return False
    n=24 if method=="b5" else 72
    reg=read(out/"registration.json"); done=read(out/"training.json")
    asset="dagger" if method=="b5" else "m2"
    weights=done["artifacts"][asset]
    if not (reg["focus_root"]==str(root) and reg["quota"]==n and reg["source"]=="gazebo"
            and done["episodes"]==list(range(n)) and done["seed"]==seed and done["variant"]==variant and done["method"]==method
            and done["registration_sha256"]==sha(out/"registration.json") and done["ledger_sha256"]==sha(out/"episodes.jsonl")
            and weights["episodes"]==n and sha(out/weights["onnx"])==weights["onnx_sha256"] and sha(out/weights["zip"])==weights["zip_sha256"]):
        raise ValueError("focused final weights are inconsistent with their real episode receipts")
    return True


def eval_reserve(root,protocol,release,episodes):
    # Only real world startup, physics and teardown inform reserve; offline reassessment time is irrelevant.
    rate=release["physical_reference_wall_s"]/release["physical_reference_sim_s"]
    marginal=max(protocol["eval_episode_wall_floor_s"],135.*rate*1.10)
    return episodes*marginal+protocol["finish_reserve_s"]


def seed_ready(root,release,seed):
    return (all(complete_learning(root,m,v,seed) for m in ("b5","m2") for v in ("primary","no-steering"))
            and fitted(root,release,seed))


def train_seed(root,protocol,release,seed,call,reserve):
    for variant in ("primary","no-steering"):
        if not complete_learning(root,"b5",variant,seed):
            call(f"b5-{variant}-{seed}",[cmd(__name_cli,"job",root,"b5",variant,seed)],reserve)
    if not fitted(root,release,seed):
        data=root/"m1-data"/str(seed); dest=root/"m1-models"/str(seed)
        args=["--expert",release["model"],"--seed",seed,"--focus-root",root]
        call(f"m1-collect-{seed}",[cmd("gate_b.planning.collect","--kind","m1","--out",data,
                                        "--slots",3,"--slot",i,*args) for i in range(3)],reserve)
        call(f"m1-fit-{seed}",[cmd("gate_b.planning.fit","m1","--data",data,"--out",dest,*args)],reserve)
        if not fitted(root,release,seed):raise RuntimeError("incomplete M1 fit")
    for variant in ("primary","no-steering"):
        if not complete_learning(root,"m2",variant,seed):
            call(f"m2-{variant}-{seed}",[cmd(__name_cli,"job",root,"m2",variant,seed)],reserve)
    if not seed_ready(root,release,seed):raise RuntimeError("missing final learning checkpoint")


__name_cli="gate_b.learning.focus"


def freeze_bundles(root,protocol,release,seeds):
    from gate_b.tournament_eval.bundle import publish
    src=Path(release["model"]).parent.parent
    fits=read(src/"fit.json")["model_sha256"]
    pairs=[]; hashes={}
    def add(m,s,model):
        path=publish(root/"bundles",m,s,model)
        pairs.append([m,s]);hashes[str(path.relative_to(root))]=sha(path)
    for m in STATIC:
        model=None if m in ("B1","B2") else src/m.lower()/"model.json"
        if model is not None and sha(model)!=fits[m.lower()]:raise ValueError("frozen baseline planner changed")
        add(m,None,model)
    for s in seeds:
        for m in METHODS:
            if m in STATIC:continue
            if m in ("M1","M1-no-residual"):model=root/"m1-models"/str(s)/m.lower()/"model.json"
            else:
                group="b5" if m=="B5" else "m2"
                variant="no-steering" if m=="M2-no-steer" else "primary"
                model=root/"learning"/group/variant/str(s)/("dagger.onnx" if m=="B5" else "m2.onnx")
            add(m,s,model)
    plan=dict(**protocol["paired_evaluation"],bundles=pairs,sha256=hashes,full_initializations=list(seeds))
    frozen(root,"evaluation-freeze.json",plan)
    return plan


def stage_summary(root,state,**details):
    path=root/"status.json"
    previous=read(path) if path.exists() else {}
    data={key:value for key,value in previous.items() if key not in ("detail","remaining_s","reserved_s")}
    data.update(phase=state,updated_utc_ns=time.time_ns(),**details)
    atomic_json(path,data)


def choose_second(remaining_s,first_wall_s,eval_s,margin):
    return first_wall_s>0 and remaining_s>=margin*first_wall_s+eval_s


def campaign(root,clock,dev=None,model=None,calibration=None):
    from .focus_eval import report
    if not (root/"teacher-release.json").exists():
        if not all((dev,model,calibration)):raise ValueError("first launch requires --development, --model, --calibration")
        admit(root,dev,model,calibration)
    protocol,release=bound(root)
    reconcile(root/"commands")
    for supplied,key in ((dev,"development_root"),(model,"model"),(calibration,"calibration")):
        if supplied and str(supplied.resolve())!=release[key]:raise ValueError("resume inputs changed")
    source_lock(root)
    prepare_runtime(root,release)
    env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
         "PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1","WING_B4_MANIFEST":release["model"]}
    env.pop("WING_REPAIR_TRACE",None)
    # Native evaluation also writes steering.csv for B2 through its normal entry.
    def call(label,argv,reserve=0):
        budget=remaining(clock)-reserve
        if budget<5:raise TimeoutError(f"reserved deadline reached before {label}")
        stage_summary(root,label,remaining_s=remaining(clock),reserved_s=reserve)
        commands(root/"commands",label,argv,budget,env)
    if not (root/"evaluation-freeze.json").exists():
        seeds=[]
        for i,seed in enumerate(SEEDS):
            n_eval=72 if i==0 else 112
            reserve=eval_reserve(root,protocol,release,n_eval)
            marker=root/f"initialization-{seed}.started.json"
            end=root/f"initialization-{seed}.complete.json"
            if i and not marker.exists():
                one=read(root/f"initialization-{SEEDS[0]}.complete.json")
                permitted=choose_second(remaining(clock),one["wall_s"],reserve,protocol["second_seed_margin"])
                if not (root/"second-seed-decision.json").exists():
                    frozen(root,"second-seed-decision.json",dict(admit=permitted,
                        first_wall_s=one["wall_s"],eval_reserve_s=reserve,remaining_s_at_decision=remaining(clock)))
                if not read(root/"second-seed-decision.json")["admit"]:break
            if not marker.exists():atomic_json(marker,dict(seed=seed,started_utc_ns=time.time_ns()))
            if not end.exists():
                try:train_seed(root,protocol,release,seed,call,reserve)
                except TimeoutError as e:
                    stage_summary(root,"training-reserve-reached",stopped_seed=seed,detail=str(e));break
                atomic_json(end,dict(seed=seed,episodes=240,wall_s=(time.time_ns()-read(marker)["started_utc_ns"])*1e-9))
            if not seed_ready(root,release,seed):raise RuntimeError("completed initialization lost a receipt")
            seeds.append(seed)
        plan=freeze_bundles(root,protocol,release,seeds)
    else:plan=read(root/"evaluation-freeze.json")
    if not (root/"focused-statistics.json").exists():
        try:call("paired-evaluation",[cmd(__name_cli,"evaluate",root)],protocol["finish_reserve_s"])
        except TimeoutError as e:stage_summary(root,"evaluation-time-limited",detail=str(e))
    result=report(root,plan)
    enough=result["complete"] and len(plan["full_initializations"])>=1
    stage_summary(root,"completed" if enough else "partial-at-limit",evaluation=result,
                  total_elapsed_s=protocol["wall_limit_s"]-remaining(clock))
    return 0 if enough else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("run");p.add_argument("root",type=Path);p.add_argument("--development",type=Path)
    p.add_argument("--model",type=Path);p.add_argument("--calibration",type=Path)
    q=sub.add_parser("job");q.add_argument("root",type=Path);q.add_argument("method",choices=("b5","m2"))
    q.add_argument("variant",choices=("primary","no-steering"));q.add_argument("seed",type=int)
    q=sub.add_parser("evaluate");q.add_argument("root",type=Path)
    sub.add_parser("plan")
    q=sub.add_parser("verify",help="validate admission data only; never creates a run or starts the clock")
    for name in ("development","model","calibration"):q.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    os.chdir(PROJECT)
    if args.action=="plan":
        import json
        print(json.dumps(config(),indent=2));return 0
    if Path(sys.prefix).resolve()!=(Path.home()/".local/wing-rl").resolve():parser.error("use ~/.local/wing-rl/bin/python")
    if args.action=="verify":
        import json
        from .focus_protocol import verify_inputs
        print(json.dumps(verify_inputs(args.development,args.model,args.calibration),indent=2))
        return 0
    root=location(args.root)
    if args.action=="job" or args.action=="evaluate":
        from .focus_watch import TOKEN
        if not os.environ.get(TOKEN):parser.error("launch physical stages through the time-limited campaign")
        if args.action=="job":training_job(root,args.method,args.variant,args.seed)
        else:
            from .focus_eval import run_cases
            bound(root);run_cases(root,read(root/"evaluation-freeze.json"))
        return 0
    from gate_b.tournament import exclusive_slots
    # Open the clock once under the cross-campaign lock; further resumes retain its origin.
    if root.is_dir() and (root/"status.json").is_file() and read(root/"status.json").get("phase")=="completed":
        plan=read(root/"evaluation-freeze.json")
        if (root/"focused-statistics.json").is_file() and read(root/"evaluation-coverage.json")["complete"] and plan["full_initializations"]:
            return 0
    if not (root/"clock.json").exists():
        if not args.development or not args.model or not args.calibration:
            parser.error("initial admission needs --development, --model and --calibration")
        if not read(args.development/"score.json").get("passed"):
            raise RuntimeError("the focused three-case physical gate has not passed; formal clock unopened")
    with exclusive_slots():
        clock=open_clock(root)
        if remaining(clock)<5:
            stage_summary(root,"eight-hour-limit",remaining_s=remaining(clock));return 2
        def interrupt(*_):raise TimeoutError("absolute focused wall-time limit")
        def stop(*_):raise KeyboardInterrupt("campaign interrupted")
        signal.signal(signal.SIGALRM,interrupt)
        signal.signal(signal.SIGTERM,stop)
        signal.setitimer(signal.ITIMER_REAL,max(.001,remaining(clock)-3))
        try:
            return campaign(root,clock,args.development,args.model,args.calibration)
        except BaseException as e:
            stage_summary(root,"stopped",detail=f"{type(e).__name__}: {e}",remaining_s=remaining(clock))
            raise
        finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    raise SystemExit(main())
