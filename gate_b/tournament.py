"""Run the registered tournament on the three WSL Gazebo slots, with resumable stage outputs."""
import argparse
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1]
PROTOCOL=PROJECT/"evidence/tournament/protocol.json"
RELEASE=PROJECT/"evidence/tournament/upstream-5d324254/release.json"
DEFAULT_RUN=Path.home()/"wing_tournament_runs/m2-5d324254-r2"
PREVIOUS_RUN=PROJECT/"evidence/tournament/algorithms/teacher-r1-closeout.json"
B5_VARIANTS=("primary","no-steering","no-mask")
M2_VARIANTS=(*B5_VARIANTS,"no-warmstart")


def digest_file(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def immutable_json(path, data):
    if path.exists():
        if json.loads(path.read_text())!=data:
            raise ValueError(f"registered experiment differs: {path}")
        return
    new=path.with_suffix(".writing")
    with new.open("w") as out:
        json.dump(data,out,indent=2,allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    new.replace(path)


def register(root):
    if (root/"superseded.json").is_file():
        raise RuntimeError("this teacher revision was retired; its receipts remain immutable")
    release=json.loads(RELEASE.read_text())
    if not release.get("formal_training_released") or not all(release["checks"].values()):
        raise ValueError("release has not passed")
    for name,h in release["sha256"].items():
        if digest_file(PROJECT/name)!=h:
            raise ValueError(f"signed baseline evidence changed: {name}")
    protocol=json.loads(PROTOCOL.read_text())
    training=protocol["training"]
    seeds=training["seeds"]
    cal=list(range(381001,381013))
    held={r["seed"] for r in training["held_out"]}
    if (held|set(seeds)|set(training["selection_seeds"]))&set(cal):
        raise ValueError("development calibration overlaps a registered seed")
    per_seed=len(B5_VARIANTS)*(training["demonstrations"]+training["dagger_rounds"]*training["dagger_episodes_per_round"])+training["m1_episodes"]+len(M2_VARIANTS)*training["m2_episodes"]
    if per_seed*len(seeds)!=protocol["training_episode_budget"]:
        raise ValueError("training quota mismatch")
    config=dict(baseline="9f5ca4e",release_sha256=digest_file(RELEASE),protocol_sha256=digest_file(PROTOCOL),
        training_route=-30,transfer_only=-40,maximum_worlds=3,training_seeds=seeds,
        teacher_revision=2,prior_training_receipt_sha256=digest_file(PREVIOUS_RUN),prior_three_timeouts_separate=True,
        calibration_seeds=cal,b4_validation_ids=[3,7,11],selection_scenarios=[
            {"seed":s,"layout":("diagonal" if i%2 else "parallel")} for i,s in enumerate(training["selection_seeds"])],
        b5_variants=B5_VARIANTS,m2_variants=M2_VARIANTS,train_episodes_per_seed=per_seed,
        total_training_episodes=per_seed*len(seeds),official_evaluation_episodes=protocol["official_test_episodes"],
        checkpoint_selection=["higher success rate","lower collision+fall rate","lower 135s-capped mean time","final checkpoint on tie"],
        training_initializations_are_paired=True,physical_holdouts_open_after_all_models_frozen=True)
    # JSON arrays must compare identically after a restart.
    immutable_json(root/"registration.json",json.loads(json.dumps(config)))
    return seeds


def verify_execution(root, *, freeze=False):
    """Bind the plant, public policy inputs, physical scoring and deployed implementations."""
    groups={
        "gate_a":"mission.py policy.py ros_sensors.py run.py run.sh",
        "gate_h16":"session.py transport.py units.py",
        "gate_scene":"geometry.py world.py camera.py score.py",
        "gate_b":"actions.py env.py motion_guard.py native.py native_score.py observations.py onboard_pose.py plant.py reward.py safety.py scan.py steering_trace.py tournament_profile.py worker.py verify_native.py evaluation.py",
        "gate_b/planning":"__init__.py model.py fsm.py collect.py fit.py policy.py",
        "gate_b/learning":"deployment.py episode_store.py export.py imitation.py policy.py registered_workers.py run.py smdp_ppo.py training_job.py",
        "gate_b/tournament_eval":"boundary.py bundle.py deployment.py jail.sh native.py run.py server.py",
        "evidence/tournament/upstream-5d324254":"vendor-SHA256SUMS release.json p0/environment.lock",
        "evidence/environment":"sim-prefix-lock.tsv",
        "evidence/tournament":"protocol.json physics-manifest.json selection-protocol.json",
    }
    manifest=root/"execution-lock.json"
    if not freeze and not manifest.is_file():
        raise RuntimeError("this run has no frozen execution source manifest")
    inputs=[Path(folder)/name for folder,names in groups.items() for name in names.split()]
    old=json.loads(manifest.read_bytes()) if manifest.is_file() else None
    git_head=old["git_head"] if old else subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip()
    immutable_json(manifest,dict(git_head=git_head,files={str(n):digest_file(PROJECT/n) for n in inputs},
        teacher_sha256=digest_file(root/"teacher-release.json"),registration_sha256=digest_file(root/"registration.json")))


@contextmanager
def exclusive_slots():
    lock_path=Path.home()/".cache/wing-tournament-slots.lock"
    lock_path.parent.mkdir(exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another tournament stage owns the three slots") from None
        yield lock


def pack_closed_native(directory):
    """Keep the original bytes and verify them before unlinking any closed native stream."""
    for path in sorted(directory.rglob("contacts.csv")):
        dest=path.with_suffix(".csv.gz")
        if not dest.exists():
            tmp=dest.with_suffix(".writing")
            with path.open("rb") as inp,gzip.open(tmp,"wb",compresslevel=2) as out:
                shutil.copyfileobj(inp,out,length=1<<20)
            tmp.replace(dest)
        h=hashlib.sha256()
        with gzip.open(dest,"rb") as inp:
            for block in iter(lambda:inp.read(1<<20),b""):h.update(block)
        result=h.hexdigest()
        if result!=digest_file(path):
            raise IOError(f"native archive verification failed: {path}")
        path.unlink()


class Stages:
    def __init__(self,root,lock):
        self.root=root
        self.lock=lock
        self.logs=root/"commands"
        self.logs.mkdir(exist_ok=True)
        self.env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                  "PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1"}
        self.plans=root/"planning-models"
        self.expert=self.plans/"b4/model.json"

    def commands(self,label,commands):
        stamp=time.time_ns()
        started=time.monotonic()
        processes=[]
        opening=self.logs/f"{stamp}-{label}.started.json"
        arguments=[[str(a) for a in args] for args in commands]
        immutable_json(opening,dict(label=label,start_ns=stamp,supervisor_pid=os.getpid(),
                                    supervisor_start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                                    boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                                    command_arguments=arguments))
        try:
            for index,command in enumerate(commands):
                args=[sys.executable,"-B","-m",*map(str,command)]
                filename=f"{stamp}-{label}-{index}.log"
                with (self.logs/filename).open("xb") as log:
                    process=subprocess.Popen(args,cwd=PROJECT,env=self.env,stdout=log,stderr=subprocess.STDOUT,
                                             pass_fds=(self.lock.fileno(),),start_new_session=True)
                processes.append((process,filename))
                print(f"{label} pid={process.pid} log={filename}",flush=True)
            pending=list(processes)
            failures=[]
            while pending:
                for process,filename in pending.copy():
                    rc=process.poll()
                    if rc is None:continue
                    if rc:failures.append(f"exit={rc}, see {self.logs/filename}")
                    pending.remove((process,filename))
                if pending:time.sleep(1)
            if failures:raise RuntimeError(f"{label}: "+", ".join(failures))
        finally:
            for sig in (signal.SIGTERM,signal.SIGKILL):
                for proc,_ in processes:
                    if proc.poll() is None:
                        try:os.killpg(proc.pid,sig)
                        except ProcessLookupError:pass
                for proc,_ in processes:
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:pass
            record=dict(label=label,start_ns=stamp,wall_s=time.monotonic()-started,
                        logs=[f for _,f in processes],exit_codes=[p.returncode for p,_ in processes],
                        command_arguments=arguments)
            immutable_json(self.logs/f"{stamp}-{label}.json", record)

    def collect(self,kind,dest,extra=()):
        commands=[["gate_b.planning.collect","--kind",kind,"--out",dest,"--slots",3,"--slot",i,*extra]
                  for i in range(3)]
        self.commands(f"{kind}-{dest.name}",commands)
        pack_closed_native(dest)

    @staticmethod
    def fitted(destination, data, kind, seed):
        if not destination.exists():
            return False
        info=json.loads((destination/"fit.json").read_text())
        n=12 if kind=="b4" else 250
        if (info["kind"]!=kind or info["train_seed"]!=seed or info["release_sha256"]!=digest_file(RELEASE)
                or {row["episode"] for row in info["episodes"]}!=set(range(n)) or len(info["episodes"])!=n):
            raise ValueError(f"published fit belongs to a different data allocation: {destination}")
        for row in info["episodes"]:
            ep=data/"episodes"/f"{row['episode']:04d}.npz"
            if digest_file(ep)!=row["sha256"]:raise ValueError(f"sealed physical data changed: {ep}")
        for name,h in info["model_sha256"].items():
            if digest_file(destination/name/"model.json")!=h:raise ValueError("published planner changed")
        return True

    def calibration(self):
        data=self.root/"calibration"
        if self.fitted(self.plans,data,"b4",None):return
        self.collect("b4",data)
        self.commands("fit-b4",[["gate_b.planning.fit","b4","--data",data,"--out",self.plans]])

    def train(self,seeds):
        if not self.expert.is_file():raise RuntimeError("B4 calibration has not finished")
        from .tournament_eval.teacher_check import check
        preflight=self.root/"preflight"
        preflight.mkdir(exist_ok=True)
        checked=next((p.parent for p in sorted(preflight.glob("teacher-r2-*/summary.json"))
                      if json.loads(p.read_bytes())["model_sha256"]==digest_file(self.expert)),None)
        evidence=checked or preflight/f"teacher-r2-{time.time_ns()}"
        check(evidence,self.expert)
        immutable_json(self.root/"teacher-release.json",dict(teacher_sha256=digest_file(self.expert),
            corrected_fit_sha256=digest_file(self.plans/"fit.json"),qa_path=str(evidence.relative_to(self.root)),
            qa_sha256=digest_file(evidence/"summary.json"),prior_three_timeouts_sha256=digest_file(PREVIOUS_RUN)))
        verify_execution(self.root,freeze=True)
        self.env["WING_B4_MANIFEST"]=str(self.expert)
        for seed in seeds:
            for variant in B5_VARIANTS:
                self.learn("b5",seed,variant)
            data=self.root/"m1-data"/str(seed)
            fitted=self.root/"m1-models"/str(seed)
            if not self.fitted(fitted,data,"m1",seed):
                self.collect("m1",data,["--expert",self.expert,"--seed",seed])
                self.commands(f"fit-m1-{seed}",[["gate_b.planning.fit","m1","--data",data,
                    "--expert",self.expert,"--seed",seed,"--out",fitted]])
            for variant in M2_VARIANTS:
                self.learn("m2",seed,variant)

    def learn(self,method,seed,variant):
        verify_execution(self.root)
        dst=self.root/"learning"/method/variant/str(seed)
        cmd=["gate_b.learning.run",method,"--seed",seed,"--variant",variant,"--calibration",self.expert,
             "--out",dst,"--device","cuda"]
        if method=="m2":
            warm_variant="primary" if variant=="no-warmstart" else variant
            cmd+=["--warm",self.root/"learning/b5"/warm_variant/str(seed)]
        self.commands(f"{method}-{variant}-{seed}",[cmd])
        pack_closed_native(dst)

    def selection(self,seeds):
        verify_execution(self.root)
        from .evaluation import METHODS
        from .tournament_selection import prepare, choose
        prepare(self.root,seeds)
        for label in ("final","earlier"):
            bundles=self.root/"candidates"/label
            methods=[m for m in METHODS if (bundles/m).is_dir()]
            self.commands(f"validation-{label}",[["gate_b.tournament_eval.run","--root",self.root/"selection"/label,
                          "--bundles",bundles,"--split","selection","--method",*methods]])
        choose(self.root,seeds)

    def heldout(self):
        verify_execution(self.root)
        from .tournament_selection import verify_freeze
        verify_freeze(self.root)
        freeze=json.loads((self.root/"model-freeze.json").read_text())
        identities={f"{r['method']}/{r['train_seed'] or 'static'}":r["sha256"] for r in freeze["bundles"]}
        evidence=self.root/"deployment"
        evidence.mkdir(exist_ok=True)
        output=next((p for p in sorted(evidence.glob("attempt-*/boundary.json"))
                     if json.loads(p.read_bytes()).get("passed") and
                     json.loads(p.read_bytes()).get("models_sha256")==identities),None)
        if output is None:
            attempt=evidence/f"attempt-{time.time_ns()}"
            cmd=[str(Path.home()/".local/bin/micromamba"),"run","-p",str(Path.home()/".local/wing-sim"),
                 "bash","gate_a/run.sh","--bundles",str(self.root/"bundles"),"--out",str(attempt),"--domain","116"]
            subprocess.run(cmd,cwd=PROJECT,env={**self.env,"WING_SIM_ENTRY":"gate_b.tournament_eval.boundary"},check=True)
            output=attempt/"boundary.json"
        result=json.loads(output.read_bytes())
        if not result["passed"] or result["models_sha256"]!=identities:
            raise RuntimeError("deployment isolation not verified for every frozen bundle")
        immutable_json(evidence/"verified.json",{"path":str(output.relative_to(self.root)),"sha256":digest_file(output)})
        world=PROJECT/"build/gate-scene/gate-minus40.world"
        if not world.exists():
            cmd=[str(Path.home()/".local/bin/micromamba"),"run","-p",str(Path.home()/".local/wing-sim"),
                 "python","-B","-m","gate_scene.world","--angle","-40","--output",str(world)]
            subprocess.run(cmd,cwd=PROJECT,env=self.env,check=True)
        self.commands("heldout",[["gate_b.tournament_eval.run","--root",self.root/"heldout",
                                 "--bundles",self.root/"bundles","--split","heldout"]])
        pack_closed_native(self.root/"heldout")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("register","calibration","train","selection","heldout","report","all"))
    parser.add_argument("--root",type=Path,default=DEFAULT_RUN)
    args=parser.parse_args()
    root=args.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_slots() as lock:
        seeds=register(root)
        stages=Stages(root,lock)
        if args.stage=="register":
            print(root/"registration.json")
            return
        if args.stage in ("all","calibration"):stages.calibration()
        if args.stage in ("all","train"):stages.train(seeds)
        if args.stage in ("all","selection"):stages.selection(seeds)
        if args.stage in ("all","heldout"):stages.heldout()
        if args.stage in ("all","report"):
            from .tournament_report import write_report
            write_report(root)
            if args.stage=="all":
                from .tournament_archive import archive
                print(archive(root,commit=True),flush=True)



if __name__=="__main__":
    main()
