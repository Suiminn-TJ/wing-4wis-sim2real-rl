"""CPU-only focused registration, restart and wall-clock checks; never opens physical evaluation data."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from .episode_store import atomic_json,read,sha
from . import focus, focus_protocol as protocol, focus_watch
from .focus_demo import judge
from .focus_eval import cases
from .training_job import assignments,wave_progress


def check(output):
    profile=protocol.config();cfg=profile["training"];out={}
    assert 2*(cfg["demonstrations"]+cfg["dagger_rounds"]*cfg["dagger_episodes_per_round"])+cfg["m1_episodes"]+2*cfg["m2_episodes"]==240
    assert profile["paired_evaluation"]["scenarios"]==[dict(seed=87001+i,layout=("parallel","diagonal")[i%2]) for i in range(4)]
    reserved={e["seed"] for e in read(protocol.PREV)["training"]["held_out"]}|set(range(381001,381013))
    sets=[]
    for seed in protocol.SEEDS:
        for m,n in (("b5",24),("m2",72)):
            a=assignments(seed,m,profile)
            scenes={s["scene_seed"] for s in a}
            assert len(scenes)==n and not scenes&reserved
            assert all(s["slot"]==s["id"]%3 and s["angle"]==-30 for s in a)
            assert all(s["scene_seed"]!=q["scene_seed"] for s,q in zip(a,assignments(seed,m,read(protocol.PREV))))
            sets.append(scenes)
    assert len(set.union(*sets))==sum(map(len,sets))
    assert wave_progress(0,72)==1 and wave_progress(69,72)==0
    assert len(cases({**profile["paired_evaluation"],"bundles":[[m,None if m in protocol.STATIC else 7321] for m in protocol.METHODS]}))==72
    assert len(cases({**profile["paired_evaluation"],"bundles":[[m,s] for m in protocol.METHODS for s in ([None] if m in protocol.STATIC else protocol.SEEDS)]}))==112
    result=judge([dict(success=False,safe_candidates=0,executed_pivots=0,turned_at_least_1_deg=0)]*3)
    assert result["successes"]==result["safe_candidates"]==0 and "passed" not in result
    reg=dict(model_sha256="reviewed",seeds=[381001,381002,381003],layouts=["parallel","diagonal","parallel"],angle=-30)
    reviewed=[dict(seed=seed,layout=layout,qualified=True,elapsed_s=94.0,final_p5_truth_m=.03635,
            final_true_yaw_error_deg=2.,p5_exit="centered_and_released",original_outcome="early_finish")
            for seed,layout in zip(reg["seeds"],reg["layouts"])]
    data=dict(development_only=True,passed=True,cases=reviewed)
    protocol.verify_cases(reg,data,"reviewed")
    for key,val in (("final_p5_truth_m",.050001),("elapsed_s",95.),("final_true_yaw_error_deg",3.01),("p5_exit","halt")):
        changed=[dict(r) for r in reviewed];changed[1][key]=val
        try:protocol.verify_cases(reg,dict(**{**data,"cases":changed}),"reviewed")
        except ValueError:pass
        else:raise AssertionError("failed revised gate criterion was accepted")
    out["truth_gate_boundary"]=dict(accepted_mm=36.35,rejected_mm=50.001,deadline_95_exclusive=True,
                                    old_outcome_does_not_override_new_physical_reassessment=True)
    assert not focus.choose_second(100,100,10,1.20) and focus.choose_second(130,100,10,1.20)
    out.update(train_episodes_per_seed=240,eval_first=72,eval_total_with_second=112,shared_fixed_episodes=32,
               duplicate_new_scenarios=0,old_checkpoints_loaded=0,zero_success_or_pivots_does_not_stop=True)
    with tempfile.TemporaryDirectory(prefix="wing-focus-cpu-") as tmp:
        d=Path(tmp);base=d/"runs";base.mkdir()
        with patch.object(protocol,"RUNS",base):
            site=base/"m2-focus8h-fixture"
            clock=protocol.open_clock(site);t1=protocol.remaining(clock)
            assert protocol.open_clock(site)==clock and protocol.remaining(clock)<=t1
            for path in (base/"m2-5d324254-r2",d/"external"):
                try:protocol.location(path)
                except ValueError:pass
                else:raise AssertionError("old or external directory admitted")
            ancient={**clock,"started_utc_ns":time.time_ns()-int(28801e9)}
            assert protocol.remaining(ancient)==0
            a=site/"link";a.symlink_to(d)
            try:protocol.safe_output(site,a/"oops")
            except ValueError:pass
            else:raise AssertionError("external symlink accepted")
            cmd_dir=d/"commands";env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"}
            focus_watch.commands(cmd_dir,"normal",[[sys.executable,"-c","pass"]],12,env)
            receipt=read(next(cmd_dir.glob("*normal.watch.json")))
            assert receipt["reason"]=="complete" and not focus_watch.sweep(receipt["token"])
            # A detached grandchild ignores TERM; the same scoped guard must reap it too.
            child="import subprocess,signal,sys,time;"+\
                  "signal.signal(signal.SIGTERM,signal.SIG_IGN);"+\
                  "subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)'],start_new_session=True);time.sleep(60)"
            start=time.monotonic()
            try:focus_watch.commands(cmd_dir,"expire",[[sys.executable,"-c",child]],6,env)
            except TimeoutError:pass
            else:raise AssertionError("wall deadline missed")
            receipt=read(next(cmd_dir.glob("*expire.watch.json")))
            assert receipt["reason"] in ("wall-deadline","coordinator-exited") and len(receipt["terminated"])>=2
            assert not focus_watch.sweep(receipt["token"])
            out["deadline_probe_wall_s"]=time.monotonic()-start
            out["reaped_detached_children"]=len(receipt["terminated"])
            # Uncatchable coordinator death closes the private guard pipe.
            script=("import os,sys;from pathlib import Path;from gate_b.learning.focus_watch import commands;"
                    "commands(Path(sys.argv[1]),'crash',[[sys.executable,'-c','import time;time.sleep(60)']],40,dict(os.environ))")
            p=subprocess.Popen([sys.executable,"-B","-c",script,str(cmd_dir)],env=env)
            until=time.monotonic()+8
            while time.monotonic()<until:
                begun=next(cmd_dir.glob("*crash.started.json"),None)
                if begun and focus_watch.sweep(read(begun)["token"]):break
                time.sleep(.05)
            assert begun is not None
            p.kill();p.wait()
            until=time.monotonic()+8
            while time.monotonic()<until and not list(cmd_dir.glob("*crash.watch.json")):time.sleep(.05)
            receipt=read(next(cmd_dir.glob("*crash.watch.json")))
            assert receipt["reason"]=="coordinator-exited" and not focus_watch.sweep(receipt["token"])
            focus_watch.reconcile(cmd_dir)
            assert read(next(cmd_dir.glob("*crash.ended.json")))["recovered_after_crash"]
            out.update(clock_does_not_restart=True,expired_wall_refused=True,orphan_cleanup=True,old_roots_and_symlinks_rejected=True)
    out["role"]="synthetic CPU tests only; no Gazebo or held-out rollout"
    atomic_json(output,out)
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("output",type=Path)
    check(p.parse_args().output)
