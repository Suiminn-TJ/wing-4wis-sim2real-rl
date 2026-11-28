"""Reap only one focused command's token, including workers in separate Gazebo sessions."""
import argparse
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import uuid

from .episode_store import atomic_json

TOKEN="WING_FOCUS_COHORT"


def sweep(token, sig=None):
    target=f"{TOKEN}={token}".encode()
    found=[]
    for pid in os.listdir("/proc"):
        if not pid.isdigit():continue
        f=None
        try:
            f=os.pidfd_open(int(pid))
            if target not in (Path("/proc")/pid/"environ").read_bytes().split(b"\0"):continue
            found.append(int(pid))
            if sig is not None:signal.pidfd_send_signal(f,sig)
        except (FileNotFoundError,PermissionError,ProcessLookupError):pass
        finally:
            if f is not None:os.close(f)
    return found


def watch(fd,token,deadline,utc_deadline,receipt):
    # A private pipe closes on coordinator crash or SIGKILL, independent of shell lifetime.
    with os.fdopen(fd,"rb",buffering=0) as src:
        outcome="wall-deadline"
        while True:
            left=min(deadline-time.clock_gettime(time.CLOCK_BOOTTIME),utc_deadline-time.time())
            if left<=0:break
            if select.select([src],[],[],min(1.,left))[0]:
                outcome="complete" if src.read(1)==b"D" else "coordinator-exited"
                break
    found=sweep(token,signal.SIGTERM)
    if found:
        until=time.monotonic()+2
        while time.monotonic()<until and sweep(token):time.sleep(.1)
        sweep(token,signal.SIGKILL)
    atomic_json(receipt,dict(token=token,reason=outcome,terminated=found,ended_utc_ns=time.time_ns()))



def reconcile(directory):
    """Reap a crashed coordinator's old cohort before handing slots to a new attempt."""
    from .episode_store import read
    for path in sorted(directory.glob("*.started.json")):
        stem=path.name.removesuffix(".started.json")
        if (directory/(stem+".ended.json")).exists():continue
        token=read(path)["token"]
        owned=sweep(token,signal.SIGTERM)
        if owned:
            end=time.monotonic()+2
            while time.monotonic()<end and sweep(token):time.sleep(.1)
            sweep(token,signal.SIGKILL)
            until=time.monotonic()+1
            while time.monotonic()<until and sweep(token):time.sleep(.05)
            if sweep(token):raise RuntimeError("a previous focused cohort could not exit")
        atomic_json(directory/(stem+".ended.json"),dict(completed=False,recovered_after_crash=True,terminated=owned,
                   ended_utc_ns=time.time_ns(),watch=stem+".watch.json"))


def commands(directory,label,argv,seconds,env):
    if seconds<=4:raise TimeoutError(f"no wall time left for {label}")
    directory.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    stem=f"{time.time_ns()}-{label}"
    guard_path=directory/(stem+".watch.json")
    start=time.monotonic(); deadline=time.clock_gettime(time.CLOCK_BOOTTIME)+seconds-3
    utc_deadline=time.time()+seconds-3
    r,w=os.pipe()
    watchdog=subprocess.Popen([sys.executable,"-B","-m","gate_b.learning.focus_watch",str(r),token,str(deadline),str(utc_deadline),str(guard_path)],
                               pass_fds=(r,),start_new_session=True,env=env)
    os.close(r)
    children=[]
    atomic_json(directory/(stem+".started.json"),dict(label=label,token=token,argv=argv,
        started_utc_ns=time.time_ns(),time_budget_s=seconds))
    ok=False
    try:
        for i,cmd in enumerate(argv):
            with (directory/f"{stem}-{i}.log").open("xb") as log:
                child=subprocess.Popen(cmd,env={**env,TOKEN:token},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(child)
        while True:
            if watchdog.poll() is not None or time.clock_gettime(time.CLOCK_BOOTTIME)>=deadline or time.time()>=utc_deadline:
                raise TimeoutError(f"wall limit for {label}")
            codes=[p.poll() for p in children]
            if any(c not in (None,0) for c in codes):
                raise RuntimeError(f"{label} stopped, subprocess exit codes {codes}; see {directory}/{stem}-*.log")
            if all(c==0 for c in codes):break
            time.sleep(.4)
        ok=True
    finally:
        try:
            if ok:
                try:os.write(w,b"D")
                except BrokenPipeError:pass
        finally:os.close(w)
        watchdog.wait(timeout=5)
        for child in children:
            child.wait(timeout=3)
        atomic_json(directory/(stem+".ended.json"),dict(label=label,completed=ok,
             wall_s=time.monotonic()-start,ended_utc_ns=time.time_ns(),watch=guard_path.name))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fd",type=int);p.add_argument("token");p.add_argument("deadline",type=float);p.add_argument("utc_deadline",type=float);p.add_argument("receipt",type=Path)
    a=p.parse_args();watch(a.fd,a.token,a.deadline,a.utc_deadline,a.receipt)
