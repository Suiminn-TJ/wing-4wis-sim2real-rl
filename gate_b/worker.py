"""Run each simulator under a worker-specific lifetime guard, including its ROS launch group."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
OWNER="WING_B_PLANT_OWNER"
RESTART_REASON="previous_session_release_timeout"


def owned_processes(marker, sig=None):
    """Use a pidfd before checking ownership so PID reuse cannot redirect a signal."""
    found=[]
    match=os.fsencode(f"{OWNER}={marker}")
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        fd=None
        try:
            if entry.stat().st_uid!=os.getuid():
                continue
            pid=int(entry.name)
            fd=os.pidfd_open(pid)
            if match not in (entry/"environ").read_bytes().split(b"\0"):
                continue
            found.append(pid)
            if sig is not None:
                signal.pidfd_send_signal(fd,sig)
        except (FileNotFoundError,PermissionError,ProcessLookupError):
            continue
        finally:
            if fd is not None:
                os.close(fd)
    return found


def guard(read_end, marker):
    # Only the SB3 worker holds the pipe's writer. EOF also arrives after worker SIGKILL.
    with os.fdopen(read_end,"rb",buffering=0) as pipe:
        while pipe.read(1):
            pass
    # micromamba, xvfb-run, the plant and the separate ROS launch session inherit this token.
    # The cohort supervisor's run-wide marker is independent of this single-worker cleanup.
    for sig,grace in ((signal.SIGTERM,2.),(signal.SIGKILL,2.)):
        if not owned_processes(marker,sig):
            return
        deadline=time.monotonic()+grace
        while time.monotonic()<deadline:
            if not owned_processes(marker):
                return
            time.sleep(.1)
    survivors=owned_processes(marker,signal.SIGKILL)
    if survivors:
        raise RuntimeError(f"could not reap simulator worker processes {survivors}")


class RemotePlant:
    def __init__(self,slot,angle,run_root):
        if not 0<=slot<3:raise ValueError("slots are 0 to 2")
        self.slot=slot
        self.angle=angle
        self.run_root=Path(run_root).resolve()
        self.run_root.mkdir(parents=True,exist_ok=True)
        self._start(self._fresh_path())

    def _fresh_path(self):
        return self.run_root/f"engine-{self.slot}-{uuid.uuid4().hex}"

    def _start(self,out):
        self.out=out
        self.log=(self.out.parent/(self.out.name+".log")).open("x")
        self.proc=None
        self.guard=None
        self.closed=False
        self.pending=bytearray()
        read_end,self.lifetime=os.pipe()
        cmd=[str(Path.home()/".local/bin/micromamba"),"run","-p",str(Path.home()/".local/wing-sim"),
             "bash","gate_a/run.sh","--domain",str(108+self.slot),"--angle",str(self.angle),"--out",str(self.out)]
        try:
            try:
                self.guard=subprocess.Popen(
                    ["/usr/bin/python3","-IBS",__file__,"--guard",str(read_end),self.out.name],
                    pass_fds=(read_end,),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=self.log,
                    start_new_session=True,env={"PATH":"/usr/bin:/bin"})
            finally:
                os.close(read_end)
            self.proc=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=self.log,bufsize=0,start_new_session=True,
                env={**os.environ,"WING_SIM_ENTRY":"gate_b.plant",OWNER:self.out.name})
            if self._reply(100)!={"ready":True}:
                raise ValueError("invalid simulator handshake")
        except BaseException:
            self._finish(False)
            raise

    def _reply(self,seconds):
        deadline=time.monotonic()+seconds
        while True:
            end=self.pending.find(b"\n")
            if end>=0:
                line=bytes(self.pending[:end+1])
                del self.pending[:end+1]
                if line.startswith(b"{"):
                    return json.loads(line)
                self.log.write(line.decode(errors="replace"))
                continue
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise TimeoutError(f"simulator reply timeout. See {self.log.name}")
            if not select.select([self.proc.stdout],[],[],remaining)[0]:
                continue
            block=os.read(self.proc.stdout.fileno(),65536)
            if not block:
                raise EOFError(f"simulator process closed. See {self.log.name}")
            self.pending.extend(block)

    def request(self,msg):
        if self.closed:
            raise RuntimeError("simulator worker already closed")
        try:
            self.proc.stdin.write((json.dumps(msg,allow_nan=False)+"\n").encode())
            reply=self._reply(100)
            if "restart_required" in reply and (msg["op"]!="reset" or reply["restart_required"]!=RESTART_REASON
                    or not isinstance(reply.get("previous"),dict)):
                raise RuntimeError(f"invalid simulator recovery response to {msg['op']}: {reply}")
            return reply
        except BaseException:
            self._finish(False)
            raise

    def _recovery_record(self, row):
        # Multiple independent slots may discover a release failure at the same time.
        with (self.run_root/"reset-recovery.jsonl").open("a") as log:
            fcntl.flock(log,fcntl.LOCK_EX)
            log.write(json.dumps(row,allow_nan=False)+"\n")
            log.flush()
            os.fsync(log.fileno())

    def reset(self,seed,options):
        request=dict(op="reset",seed=seed,options=options)
        started=time.monotonic()
        reply=self.request(request)
        if "restart_required" not in reply:
            return reply
        new_path=self._fresh_path()
        audit=dict(slot=self.slot,old_engine=str(self.out),new_engine=str(new_path),seed=seed,
                   options=options,source_reason=RESTART_REASON,first_reset_wall_s=time.monotonic()-started)
        stage="record_source_failure"
        retry_detail=None
        try:
            self._recovery_record(dict(audit,state="release_timeout",previous=reply["previous"]))
            stage="reap_previous"
            self._finish(True)
            if owned_processes(self.out.name):
                raise RuntimeError("previous simulator tree survived cleanup")
            stage="start_new_world"
            self._start(new_path)
            stage="repeat_reset"
            recovered=self.request(request)
            if "restart_required" in recovered:
                retry_detail=recovered["previous"]
                raise RuntimeError("the single release-timeout recovery allowance was exhausted")
            stage="validate_fresh_observation"
            from .observations import require_ready
            require_ready(recovered["ready"],recovered["public"]["t"])
            epoch=recovered["generation"]
            if (not isinstance(epoch,list) or len(epoch)!=2 or not isinstance(epoch[0],str)
                    or epoch[0]==reply["previous"].get("world_id") or epoch!=recovered["ready"]["generation"]
                    or recovered["score"]["outcome"] is not None):
                raise RuntimeError("restarted simulator returned an unqualified reset")
            self._recovery_record(dict(audit,state="recovered",new_generation=recovered["generation"],
                                       wall_s=time.monotonic()-started))
            return recovered
        except BaseException as exc:
            try:
                self._recovery_record(dict(audit,state="failed",stage=stage,reason=repr(exc),
                                           retry_previous=retry_detail,wall_s=time.monotonic()-started))
            finally:
                self._finish(False)
            raise

    def advance(self,action,pivot,deadline):
        return self.request(dict(op="step",a=int(action),pivot=list(pivot),deadline=deadline))

    def _finish(self,graceful):
        if self.closed:
            return
        self.closed=True
        try:
            if self.proc:
                if graceful and self.proc.poll() is None:
                    try:
                        self.proc.stdin.write(b'{"op":"close"}\n')
                    except BrokenPipeError:
                        pass
                self.proc.stdin.close()
                if graceful:
                    try:self.proc.wait(timeout=25.)
                    except subprocess.TimeoutExpired:pass
        finally:
            os.close(self.lifetime)
            try:
                if self.guard and self.guard.wait(timeout=10.)!=0:
                    raise RuntimeError(f"simulator cleanup failed. See {self.log.name}")
            finally:
                if self.proc:
                    self.proc.stdout.close()
                    try:self.proc.wait(timeout=1.)
                    except subprocess.TimeoutExpired:
                        # Popen still owns this unreaped direct child, even if exec cleared its environment.
                        self.proc.kill()
                        self.proc.wait(timeout=3.)
                self.log.close()

    def close(self):
        self._finish(True)


def make_env(slot=0,angle=-30,seed=None,run_root=None,**kwargs):
    from .env import GateBEnv
    root=Path(run_root or ROOT/"build/gate-b/workers")
    return GateBEnv(RemotePlant(slot,angle,root),**kwargs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--guard",required=True,type=int)
    p.add_argument("worker_marker")
    a=p.parse_args()
    guard(a.guard,a.worker_marker)
