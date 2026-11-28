"""Worker reset protocol regression. All engines below are local fixtures, with no ROS/Gazebo processes."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .tournament_profile import MANIFEST,digest
from .worker import RESTART_REASON,RemotePlant


class Fixture(RemotePlant):
    def __init__(self,root):
        self.starts=[]
        self.steps=[]
        self.resets=[]
        self.releases=False
        self.wrong_profile=False
        self.ends=None
        super().__init__(1,-30,root)

    def _start(self,out):
        self.out=out
        self.starts.append(out)
        self.closed=False
        out.mkdir()
        mark={"validated":not self.wrong_profile,"domain":109,"manifest_sha256":digest(MANIFEST.read_bytes())}
        (out/"physics-attestation.json").write_text(json.dumps(mark))

    def _finish(self,graceful):
        self.closed=True

    def request(self,r):
        engine=self.out.name
        generation=[engine,len(self.resets)+1]
        if r["op"]=="reset":
            self.resets.append((engine,r["seed"],r["options"]))
            if self.releases:
                self.releases=False
                return dict(restart_required=RESTART_REASON,previous=dict(world_id=engine))
            fresh=dict(generation=generation,source_generation=generation,after_t=.9,cloud_t=1.,imu_t=1.,
                       joint_t=[1.]*8,finite_xyz=4)
            return dict(public={"t":1.},generation=generation,ready=fresh,score={"outcome":None})
        self.steps.append(r["a"])
        reason,exiting,phase=self.ends if self.ends else (None,False,"drive")
        return dict(public={"t":3.},generation=self.episode["generation"],score={"outcome":reason},
                    metrics=dict(option_end=reason,p5_exit_in_progress=exiting,h16_phase=phase))


def rejected(call,error=RuntimeError):
    try:
        call()
    except error:
        return
    raise AssertionError("operation unexpectedly succeeded")


def check():
    passed={}
    with TemporaryDirectory() as tmp,patch("gate_b.worker.owned_processes",return_value=[]):
        base=Path(tmp)
        for name,outcome,p5,phase,retire in (
                ("h16_fault","h16_fault",False,"blocked",True),("p5_precedence","off_wing",True,"fault_hold",True),
                ("normal_timeout","timeout",False,"drive",False),("timeout_while_centering","timeout",True,"set_steering",False),
                ("normal_collision","collision",False,"drive",False)):
            fixture=Fixture(base/name)
            old=fixture.reset(202,{"layout":"parallel"})
            fixture.ends=(outcome,p5,phase)
            assert fixture.advance(5,(0,0),3.)["score"]["outcome"]==outcome
            assert len(fixture.starts)==1
            witness=Path(fixture.terminal["record"])
            row=json.loads(witness.read_text())
            assert row["generation"]==old["generation"] and row["seed"]==202 and row["outcome"]==outcome
            rejected(lambda:fixture.advance(0,(0,0),3.))
            new=fixture.reset(254,{"layout":"diagonal"})
            assert len(fixture.starts)==1+retire and fixture.resets[-1][1:]==(254,{"layout":"diagonal"})
            assert (old["generation"][0]!=new["generation"][0])==retire
            assert witness.is_file() and fixture.terminal is None
            if retire:
                audit=[json.loads(line) for line in (fixture.run_root/"reset-recovery.jsonl").read_text().splitlines()]
                assert [e["state"] for e in audit]==["retire_after_business_terminal","recovered"]
                assert audit[-1]["source_reason"]=="settled_business_terminal" and audit[-1]["physics_attestation_sha256"]
            passed[name]=True
        live=Fixture(base/"live")
        live.reset(3,{})
        live.advance(4,(1,1),8.)
        live.releases=True
        rejected(lambda:live.reset(3,{}))
        assert len(live.starts)==1
        passed["no_recovery_after_live_step"]=True
        absent=Fixture(base/"absent")
        absent.releases=True
        rejected(lambda:absent.reset(3,{}))
        assert len(absent.starts)==1
        passed["no_recovery_before_first_episode"]=True
        for name in ("edited_terminal","wrong_new_profile","legacy_release_after_terminal"):
            f=Fixture(base/name)
            f.reset(9,{"layout":"parallel"})
            f.ends=("timeout" if name.startswith("legacy") else "h16_fault",False,"blocked")
            f.advance(1,(0,0),3.)
            if name=="edited_terminal":
                Path(f.terminal["record"]).write_text("{}")
                rejected(lambda:f.reset(9,{}))
                assert len(f.starts)==1
            elif name=="wrong_new_profile":
                f.wrong_profile=True
                rejected(lambda:f.reset(9,{}))
                assert len(f.starts)==2 and len(f.resets)==1
            else:
                f.releases=True
                f.reset(8,{"layout":"parallel"})
                assert len(f.starts)==2 and f.resets[-2][1:]==f.resets[-1][1:]==(8,{"layout":"parallel"})
            passed[name]=True
    return passed


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    path=parser.parse_args().out
    results=check()
    with path.open("x") as f:
        json.dump(dict(checks=results,worker_sha256=digest(Path(__file__).with_name("worker.py").read_bytes()),
                       scope="No ROS, Gazebo or hardware process; injected RPC and simulated attestation"),f,indent=2)
        f.write("\n")
    print(f"{len(results)} worker lifecycle checks passed")
