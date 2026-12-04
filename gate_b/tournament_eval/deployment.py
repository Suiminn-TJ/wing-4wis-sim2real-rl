"""Launch all deployment types with identical public stdin and read-only mounts."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from gate_b.learning.deployment import JailedActor
from .bundle import HISTORY_ABI,ROOT,beneath,verify,sha

HERE=Path(__file__).resolve().parent


class TournamentActor(JailedActor):
    def __init__(self,manifest,method,train,probe=None,*,audit_path=None,allow_probe=False):
        spec=verify(manifest,method,train,allow_probe=allow_probe)
        self.directory=TemporaryDirectory(prefix="wing-tournament-actor-")
        self.proc=None
        try:
            temp=Path(self.directory.name)
            root=temp/"root";root.mkdir()
            app=temp/"app";app.mkdir()
            bundle=app/"bundle";bundle.mkdir()
            shutil.copyfile(manifest,bundle/"manifest.json")
            for name in spec["files"]:
                payload=bundle/name
                payload.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(beneath(manifest.parent,name),payload)
            verify(bundle/"manifest.json",method,train,allow_probe=allow_probe)
            shutil.copyfile(HERE/"server.py",app/"server.py")
            allowed=[]
            planner_root=ROOT
            if spec["kind"]=="planning":
                allowed=["gate_b/planning/__init__.py","gate_b/planning/model.py","gate_b/planning/policy.py","gate_b/planning/fsm.py",
                         "gate_b/native.py","gate_b/observations.py","gate_b/actions.py","gate_b/onboard_pose.py",
                         "build/gate-b/libgate_allocator.so","vendor/chassis_sdk/config/chassis.rk3588.yaml"]
                from gate_b.archived_planner import public_tree
                planner_root=public_tree(json.loads((bundle/spec["entry"]).read_bytes()))
                for name in allowed:
                    dest=app/name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(planner_root/name,dest)
            if probe is not None:
                (app/"probe.json").write_text(json.dumps(probe)+"\n")
                shutil.copyfile(ROOT/"gate_a/isolation_probe.py",app/"probe.py")
            if probe is not None or audit_path is not None:
                (app/"leaf-audit.json").write_text(json.dumps({"path":str(audit_path or probe["scorer_path"])})+"\n")
            cmd=["/usr/bin/unshare","--user","--map-root-user","--net","--ipc","--mount","--pid","--fork",
                 "--kill-child","/bin/bash",str(HERE/"jail.sh"),str(root),str(app)]
            self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,
                                       env=dict(PATH="/usr/bin:/bin",LANG="C.UTF-8"))
            self.ready=self.receive()
            self.public_width=148 if spec["abi"]==HISTORY_ABI else 100
            if (self.ready.get("method")!=method or self.ready.get("kind")!=spec["kind"] or not self.ready["read_only"]
                    or self.ready["public_width"]!=self.public_width or self.ready["net"]==os.readlink("/proc/self/ns/net") or self.ready["ipc"]==os.readlink("/proc/self/ns/ipc")):
                raise RuntimeError("policy isolation handshake did not match release")
            self.identity=dict(manifest_sha256=sha(manifest),source_sha256={p:sha(planner_root/p) for p in allowed},
                               jail_sha256=sha(HERE/"jail.sh"),server_sha256=sha(HERE/"server.py"))
        except BaseException:
            self.close()
            raise


def abi_negatives(actor):
    frame={"public":[0.]*actor.public_width,"masks":[True]*7}
    cases={k:"error" in actor.request({**frame,k:value}) for k,value in (("critic",[1.]*4),("score",1.),
           ("odom",[0.]*3),("dynamic_tf",{}),("leaf_score",0.),("seed",1),("layout","diagonal"),("route_angle",-30))}
    cases["empty_mask"]="error" in actor.request({**frame,"masks":[False]*7})
    cases["wrong_history_width"]="error" in actor.request({**frame,"public":frame["public"][:-1]})
    if not all(cases.values()):raise RuntimeError("policy accepted forbidden input")
    return cases
