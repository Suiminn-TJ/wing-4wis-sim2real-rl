"""Run an ONNX actor with the same namespace boundary used by the Gate A policy."""
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile


class JailedActor:
    def __init__(self, graph, probe=None):
        graph=Path(graph).resolve(strict=True)
        here=Path(__file__).resolve().parent
        self.directory=tempfile.TemporaryDirectory(prefix="wing-b-actor-")
        self.proc=None
        try:
            root=Path(self.directory.name)/"root"
            root.mkdir()
            cmd=["/usr/bin/unshare","--user","--map-root-user","--net","--ipc","--mount","--pid","--fork",
                 "--kill-child","/bin/bash",str(here/"jail.sh"),str(root),str(here),str(graph)]
            if probe is not None:
                cfg=root.parent/"probe.json"
                cfg.write_text(json.dumps(probe)+"\n")
                cmd.append(str(cfg))
            env={k:os.environ[k] for k in ("ROS_DOMAIN_ID","GAZEBO_MASTER_URI") if k in os.environ}
            self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,
                                       env=dict(env,PATH="/usr/bin:/bin",LANG="C.UTF-8"))
            self.ready=self.receive()
            if not self.ready.get("ready"):raise RuntimeError("actor was not ready")
        except BaseException:
            self.close()
            raise

    def receive(self):
        if not select.select([self.proc.stdout],[],[],24)[0]:
            raise TimeoutError("isolated ONNX actor is unresponsive")
        line=self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"isolated ONNX actor ended, return code {self.proc.poll()}")
        return json.loads(line)

    def request(self,packet):
        self.proc.stdin.write(json.dumps(packet,allow_nan=False)+"\n")
        self.proc.stdin.flush()
        return self.receive()

    def act(self,public,masks):
        reply=self.request({"public":public.tolist(),"masks":masks.tolist()})
        if "action" not in reply:raise ValueError(reply)
        return reply["action"]

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=4.)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()
        self.directory.cleanup()

    def __enter__(self):return self

    def __exit__(self,*_):self.close()
