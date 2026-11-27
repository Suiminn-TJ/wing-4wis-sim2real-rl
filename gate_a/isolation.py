"""Run one policy in a private network, IPC, PID and filesystem namespace."""
import json
import os
from pathlib import Path
import subprocess
import tempfile


class Policy:
    def __init__(self, mode="policy"):
        self.directory = tempfile.TemporaryDirectory(prefix="wing-gate-jail-")
        here = Path(__file__).resolve().parent
        env = {name: os.environ[name] for name in ("ROS_DOMAIN_ID", "GAZEBO_MASTER_URI") if name in os.environ}
        env.update(PATH="/usr/bin:/bin", LANG="C.UTF-8")
        self.proc = subprocess.Popen(
            ["/usr/bin/unshare", "--user", "--map-root-user", "--net", "--ipc", "--mount",
             "--pid", "--fork", "--kill-child", "/bin/bash", str(here/"policy_jail.sh"),
             self.directory.name, str(here), mode],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        self.ready = self.receive()

    def receive(self):
        import select
        if not select.select([self.proc.stdout], [], [], 20)[0]:
            self.close()
            raise TimeoutError("policy IPC did not return within 20 wall seconds")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"policy process exited ({self.proc.poll()}) before replying")
        return json.loads(line)

    def request(self, data):
        self.proc.stdin.write(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")
        self.proc.stdin.flush()
        return self.receive()

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=5)
        self.proc.stdout.close()
        self.directory.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
