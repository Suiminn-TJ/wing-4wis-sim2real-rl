"""Public deployment entrypoint. Only actor features and boolean action masks cross stdin."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnxruntime as ort


def main():
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    session=ort.InferenceSession("/app/actor.onnx",sess_options=options,providers=["CPUExecutionProvider"])
    if [x.name for x in session.get_inputs()]!=["public","masks"]:
        raise ValueError("unexpected deployment inputs")
    ready={"ready":True,"inputs":["public","masks"],"net":os.readlink("/proc/self/ns/net"),
           "ipc":os.readlink("/proc/self/ns/ipc")}
    # Probe-only installations exercise the same resident actor and namespaces, before any policy IPC.
    if Path("/app/probe.json").exists():
        sim="/home/wingrl/.local/wing-sim"
        env=dict(os.environ,LD_LIBRARY_PATH=sim+"/lib",AMENT_PREFIX_PATH=sim,ROS_LOCALHOST_ONLY="1",
                 ROS_LOG_DIR="/tmp/probe-logs",PATH=sim+"/bin:/usr/bin:/bin")
        test=subprocess.run([sim+"/bin/python","-B","-u","/app/probe.py"],
                            input=Path("/app/probe.json").read_text(),env=env,
                            capture_output=True,text=True,check=True,timeout=15)
        ready["probe"]=json.loads(test.stdout.strip().splitlines()[-1])
    print(json.dumps(ready),flush=True)
    for line in sys.stdin:
        try:
            obj=json.loads(line)
            if not isinstance(obj,dict) or set(obj)!={"public","masks"}:
                raise ValueError("exactly public and masks are required")
            x=np.asarray(obj["public"],dtype=np.float32)
            m=np.asarray(obj["masks"])
            if (x.shape!=(100,) or not np.isfinite(x).all() or np.any(np.abs(x)>1.)
                    or m.shape!=(7,) or m.dtype!=bool or not m.any()):
                raise ValueError("invalid scaled public features or action mask")
            probs,act=session.run(None,{"public":x[None,:],"masks":m[None,:]})
            choice=int(act[0])
            if not m[choice] or not (probs[0][~m]==0).all():
                raise RuntimeError("ONNX graph returned an illegal action")
            print(json.dumps({"action":choice}),flush=True)
        except (ValueError,TypeError) as err:
            print(json.dumps({"error":str(err)}),flush=True)


if __name__=="__main__":
    main()
