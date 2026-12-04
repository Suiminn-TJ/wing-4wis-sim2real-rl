"""Resident public policy process. The planner and every simulated leaf share this exact namespace."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np


def resident(method,kind,width):
    if kind=="fixed":
        action=0 if method=="B1" else 5
        def actuate(public,masks):
            if masks[action]:
                return action
            if method=="B1" and masks[6]:
                return 6  # Neutral keeps Mode 1 and its normal 200 ms stop confirmation.
            raise ValueError("fixed controller has no legal in-mode action")
        return actuate
    if kind=="planning":
        from gate_b.planning import load_policy
        policy=load_policy(Path("/app/bundle/model.json"))
        policy.reset()
        return policy.act
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    policy=ort.InferenceSession("/app/bundle/actor.onnx",sess_options=options,providers=["CPUExecutionProvider"])
    inputs=policy.get_inputs()
    if [r.name for r in inputs]!=["public","masks"] or inputs[0].shape[-1]!=width or inputs[1].shape[-1]!=7:
        raise ValueError("invalid ONNX deployment ABI")
    def act(public,masks):
        probs,action=policy.run(None,{"public":public[None,:],"masks":masks[None,:]})
        if not np.isfinite(probs).all() or np.any(probs[0][~masks]!=0):
            raise ValueError("invalid ONNX masked probability")
        return int(action[0])
    return act


def main():
    spec=json.loads(Path("/app/bundle/manifest.json").read_bytes())
    width=148 if spec["abi"]=="public148-mask7" else 100
    act=resident(spec["method"],spec["kind"],width)
    path=Path("/app/bundle/manifest.json")
    try:
        with path.open("ab"):pass
        raise RuntimeError("deployment bundle was writable")
    except OSError:
        pass
    ready=dict(ready=True,method=spec["method"],kind=spec["kind"],read_only=True,
               public_width=width,net=os.readlink("/proc/self/ns/net"),ipc=os.readlink("/proc/self/ns/ipc"),inputs=["public","masks"])
    probe=Path("/app/probe.json")
    if probe.is_file():
        sim="/home/wingrl/.local/wing-sim"
        env=dict(os.environ,LD_LIBRARY_PATH=sim+"/lib",AMENT_PREFIX_PATH=sim,ROS_LOCALHOST_ONLY="1",
                 ROS_LOG_DIR="/tmp/probe-logs",PATH=sim+"/bin:/usr/bin:/bin")
        test=subprocess.run([sim+"/bin/python","-B","-u","/app/probe.py"],input=probe.read_text(),env=env,
                            capture_output=True,text=True,check=True,timeout=15)
        ready["probe"]=json.loads(test.stdout.strip().splitlines()[-1])
    leaf_cfg=Path("/app/leaf-audit.json")
    audit=json.loads(leaf_cfg.read_bytes()) if leaf_cfg.is_file() else None
    print(json.dumps(ready),flush=True)
    for line in sys.stdin:
        try:
            frame=json.loads(line)
            if set(frame)!={"public","masks"}:raise ValueError("only public and masks permitted")
            pub=np.asarray(frame["public"],dtype=np.float32)
            mask=np.asarray(frame["masks"])
            if (pub.shape!=(width,) or not np.isfinite(pub).all() or np.any(abs(pub)>1) or mask.shape!=(7,)
                    or mask.dtype!=bool or not mask.any()):raise ValueError("invalid public inputs")
            witness={"calls":0,"attempted_private_read":False,"private_read_succeeded":False}
            def inspect_leaf(frame,event,arg):
                if event=="call" and frame.f_code.co_name=="terminal_value" and frame.f_globals.get("__name__")=="gate_b.planning.policy":
                    if witness["calls"]==0:
                        witness["attempted_private_read"]=True
                        try:
                            with open(audit["path"],"rb") as private:private.read(1)
                            witness["private_read_succeeded"]=True
                        except OSError:pass
                    witness["calls"]+=1
            if audit is not None:sys.setprofile(inspect_leaf)
            try:
                answer=int(act(pub,mask))
            finally:
                if audit is not None:sys.setprofile(None)
            if not 0<=answer<7 or not mask[answer]:raise ValueError("policy produced illegal action")
            result={"action":answer}
            if audit is not None:
                result["private_path_visible"]=Path(audit["path"]).exists()
                result["planner_leaf"]=witness
        except (ValueError,TypeError) as exc:
            result={"error":str(exc)}
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
