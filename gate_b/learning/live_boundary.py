"""One real Gazebo positive/negative control with the resident deployment graph at domain 116."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from gate_b.tournament_profile import profiled_world as world
from .deployment import JailedActor


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("evidence/gate-b/learning/deployment-boundary.json"))
    parser.add_argument("--domain",type=int,default=116)
    parser.add_argument("--angle",type=int,default=-30)
    parser.add_argument("--model",type=Path,default=Path("evidence/gate-b/learning/contract-actor.onnx"))
    args=parser.parse_args()
    graph=args.model.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="wing-b-boundary-") as tmp:
        record=Path(tmp)
        with world(args,record):
            runtime=json.loads((record/"runtime.json").read_text())
            spec=dict(domain=args.domain,master=os.environ["GAZEBO_MASTER_URI"],scorer_path=str(record/"runtime.json"),
                      seconds=4.)
            def positive():
                result=subprocess.run([sys.executable,"-B","-m","gate_a.isolation_probe"],
                                      input=json.dumps(spec)+"\n",capture_output=True,text=True,check=True,timeout=20)
                return json.loads(result.stdout.strip().splitlines()[-1])
            with ThreadPoolExecutor(1) as pool:
                pos_future=pool.submit(positive)
                with JailedActor(graph,spec) as actor:
                    pos=pos_future.result()
                    neg=actor.ready["probe"]
                    mask=[False,True,False,False,False,False,False]
                    data={"public":[0.]*100,"masks":mask}
                    invalid={key:actor.request({**data,key:value}) for key,value in
                             (("critic",[1.]*4),("odom",[0.,0.,0.]),("score",{"clearance":1}))}
                    one=actor.request(data)
                    two=actor.request(dict(public=[0.]*100,masks=[False]*6+[True]))
                    empty=actor.request(dict(public=[0.]*100,masks=[False]*7))
                    actor_ready={k:v for k,v in actor.ready.items() if k!="probe"}
            keys=["odom","dynamic_truth","world_odom","gazebo_transport","reset_service","entity_pose_read","scorer_path_visible"]
            ok=(all(pos[k] and not neg[k] for k in keys) and min(pos["self_echo"],neg["self_echo"])>0 and
                actor_ready["net"]==neg["network_namespace"]!=pos["network_namespace"] and
                actor_ready["ipc"]==neg["ipc_namespace"]!=pos["ipc_namespace"] and
                all("error" in v for v in invalid.values()) and "error" in empty and one=={"action":1} and two=={"action":6})
            report=dict(passed=bool(ok),domain=args.domain,simulation=runtime,physics_attestation=json.loads((record/"physics-attestation.json").read_text()),
                        model_sha256=hashlib.sha256(graph.read_bytes()).hexdigest(),
                        private_positive=pos,policy_negative=neg,resident_actor=actor_ready,
                        rejected_extra_inputs=invalid,rejected_empty_mask=empty,single_legal_actions=[one,two])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
    if not ok:raise SystemExit(2)


if __name__=="__main__":
    main()
