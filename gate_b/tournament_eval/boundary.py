"""Cross-check each frozen resident policy against live privileged ROS endpoints in one isolated test world."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
from gate_b.tournament_profile import profiled_world
from .bundle import METHODS,STATIC,PROTOCOL,locate,sha
from .deployment import TournamentActor,abi_negatives

PRIVATE=("odom","dynamic_truth","world_odom","gazebo_transport","reset_service","entity_pose_read","scorer_path_visible")


def verify_one(path,method,train,spec):
    def positive():
        from gate_a.isolation_probe import probe
        return probe(spec)
    with ThreadPoolExecutor(1) as pool:
        pos=pool.submit(positive)
        with TournamentActor(path,method,train,spec) as actor:
            peer=actor.ready["probe"]
            rejects=abi_negatives(actor)
            frame=np.zeros(100,dtype=np.float32)
            frame[12]=1.;frame[19]=1.;frame[28:30]=(.1,.15);frame[43:51]=.2;frame[51]=1.
            access=actor.request(dict(public=frame.tolist(),masks=[True]*7))
            reply=access["action"]
            leaf=access["planner_leaf"]
            if access["private_path_visible"] or method in ("B4","B4-2","M1","M1-no-residual") and (
                    not leaf["calls"] or not leaf["attempted_private_read"] or leaf["private_read_succeeded"]):
                raise RuntimeError("private leaf boundary was unavailable or violated")
            if not 0<=reply<7:raise RuntimeError("isolated policy did not execute")
            privilege=pos.result()
            passed=all(privilege[k] and not peer[k] for k in PRIVATE) and (
                min(peer["self_echo"],privilege["self_echo"])>0 and actor.ready["net"]==peer["network_namespace"]
                and actor.ready["ipc"]==peer["ipc_namespace"] and privilege["network_namespace"]!=peer["network_namespace"]
                and privilege["ipc_namespace"]!=peer["ipc_namespace"])
            result=dict(passed=bool(passed),identity=actor.identity,host=privilege,resident=peer,
                        policy_action=reply,leaf=leaf,read_only=actor.ready["read_only"],rejected_inputs=rejects)
            if not passed:raise RuntimeError(f"deployment isolation failed: {result}")
            return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundles",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--method",nargs="+",choices=METHODS,default=METHODS);p.add_argument("--train-seed",type=int)
    p.add_argument("--domain",type=int,default=116);p.add_argument("--angle",default=-30,type=int,choices=(-30,))
    args=p.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    seeds=json.loads(PROTOCOL.read_bytes())["training"]["seeds"]
    records=[]
    with profiled_world(args,out):
        spec=dict(domain=args.domain,master=os.environ["GAZEBO_MASTER_URI"],scorer_path=str(out/"runtime.json"),seconds=4.)
        for method in args.method:
            for seed in ([None] if method in STATIC else [args.train_seed] if args.train_seed else seeds):
                path=locate(args.bundles,method,seed)
                row=verify_one(path,method,seed,spec)
                row.update(method=method,train_seed=seed)
                (out/f"{method}-{seed or 'static'}.json").write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
                records.append(row)
    output=dict(passed=all(r["passed"] for r in records),models=len(records),physics_sha256=sha(out/"physics-attestation.json"),
                models_sha256={f"{r['method']}/{r['train_seed'] or 'static'}":r["identity"]["manifest_sha256"] for r in records})
    (out/"boundary.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
