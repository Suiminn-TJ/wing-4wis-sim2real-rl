"""A frozen neural policy must agree across runtimes on 32 physical public packets."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from gate_b.learning.smdp_ppo import TimedMaskablePPO
from gate_b.tournament_eval.deployment import TournamentActor,abi_negatives
from .collect import digest,write_json
from .protocol import OUT,ROOT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("decisions",type=Path)
    args=parser.parse_args()
    lines=[d for line in args.decisions.read_text().splitlines() if (d:=json.loads(line))["op"]=="request"]
    if len(lines)<32:
        raise ValueError("32 physical decision rows required")
    idx=np.linspace(0,len(lines)-1,32,dtype=int)
    x=np.asarray([lines[i]["public"] for i in idx],dtype=np.float32)
    masks=np.asarray([lines[i]["masks"] for i in idx],dtype=bool)
    xc=torch.from_numpy(x)
    folder=ROOT/"evidence/tournament/algorithms/b5-primary-7321-bc"
    p=TimedMaskablePPO.load(str(folder/"bc.zip"),device="cpu").policy
    def actor(c):
        with torch.no_grad():
            return p.get_distribution({"actor":xc,"critic":c},action_masks=masks).distribution.probs.numpy().copy()
    probs=actor(torch.full((32,4),-1.))
    np.testing.assert_array_equal(probs,actor(torch.ones(32,4)))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(folder/"bc.onnx"),sess_options=opts,providers=["CPUExecutionProvider"])
    names=[i.name for i in session.get_inputs()]
    assert names==["public","masks"]
    out,action=session.run(None,{"public":x,"masks":masks})
    np.testing.assert_allclose(probs,out,atol=1e-6,rtol=4e-6)
    np.testing.assert_array_equal(action,probs.argmax(axis=1))
    assert not out[~masks].any()
    jail={}
    for method,fit in (("B2",None),("B4",None),("M1",7321),("M2",7321)):
        path=ROOT/"evidence/milestone3-final/bundles"/method/("static" if fit is None else str(fit))/"manifest.json"
        with TournamentActor(path,method,fit) as client:
            jail[method]=dict(abi_rejected=abi_negatives(client),readonly=client.ready["read_only"],
                              isolated_identity=client.identity)
    result=dict(rows=32,same_actions=32,max_abs_prob_error=float(abs(probs-out).max()),illegal_probability_nonzero=0,
        privileged_replacement_actor_equal=True,inputs=names,jails=jail,
        sample_source="full-ray qualified +80 ms developer case, equally spaced public requests",scenario_ledger_sha256=digest(args.decisions),
        indices=idx.tolist(),model_zip=digest(folder/"bc.zip"),onnx=digest(folder/"bc.onnx"))
    write_json(OUT/"information-gate.json",result)
    print("32/32, zero privileged influence; deployment schemas rejected",list(jail))
if __name__=="__main__":
    main()
