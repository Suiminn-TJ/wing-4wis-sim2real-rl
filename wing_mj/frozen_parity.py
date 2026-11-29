"""Check each sealed neural policy on the first and last decisions of all source validation routes."""
import json
import numpy as np
import torch

from .collect import controller,digest
from .train import load_checkpoint

def parity(area,point):
    art=point["artifacts"]
    paths=sorted((area/f"valid-{point['episodes']}"/"episodes").glob("*/episode.json"))
    if len(paths)!=16:raise ValueError("incomplete fixed validation cohort")
    public=[];masks=[];source=[]
    for path in paths:
        row=json.loads(path.read_bytes())
        tape=path.parent/"trajectory.npz"
        if digest(tape)!=row["trajectory_sha256"] or row["assignment"]["policy_sha256"]!=art["onnx_sha256"]:
            raise ValueError("validation trajectory is not from the selected frozen policy")
        with np.load(tape,allow_pickle=False) as trajectory:
            if len(trajectory["mask"])<2:raise ValueError("two distinct physical transitions required")
            public.extend(trajectory["actor"][[0,-1]])
            masks.extend(trajectory["mask"][[0,-1]])
        source.append(dict(seed=row["assignment"]["case"]["seed"],trajectory_sha256=row["trajectory_sha256"]))
    x=np.asarray(public,dtype=np.float32);mask=np.asarray(masks,dtype=bool)
    p=load_checkpoint(area/art["zip"],art).policy
    def law(value):
        with torch.no_grad():
            return p.get_distribution({"actor":torch.from_numpy(x),"critic":torch.full((32,4),value)},
                action_masks=mask).distribution.probs.numpy().copy()
    ref=law(0.)
    np.testing.assert_array_equal(ref,law(1.))
    y,actions=controller(str(area/art["onnx"])).run(None,{"public":x,"masks":mask})
    np.testing.assert_allclose(y,ref,atol=1e-6,rtol=4e-6)
    np.testing.assert_array_equal(actions,ref.argmax(axis=1))
    if y[~mask].any():raise ValueError("illegal action has nonzero probability")
    return dict(identical_actions=len(x),public_packets=len(x),max_abs_error=float(np.max(abs(y-ref))),
        replacement_of_critic_changed_actor=False,illegal_probability_nonzero=0,source_trajectories=source)
