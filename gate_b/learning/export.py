"""Export only the public actor and compare every legal probability to the original model."""
import copy
from pathlib import Path

import numpy as np
import torch

from .policy import DeployActor


def export_actor(policy, path, public, masks):
    import onnx
    import onnxruntime as ort
    if public.ndim != 2 or public.shape[1:] != policy.observation_space["actor"].shape or masks.shape != (len(public),7):
        raise ValueError("actor feature or mask shape differs from the deployment ABI")
    if not masks.any(axis=1).all():
        raise ValueError("an ONNX input row must have at least one safe action")
    path = Path(path)
    model = DeployActor(copy.deepcopy(policy.actor).cpu().eval())
    features = torch.as_tensor(public, dtype=torch.float32)
    bits = torch.as_tensor(masks, dtype=torch.bool)
    with torch.no_grad():
        probs, choices = model(features,bits)
        torch.onnx.export(model,(features[:1],bits[:1]),str(path),dynamo=False,opset_version=17,
                          input_names=["public","masks"],output_names=["probabilities","action"],
                          dynamic_axes={k:{0:"batch"} for k in ("public","masks","probabilities","action")})
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(path),sess_options=opts,providers=["CPUExecutionProvider"])
    names=[i.name for i in session.get_inputs()]
    if names!=["public","masks"] or any("critic" in i.name or "anchor" in i.name for i in graph.graph.initializer):
        raise AssertionError("unexpected input or privileged weights in deployment graph")
    pred,arg=session.run(None,{"public":features.numpy(),"masks":bits.numpy()})
    np.testing.assert_allclose(pred,probs.numpy(),atol=1e-6,rtol=3e-6)
    np.testing.assert_array_equal(arg,choices.numpy())
    assert (pred[~masks]==0).all()
    return {"inputs":names,"rows":len(public),"max_abs_probability_error":float(abs(pred-probs.numpy()).max()),
            "identical_actions":len(arg),"illegal_nonzero_probabilities":int(np.count_nonzero(pred[~masks])),
            "graph_initializers":[i.name for i in graph.graph.initializer]}
