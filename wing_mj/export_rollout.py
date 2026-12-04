"""Portable M1 value and residual heads. Enumeration, masks and Mode-Switch & Handover FSM stay in the planner."""
import json
import numpy as np
import torch
from torch import nn
from .collect import digest, write_json

class Heads(nn.Module):
    def __init__(self,arrays):
        super().__init__()
        def head(name,width):
            layers=nn.Sequential(nn.Linear(width,32),nn.ReLU(),nn.Linear(32,1))
            with torch.no_grad():
                for index,layer in ((0,0),(1,2)):
                    layers[layer].weight.copy_(torch.as_tensor(arrays[f"{name}_w{index}"]))
                    layers[layer].bias.copy_(torch.as_tensor(arrays[f"{name}_b{index}"]))
            return layers
        self.value=head("value",100)
        self.delta=head("residual",70)
    def forward(self,public,option):
        short=torch.cat((public[:,:12],public[:,19:22],public[:,52:],option),dim=1)
        return self.value(public),self.delta(short)

def export(directory,public,actions):
    import onnx
    import onnxruntime as ort
    from gate_b.planning.policy import residual_input,small_net
    x=np.asarray(public,dtype=np.float32)
    a=np.asarray(actions,dtype=np.int64)
    if x.shape!=(32,100) or a.shape!=(32,):
        raise ValueError("32 real source state/action pairs required")
    onehot=np.eye(7,dtype=np.float32)[a]
    with np.load(directory/"networks.npz",allow_pickle=False) as arrays:
        model=Heads(arrays).eval()
        y=np.array([[small_net(arrays,"value",v),small_net(arrays,"residual",residual_input(v,w))] for v,w in zip(x,a)])
    path=directory/"value-and-time.onnx"
    torch.onnx.export(model,(torch.from_numpy(x[:1]),torch.from_numpy(onehot[:1])),str(path),
        input_names=["public","option"],output_names=["base_value_scaled","delta_tau_s"],
        dynamic_axes={k:{0:"batch"} for k in ("public","option","base_value_scaled","delta_tau_s")},
        opset_version=17,dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
    f=ort.InferenceSession(str(path),opts,providers=["CPUExecutionProvider"])
    got=np.concatenate(f.run(None,{"public":x,"option":onehot}),axis=1)
    np.testing.assert_allclose(got,y,rtol=3e-6,atol=2e-6)
    out=dict(rows=len(x),inputs=["public","option"],max_abs_error=np.max(np.abs(got-y),axis=0).tolist(),
        network_sha256=digest(directory/"networks.npz"),onnx_sha256=digest(path),
        scope="two learned heads; public mask, physical timing bounds and discrete rollout remain in the verified planner")
    write_json(directory/"head-parity.json",out)
    return out
