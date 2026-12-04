"""Fit M1 value and timing residuals on verified public episode samples."""
import json
import shutil
import numpy as np

from .model import DT, GAMMA, ROOT
from .policy import PUBLIC_SOURCE, RUNTIME, residual_input, sha


def save_json(path,data):
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


def bundle(folder,method,seed,timing=None,network=None,*,probe=False):
    folder.mkdir()
    files={}
    if timing is not None:
        shutil.copyfile(timing,folder/"timing.json")
        files["timing.json"]=sha(folder/"timing.json")
    if network is not None:
        shutil.copyfile(network,folder/"networks.npz")
        files["networks.npz"]=sha(folder/"networks.npz")
    save_json(folder/"model.json",dict(method=method,train_seed=seed,abi="public100-mask7",planner_revision=6,
        value_target="physical_reward_minus_pbrs" if method.startswith("M1") else None,
        files=files,public_source={k:sha(ROOT/k) for k in PUBLIC_SOURCE},runtime={} if method=="B3" else {k:sha(ROOT/k) for k in RUNTIME},probe=probe))


def m1_train(out,parts,seed,expert):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    timing=expert.parent/"timing.json"
    weights=np.array(json.loads(timing.read_text())["coefficients"])
    net=lambda dim:nn.Sequential(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,1))
    value=net(100); target=net(100); target.load_state_dict(value.state_dict())
    residual=net(70)
    vopt=torch.optim.Adam(value.parameters(),lr=.001)
    ropt=torch.optim.Adam(residual.parameters(),lr=.001)
    tensors={}
    for side,p in parts.items():
        nominal=np.clip(p["features"]@weights,DT,np.maximum(DT,p["x"][:,51]*135))
        tensors[side]={k:torch.tensor(v,dtype=torch.float32) for k,v in
               dict(x=p["x"],next=p["next"],r=p["r"]/20.,discount=GAMMA**p["tau"]*(~p["done"]),
                    time_x=np.stack([residual_input(x,a) for x,a in zip(p["x"],p["a"])]),
                    time_y=p["tau"]-nominal).items()}
        tensors[side]["keep"]=torch.from_numpy(~p["done"])
    def quality(data):
        with torch.no_grad():
            expected=data["r"]+data["discount"]*value(data["next"]).flatten()
            error=20*(value(data["x"]).flatten()-expected)
            keep=data["keep"]
            timerr=residual(data["time_x"][keep]).flatten()-data["time_y"][keep]
            return dict(value_td_mae=float(error.abs().mean()),residual_mae_s=float(timerr.abs().mean()),
                        calibrated_mae_s=float(data["time_y"][keep].abs().mean()))
    tr=tensors["train"]
    if not tr["keep"].any() or not tensors["validation"]["keep"].any():
        raise ValueError("empty uncensored timing split")
    history=[]
    for epoch in range(24):
        for batch in np.array_split(rng.permutation(len(tr["x"])), max(1,(len(tr["x"])+255)//256)):
            with torch.no_grad():
                y=tr["r"][batch]+tr["discount"][batch]*target(tr["next"][batch]).flatten()
            vloss=nn.functional.smooth_l1_loss(value(tr["x"][batch]).flatten(),y)
            vopt.zero_grad();vloss.backward();vopt.step()
            live=batch[tr["keep"][batch].numpy()]
            if len(live):
                rloss=nn.functional.smooth_l1_loss(residual(tr["time_x"][live]).flatten(),tr["time_y"][live],beta=.2)
                ropt.zero_grad();rloss.backward();ropt.step()
        with torch.no_grad():
            for tgt,src in zip(target.parameters(),value.parameters()):
                tgt.lerp_(src,.25)
        history.append(quality(tensors["validation"]))
    weights={}
    for name,module in (("value",value),("residual",residual)):
        for layer,key in ((0,0),(2,1)):
            for suffix,p in (("w",module[layer].weight),("b",module[layer].bias)):
                weights[f"{name}_{suffix}{key}"]=p.detach().numpy()
    crossed=(tr["x"][:,27]<.5)&(tr["next"][:,27]>.5)&(tr["discount"]>0)
    with torch.no_grad():
        handoff=20.*value(tr["next"][crossed]).mean().item() if crossed.any() else 0.
    weights["handoff_v0"]=np.array(handoff,dtype=np.float32)
    weights["handoff_count"]=np.array(int(crossed.sum()),dtype=np.int32)
    network=out/"networks.npz"
    np.savez(network,**weights)
    for method,name in (("M1","m1"),("M1-no-residual","m1-no-residual")):
        bundle(out/name,method,seed,timing,network)
    return dict(algorithm="two-step all legal pairs, SMDP fitted TD(0) and history-conditioned duration residual",
        td_target="(r_env - physical_PBRS)/20 + 0.99**tau * (1-terminal) * V0_target(next)",epochs=24,batch=256,
        optimizer="Adam lr=.001",target_update_per_epoch=.25,hidden_units=32,seed=seed,
        same_data_value_and_weights=True,p1_handoff_count=int(crossed.sum()),p1_handoff_v0=handoff,train=quality(tr),validation_by_epoch=history,
        fixed_epoch_count=True,network_sha256=sha(network))
