"""Fit and export B4 or M1 from sealed, complete public-input Gazebo episodes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np

from .collect import RELEASE, ROOT, digest, episode_file, focused_inputs, retrieve, specification
from .model import DT, FEATURES, GAMMA, PRIORS, option
from .policy import PUBLIC_SOURCE, RUNTIME, load_expert, residual_input, sha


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


def qa_prior():
    rel="evidence/tournament/upstream-5d324254/h16-real-02/results.json"
    path=ROOT/rel
    release=json.loads(RELEASE.read_text())
    if release["sha256"][rel]!=digest(path):
        raise ValueError("independent real H16 QA hash no longer matches signed release")
    qa=json.loads(path.read_text())
    groups=qa["rates"]
    if not qa["passed"] or not all(r["completed"] and r["validated"] for r in groups):
        raise ValueError("normal H16 QA did not qualify")
    theta=np.array([max(map(abs,r["exit_initial_angles_rad"])) for r in groups])
    rpm=np.array([max(map(abs,r["moving_initial"]["rpm"])) for r in groups])
    fast=np.array([r["fast_next_feedback_s"] for r in groups])
    moving=np.array([r["moving_switch_s"] for r in groups])
    exits=np.array([r["exit_s"] for r in groups])
    prior=PRIORS.copy()
    prior[2]=max(0.,np.median(fast)/DT-1.)
    prior[3]=max(0.,np.median((moving-DT-rpm/180.)/.2))
    prior[7]=np.median(exits/(.4+np.maximum(0.,theta-np.radians(1))/.5))
    return prior,dict(source=rel,sha256=digest(path),scope="independent H16 protected bench, not training route episodes",
        fast_branch_next_feedback_s=fast.tolist(),moving_mode_switch_s=moving.tolist(),
        successful_exit_s=exits.tolist(), center_operation_s=[r["center_operation_s"] for r in groups],
        high_angle_pressure=[{"degrees":r["initial_deg"],"centered":r["completed"],"observed_s":r["exit_s"]}
                             for r in qa["stress"]], high_angle_successful_time_available=False)


def receipt(file,meta):
    """Index an immutable native terminal for accounting, without reading scoring fields into fit."""
    root=file.parent.parent
    engine=(root/meta["attestation"]).parent
    candidates=[root/meta["native_trace"]] if "native_trace" in meta else sorted(engine.glob("terminal-*.json"))
    matches=[]
    for path in candidates:
        native=json.loads(path.read_text())
        if (native.get("seed")==meta["seed"] and native.get("options",{}).get("layout")==meta["layout"]
                and abs(native["terminal_s"]-native["start_s"]-meta["sim_s"])<=1.e-6):
            entry=dict(native_trace=str(path.relative_to(root)),native_sha256=digest(path),
                       generation=native["generation"],reason=native["outcome"])
            if any(k in meta and v!=meta[k] for k,v in entry.items()):
                raise ValueError("native receipt disagrees with sealed episode")
            matches.append(entry)
    if len(matches)!=1:
        raise ValueError(f"ambiguous/missing full physical terminal for {file}")
    return matches[0]


def prepare(kind,seed,data,expert,focus=None,identity=None):
    n,base=specification(kind,seed,focus)
    if kind=="b4":
        validation=set(range(3,n,4))
    else:
        validation=set(np.random.default_rng(seed+17).permutation(n)[-int(np.ceil(n/4)):].tolist())
    parts={"train":[],"validation":[]}
    ledger=[]
    per_episode_cap=1024 if kind=="b4" else 192
    expected_hash=sha(expert) if expert else None
    for eid in range(n):
        file=episode_file(data,eid)
        expected=dict(kind=kind,train_seed=seed,episode=eid,seed=base+eid,angle=-30,
            layout=("parallel","diagonal")[(eid+eid//4)%2], expert_sha256=expected_hash,release_sha256=digest(RELEASE),**(identity or {}))
        meta,rows=retrieve(file,expected)
        if meta.get("physical_source")!="Gazebo GateBEnv full route":
            raise ValueError("formal fit requires sealed full-route Gazebo source")
        provenance=receipt(file,meta)
        x,a,t,done=rows["actor"],rows["action"],rows["tau"],rows["done"]
        side="validation" if eid in validation else "train"
        rng=np.random.default_rng(base+eid+551)
        count=min(len(t),per_episode_cap)
        ix=np.sort(rng.choice(len(t),count,replace=False))
        if len(t)-1 not in ix:
            ix[-1]=len(t)-1
        next_x=np.vstack((x[1:],rows["last_actor"]))
        # A hard-deadline observation censors tau. Keep it for value TD, exclude
        # terminal transitions from time fitting even if the termination was earlier.
        feats=np.stack([option(x[i],int(a[i])).physical for i in ix])
        part=dict(x=x[ix],next=next_x[ix],a=a[ix],tau=t[ix],done=done[ix],features=feats)
        if kind=="m1":
            part["r"]=(rows["reward"]-rows["shaping"])[ix]
        parts[side].append(part)
        ledger.append(dict(**provenance,episode=eid,seed=meta["seed"],group=side,layout=meta["layout"],sha256=digest(file),
            steps=len(t),sampled=len(ix),sim_s=meta["sim_s"],wall_s=meta.get("wall_s"),
            collector_sha256=meta.get("collector_sha256"),
            expert_calls=meta.get("expert_calls"),arm_counts=np.bincount(a,minlength=7).tolist(),
            allowed_counts=rows["mask"].sum(axis=0).tolist()))
    return {side:{k:np.concatenate([p[k] for p in pp]) for k in pp[0]} for side,pp in parts.items()},ledger


def timer_summary(part,w):
    keep=~part["done"]
    f,t,actions=part["features"][keep],part["tau"][keep],part["a"][keep]
    error=np.maximum(DT,f@w)-t
    coverage={key:int((f[:,i]>1.e-7).sum()) for i,key in enumerate(FEATURES)}
    arm={}
    for a in range(7):
        ix=actions==a
        arm[str(a)]=dict(n=int(ix.sum()),median_observed_macro_s=float(np.median(t[ix])) if ix.any() else None,
                         mae_s=float(np.abs(error[ix]).mean()) if ix.any() else None)
    return dict(n=len(t),mae_s=float(np.abs(error).mean()),rmse_s=float(np.sqrt(np.mean(error**2))),
                positive_feature_counts=coverage,design_rank=int(np.linalg.matrix_rank(f)),by_action=arm)


def fit_b4(out,parts):
    from scipy.optimize import least_squares
    prior,qa=qa_prior()
    tr=parts["train"]
    keep=~tr["done"]
    f,t=tr["features"][keep],tr["tau"][keep]
    if not len(t):
        raise ValueError("no uncensored timing transitions in development episodes")
    ix=np.flatnonzero(np.max(f,axis=0)>1.e-7)
    # Unobserved features stay at signed QA/model priors. Huber loss limits the
    # effect of right-censored/guarded motion, ridge stabilizes coupled components.
    def residual(c):
        full=prior.copy();full[ix]=c
        return np.r_[f@full-t, .8*(c-prior[ix])]
    lower=np.zeros(len(prior))
    lower[[0,3,6,7]]=1.  # one native tick, moving HALT dwell, terminal hold, 0.5 rad/s recenter
    result=least_squares(residual,np.maximum(lower[ix]+1.e-5,prior[ix]),
                         bounds=(lower[ix],10.),loss="huber",f_scale=.2)
    if not result.success:
        raise RuntimeError(result.message)
    w=prior.copy();w[ix]=result.x
    report=dict(features=list(FEATURES),coefficients=w.tolist(),prior=prior.tolist(),
        fit="nonnegative robust least-squares; Huber scale .2s, prior residual weight .8, upper 10, H16 dwell and exit minimum retained",
        independent_h16_qa=qa,measurement="Each route label is a complete macro duration. Separate H16 phase times come from the cited QA.",
        prior_only=[FEATURES[i] for i in range(len(w)) if i not in ix],
        train=timer_summary(tr,w),validation=timer_summary(parts["validation"],w),
        validation_prior=timer_summary(parts["validation"],prior))
    path=out/"timing.json"
    save_json(path,report)
    for method,name in (("B3","b3"),("B4","b4"),("B4-2","b4-depth2")):
        bundle(out/name,method,None,None if method=="B3" else path)
    return report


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


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind",choices=("b4","m1"))
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seed",type=int)
    ap.add_argument("--expert",type=Path)
    ap.add_argument("--focus-root",type=Path)
    a=ap.parse_args()
    focus,identity=focused_inputs(a.focus_root,a.expert,a.kind,a.seed,a.data,a.out)
    if (a.kind=="m1")!=(a.expert is not None):
        ap.error("M1 requires a verified three-step B4 expert")
    if a.expert:
        if json.loads(a.expert.read_text()).get("probe") is True:
            raise ValueError("synthetic QA expert cannot produce a formal fit")
        load_expert(a.expert)
    begin=time.monotonic()
    parts,ledger=prepare(a.kind,a.seed,a.data,a.expert,focus,identity)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    work=Path(tempfile.mkdtemp(prefix=a.out.name+"-fit-",dir=a.out.parent))
    try:
        report=fit_b4(work,parts) if a.kind=="b4" else m1_train(work,parts,a.seed,a.expert)
        groups={}
        for name in parts:
            entries=[e for e in ledger if e["group"]==name]
            groups[name]=dict(episodes=len(entries),physical_steps=sum(e["steps"] for e in entries),
                        fitted_rows=sum(e["sampled"] for e in entries),sim_s=sum(e["sim_s"] for e in entries))
        save_json(work/"fit.json",dict(kind=a.kind,train_seed=a.seed,release_sha256=digest(RELEASE),
                  training_expert_sha256=sha(a.expert) if a.expert else None,wall_s=time.monotonic()-begin,
                  fit_source_sha256=digest(Path(__file__)),groups=groups,episodes=ledger,report=report,
                  model_sha256={p.parent.name:sha(p) for p in sorted(work.glob("*/model.json"))},**identity))
        os.rename(work,a.out)
    finally:
        if work.exists():
            shutil.rmtree(work)
    print(json.dumps(groups),flush=True)


if __name__=="__main__":
    main()
