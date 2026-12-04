"""Source-only whole-episode workers. Policy code receives the actor vector and mask."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from gate_b.observations import HISTORY_EXTENDED, HISTORY_N, SWITCH_COST

from .protocol import TEACHER, memory_kib

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_json(path, data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    os.replace(tmp,path)

@lru_cache(maxsize=1)
def environment(angle, history_length=HISTORY_N):
    from .env import make_env
    return make_env(angle=angle,training=True,history_length=history_length)

@lru_cache(maxsize=5)
def controller(path):
    if path.endswith(".json"):
        from gate_b.planning.policy import load_policy
        return load_policy(Path(path))
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    return ort.InferenceSession(path,opts,providers=["CPUExecutionProvider"])

def deployed(path,public,mask,rng,deterministic):
    model=controller(path)
    if path.endswith(".json"):
        return model.act(public.copy(),mask.copy())
    probs,choice=model.run(None,{"public":public[None],"masks":mask[None]})
    if deterministic:
        return int(choice.item())
    weights=probs[0].astype(float)
    return int(rng.choice(len(weights),p=weights/weights.sum()))

def omit_steer(public):
    public=public.copy()
    public[:8]=0.
    for start in (52,68,84):
        public[start:start+4]=0.
    return public

def collect(task):
    import time
    import traceback
    try:
        return _episode(task)
    except Exception as exc:
        folder=Path(task["folder"])/"episodes"/f"{task['id']:05d}"
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/"infrastructure.jsonl").open("a") as log:
            log.write(json.dumps(dict(utc_ns=time.time_ns(),seed=task["case"]["seed"],mode=task["mode"],
                exception=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))+"\n")
        # A failed world must not carry a half-reset sensor epoch into the replay.
        environment.cache_clear()
        raise


def _episode(task):
    folder=Path(task["folder"])/"episodes"/f"{task['id']:05d}"
    folder.mkdir(parents=True,exist_ok=True)
    trajectory=folder/"trajectory.npz"
    receipt=folder/"episode.json"
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old["assignment"]!=task or old["trajectory_sha256"]!=digest(trajectory):
            raise RuntimeError(f"episode input or payload changed: {folder}")
        return old
    import time
    start=time.monotonic()
    case=task["case"]
    history_length=task.get("history_length",HISTORY_N)
    env=environment(case["angle"],history_length)
    obs,_=env.reset(seed=case["seed"],options={k:case[k] for k in ("layout","mu","steer_rpm","delay_ms")})
    rng=np.random.default_rng(task["policy_seed"])
    mode=task["mode"]
    expert=None
    if mode in ("dagger","m1data") or mode=="ppo" and task["prefix"]:
        expert=controller(str(TEACHER))
        expert.reset()
    policy=task.get("policy")
    if policy and digest(Path(policy))!=task["policy_sha256"]:
        raise ValueError("immutable behavior policy no longer matches assignment")
    if policy and policy.endswith(".json"):
        controller(policy).reset()
    fields={k:[] for k in ("actor","critic","mask","action","label","reward","tau_s","teacher","next_actor","shaping")}
    steps=0
    min_mem=memory_kib()
    expert_calls=0
    while True:
        x=obs["actor"]
        features=omit_steer(x) if task.get("no_steer") else x
        mask=env.action_masks()
        prefix=mode=="ppo" and steps<task["prefix"] and x[27]==0
        label=-1
        if prefix or mode in ("dagger","m1data"):
            label=int(expert.act(x.copy(),mask.copy()))
            expert_calls+=1
        if prefix or (mode=="dagger" and (not policy or rng.random()<task["mix"])):
            action=label
        elif mode=="m1data":
            action=int(rng.choice(np.flatnonzero(mask))) if rng.random()<.12 else label
        else:
            action=deployed(policy,features,mask,rng,mode in ("validate","dagger"))
        obs1,r,term,trunc,info=env.step(action)
        if history_length==HISTORY_EXTENDED and not term:
            r-=SWITCH_COST*(x[12:17].argmax()!=obs1["actor"][12:17].argmax())
        if trunc:
            raise RuntimeError("hard mission limit must be a true terminal")
        vals=(features,obs["critic"],mask,action,label,r,info["tau_s"],prefix,
              omit_steer(obs1["actor"]) if task.get("no_steer") else obs1["actor"],info["reward_terms"]["shaping"])
        for (key,values),value in zip(fields.items(),vals,strict=True):
            values.append(value)
        steps+=1
        obs=obs1
        if steps%32==0:
            min_mem=min(min_mem,memory_kib())
            if min_mem<2*1024**2:
                raise MemoryError("2 GiB host reserve reached")
        if term:
            break
    tmp=folder/"trajectory.partial.npz"
    save = np.savez if task.get("lean_ppo") else np.savez_compressed
    save(tmp,**{k:np.asarray(v) for k,v in fields.items()})
    os.replace(tmp,trajectory)
    row=dict(assignment=task,steps=steps,reason=info["reason"],elapsed_s=info["elapsed_s"],
        success=info["reason"]=="success",min_available_kib=min_mem,expert_calls=expert_calls,
        wall_s=time.monotonic()-start,trajectory_sha256=digest(trajectory))
    write_json(receipt,row)
    return row
