"""Run a public Policy(obs, mask) against either GateB environment."""
import json
import os
from pathlib import Path
import time

import yaml


def route_config():
    with Path(__file__).with_name("routes.yaml").open() as stream:
        return yaml.safe_load(stream)


def method_options(method):
    return dict(route_config()["methods"][method])


def event(file, obj):
    file.write(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    file.flush()


def run(env, policy, obs, log, *, check=None, step=None, detailed=False, timing=False, sync=False):
    while not env.done:
        if check is not None:
            check(obs["actor"])
        if obs["critic"].any():
            raise RuntimeError("deployment received privileged critic features")
        public, mask = obs["actor"], env.action_masks()
        start = time.perf_counter_ns() if timing else 0
        requested = policy(public, mask)
        inference_ns = time.perf_counter_ns()-start if timing else None
        if not env.action_space.contains(requested) or not mask[requested]:
            raise RuntimeError("policy requested a masked action")
        requested = int(requested)
        executing = env.resolve_action(requested)
        before = env.packet["public"]
        request = dict(op="request", sim_t=before["t"], public=public.tolist(),
                       masks=mask.tolist(), requested=requested, executing=executing)
        if timing:
            request["inference_ns"] = inference_ns
        if detailed:
            request.update(pivot_options=env.packet["pivot_options"], angles_before=before["angles"])
        event(log, request)
        if sync:
            os.fsync(log.fileno())
        obs, reward, done, truncated, info = env.step(requested)
        if truncated or info["executed_action"] != executing:
            raise RuntimeError("physical shield or terminal mismatch")
        after = env.packet["public"]
        transition = dict(op="transition", sim_t=after["t"], requested=requested, executing=executing,
                          reward=reward, tau=info["tau_s"], reason=info["reason"], phase=after["phase"],
                          waypoint=after["lookahead"][:2])
        if timing or detailed:
            transition.update(active_s=info["physics"]["option_active_s"], option_end=info["physics"]["option_end"])
        if detailed:
            transition.update(pivot_after=after["pivot"], angles_after=after["angles"])
        event(log, transition)
        if step is not None:
            step(after, executing, info)
        if done:
            return info
    raise RuntimeError("the route runner needs a fresh environment")
