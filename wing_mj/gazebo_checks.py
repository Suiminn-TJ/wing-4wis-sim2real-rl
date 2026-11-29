"""Run scoring and protocol contract checks without opening any target scenarios in Gazebo."""
import gzip
import json
from pathlib import Path

import numpy as np

from .gazebo_eval import PROTOCOL
from .gazebo_campaign import cases
from .gazebo_replay import ablated, tick_flags
from .gazebo_stats import MEASURES, RATE, aggregates, draw_indices, rliable_point
from .p1 import tag_fresh
from .protocol import OUT


def main():
    assert not tag_fresh(1.,1.001)
    assert tag_fresh(1.3,1.)
    assert not tag_fresh(1.300001,1.)
    assert not any(tag_fresh(1.,v) for v in (float("nan"),float("inf"),-1e9))
    # Perfect 10 Hz camera, 100 ms processing and a further 80 ms uplink.
    captures = [i / 50 for i in range(0,151,5)]
    run = longest = 0
    old_run = old_longest = 0
    for i in range(0,151):
        now=i/50
        arrivals=[t for t in captures if t+.18<=now+1e-8]
        if not arrivals: continue
        newest=arrivals[-1]
        run = run + 1 if tag_fresh(now,newest) else 0
        old_run = old_run + 1 if now-newest<=.22+1e-9 else 0
        longest,old_longest=max(run,longest),max(old_run,old_longest)
    assert (longest-1)*.02 >= .5 and (old_longest-1)*.02 < .5
    p = json.loads(PROTOCOL.read_bytes())
    keys = list(cases(p))
    assert len(keys)==len(set(keys))==760
    bs,bf=draw_indices(np.random.default_rng(7),p["scenarios"],3,32)
    for i,s in enumerate(p["scenarios"]):
        assert all((p["scenarios"][k]["angle"],p["scenarios"][k]["layout"])==(s["angle"],s["layout"]) for k in bs[:,i])
    fixtures = np.random.default_rng(7).normal(size=(3,8,5,len(MEASURES)))
    fixtures[...,:len(RATE)] = fixtures[...,:len(RATE)] > 0
    fixtures[0,0,0,-3]=np.nan
    for fits in (1,3):
        a=fixtures[:fits]
        point=rliable_point(a,list(range(8)))
        trial=aggregates(a,np.arange(8)[None],np.arange(fits)[None])[0]
        np.testing.assert_allclose(trial,point,equal_nan=True,atol=1e-10)
        assert aggregates(a,bs,bf).shape==(32,5,len(MEASURES))
    x = np.linspace(.1,1.,100,dtype=np.float32)
    stripped = ablated(x)
    assert set(np.flatnonzero(x!=stripped))==set(range(8))|set(range(52,56))|set(range(68,72))|set(range(84,88))
    short = json.loads((OUT/"gazebo-sequence.json").read_text())
    src = OUT/"gazebo-sequence-controls.jsonl.gz"
    with gzip.open(src,"rt") as f: ticks = [json.loads(s) for s in f]
    assert len(ticks) == round(short["events"][-1]["elapsed_s"]/.02)
    for ev in short["events"]:
        window=[t for t in ticks if t["serial"]==ev["serial"]]
        np.testing.assert_allclose(window[-1]["true_pose"],ev["true_pose"])
        assert all(t["delivered"]["serial"]==t["serial"] and len(t["contact_bits"])==20 for t in window)
        assert abs(sum(.02 for t in window if t["active"])-ev["active_s"]) < 1e-8
        assert all(len(t["measured_rpm"])==len(t["public_steer_before"])==4 for t in window)
    q = dict(timestamp_gate="passed",p1_80ms_all_hit_hold_s=(longest-1)*.02,
             prior_80ms_all_hit_hold_s=(old_longest-1)*.02,
             unique_target_cases=len(keys), stratified_pairing="passed",rliable_point_check="passed",
             no_steer_zero_indices=np.flatnonzero(x!=stripped).tolist(),source_tape_steps=len(ticks),
             source_same_action_count=len(short["events"]),
             measured_switched_s=.02*sum(tick_flags(t)[0] for t in ticks))
    (OUT/"gazebo-contracts.json").write_text(json.dumps(q,indent=2)+"\n")
    print(json.dumps(q))


if __name__ == "__main__":
    main()
