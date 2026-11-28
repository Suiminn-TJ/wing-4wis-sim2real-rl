"""CPU-only checks for episode-capped BC aggregation and public docking strata."""
import argparse
import json
from pathlib import Path
import numpy as np

from .episode_store import atomic_json
from .imitation import EPISODE_SAMPLE_CAP, episode_indices, example_weights, mission_stages
from .training_job import bc_dataset


def check(source=None):
    # A 6,750-tick stall and scarce docking labels share a single episode.
    stages=np.array([0]*6750+[1]+[2]+[3]*9)
    labels=np.array([2]*6750+[1]+[5]+[1]*8+[5])
    selected=episode_indices(stages,labels,7321,1)
    assert len(np.unique(selected))==len(selected)==EPISODE_SAMPLE_CAP
    assert set(selected)>=set(range(6750,len(labels)))
    assert np.array_equal(selected,episode_indices(stages,labels,7321,1))
    assert not np.array_equal(selected,episode_indices(stages,labels,7322,1))
    ids=np.r_[np.zeros(len(selected),int),np.ones(6,int)]
    s=np.r_[stages[selected],[3]*6]
    y=np.r_[labels[selected],[1]*6]
    w=example_weights(s,y,ids)
    for stage in np.unique(s):
        assert np.isclose(w[s==stage].sum()/w.sum(),.25)
    for action in (1,5):
        assert np.isclose(w[(s==3)&(y==action)].sum()/w.sum(),.125)
    for episode in (0,1):
        assert np.isclose(w[(s==3)&(y==1)&(ids==episode)].sum()/w.sum(),.0625)
    actor=np.zeros((4,100),np.float32)
    actor[1:,27]=1;actor[1,36]=.2;actor[2,34]=actor[2,36]=.3/8
    actor[3,34]=actor[3,36]=.219/8
    assert mission_stages(actor).tolist()==[0,1,2,3]
    result=dict(synthetic=True,per_episode_cap=EPISODE_SAMPLE_CAP,all_strata_retained=True,
                stage_action_episode_weight_test=True,reproducible_sample=True)
    if source is not None:
        records=[json.loads(p.read_bytes()) for p in sorted((source/"episodes").glob("*/episode.json"))]
        if not records or not all(r["assignment"]["angle"]==-30 for r in records):
            raise ValueError("expected archived -30 degree training records")
        _,w,audit=bc_dataset(source,records,7321)
        _,w2,repeated=bc_dataset(source,list(reversed(records)),7321)
        assert audit==repeated and np.array_equal(w,w2)
        raw=np.asarray(audit["collected"]);used=np.asarray(audit["selected"])
        effective=np.asarray(audit["objective_mass"])
        peak=max(len(ep["selected_indices"]) for ep in audit["episodes"])
        assert peak<=EPISODE_SAMPLE_CAP and np.allclose(effective.sum(axis=1),.25)
        for i in range(len(raw)):
            assert set(np.flatnonzero(raw[i]))==set(np.flatnonzero(used[i]))
            assert np.allclose(effective[i,used[i]>0],.25/np.count_nonzero(used[i]))
        result["archived_training_only"]=dict(episodes=len(records),seed=audit["seed"],
            stages=audit["stages"],collected=raw.tolist(),selected=used.tolist(),
            objective_mass=effective.tolist(),max_retained_per_episode=peak,
            largest_source_episode=max(ep["collected"] for ep in audit["episodes"]))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-training",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=check(args.archived_training)
    if args.out:atomic_json(args.out,result)
    print(json.dumps(result))
