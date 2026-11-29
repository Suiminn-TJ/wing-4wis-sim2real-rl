"""Count physical source episodes once. Validation, paired refits and retries have distinct costs."""
from collections import Counter,defaultdict
import csv
import json
import sys
from pathlib import Path

from .protocol import FIT_SEEDS,OUT,RUN
from .collect import write_json

def account():
    groups={}
    for fit in FIT_SEEDS:
        s=RUN/str(fit)
        for area in s.glob("*"):
            if not area.is_dir(): continue
            for f in area.rglob("episode.json"):
                rel=f.relative_to(area).parts
                group="training" if rel[0]=="episodes" else "source-validation"
                key=(fit,area.name,group)
                row=json.loads(f.read_bytes())
                a=row["assignment"]
                g=groups.setdefault(key,dict(episodes=0,success=0,sim_s=0.,worker_s=0.,decisions=0,expert_calls=0,
                    max_episode_wall_s=0.,min_available_kib=10**9,outcomes=Counter()))
                g["episodes"]+=1
                g["success"]+=int(row["success"])
                g["sim_s"]+=row["elapsed_s"]
                g["worker_s"]+=row["wall_s"]
                g["max_episode_wall_s"]=max(g["max_episode_wall_s"],row["wall_s"])
                g["decisions"]+=row["steps"]
                g["expert_calls"]+=row["expert_calls"]
                g["min_available_kib"]=min(g["min_available_kib"],row["min_available_kib"])
                g["outcomes"][row["reason"]]+=1
    return [dict(fit=f,method=m,purpose=p,**v) for (f,m,p),v in sorted(groups.items())]

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("--final",action="store_true")
    opts=ap.parse_args()
    data=account()
    if not opts.final:
        print(json.dumps(data,ensure_ascii=False,allow_nan=False));return
    final=OUT/"target"
    final.mkdir(parents=True,exist_ok=True)
    write_json(final/"source-costs.json",data)
    with (final/"source-costs.csv").open("w",newline="") as out:
        fields=[*next(iter(data)).keys()]
        table=csv.DictWriter(out,fieldnames=fields)
        table.writeheader()
        for r in data:table.writerow({**r,"outcomes":json.dumps(r["outcomes"],sort_keys=True)})
if __name__=="__main__":main()
