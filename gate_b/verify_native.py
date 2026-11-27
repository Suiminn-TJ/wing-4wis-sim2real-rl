"""Recover exact (start,end] native physics windows for completed Gate B diagnostic episodes."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

STEP_NS=1_000_000


def engine_for(root,slot,packet):
    epoch=packet["generation"]
    matched=[]
    for directory in root.glob(f"engine-{slot}-*"):
        audit=directory/"reset-audit.jsonl"
        if not audit.is_file():continue
        for line in audit.read_text().splitlines():
            r=json.loads(line)
            identity=[r["world_id"],r["generation"]] if isinstance(epoch,list) else r["generation"]
            if identity==epoch and r["ready"]["reset_stamp"]<=packet["time"]+1e-8:
                matched.append(directory);break
    if len(matched)!=1:
        raise ValueError(f"ambiguous source for slot {slot}, epoch {epoch}: {matched}")
    return matched[0]


def verify_window(root,slot,packet,terminal):
    base=engine_for(root,slot,packet)
    source=base/"contacts.csv.gz"
    if not source.exists():source=base/"contacts.csv"
    if not source.is_file():raise FileNotFoundError(source)
    t0=round(packet["time"]*1e9)
    end=t0+round(terminal["elapsed_s"]*1e9)
    if (end-t0)%STEP_NS:raise ValueError("unaligned physical window")
    expected=(end-t0)//STEP_NS
    masks=Counter()
    offsets=Counter()
    collisions=Counter()
    last_step=None
    final=None
    count=0
    with (gzip.open(source,"rt") if source.suffix==".gz" else source.open()) as f:
        for row in csv.DictReader(f):
            t=int(row["sim_ns"])
            if not t0<t<=end:continue
            count+=1
            step=int(row["step"])
            assert t==t0+count*STEP_NS and (last_step is None or step==last_step+1)
            last_step=step
            m=int(row["mask"])
            masks[m]+=1
            collisions["chassis_on_wing"]+=bool(int(row["body_wing"]))
            collisions["wheel_obstacle"]+=bool(int(row["obstacle_mask"]))
            collisions["any_chassis_obstacle"]+=bool(int(row["body_obstacle"]))
            collisions["ground_wheels"]+=bool(int(row["ground_mask"]))
            if int(row["n_contacts"]):
                offsets[(t-int(row["contact_min_ns"]),t-int(row["contact_max_ns"]))]+=1
            if t==end:final={"step":step,"sim_ns":t,"wheel_mask":m,
                                "obstacle_mask":int(row["obstacle_mask"]),"body_wing":int(row["body_wing"])}
    if count!=expected or final is None:raise ValueError(f"exact native window incomplete: {count}/{expected}")
    online=terminal["physics"]
    lag=expected-online["native_scored_steps"]
    assert lag in (0,1)
    if lag==1:assert masks[15]==online["native_four_wheel_steps"]+(final["wheel_mask"]==15)
    with source.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(2**20),b""):h.update(block)
    return {"slot":slot,"epoch":packet["generation"],"source":str(source.relative_to(root)),
            "source_sha256":h.hexdigest(),"start_exclusive_ns":t0,"end_inclusive_ns":end,"expected_steps":expected,
            "counted_steps":count,"missing_steps":expected-count,"wheel_mask_histogram":dict(masks),
            "four_wheel_steps":masks[15],"contact_pairs_by_step":dict(collisions),
            "online_native_steps":online["native_scored_steps"],"online_four_wheel_steps":online["native_four_wheel_steps"],
            "online_last_step_lag":lag,"last_physical_step":final,
            "oldest_newest_contact_offsets_ns":[[a,b,n] for (a,b),n in sorted(offsets.items())]}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path);ap.add_argument("--phase",choices=("throughput","warmup_hard_limit"),default="throughput")
    args=ap.parse_args()
    root=args.run.resolve()
    data=json.loads((root/"summary.json").read_text())
    score=data[args.phase]
    initial=data["throughput_resets" if args.phase=="throughput" else "initial_resets"]
    if any(len(batch)!=1 for batch in score["finals"]):raise ValueError("need one isolated episode per slot")
    windows=[verify_window(root,i,start,score["finals"][i][0]) for i,start in enumerate(initial)]
    out={"phase":args.phase,"evidence":"post-ODE 1 ms re-read of exact (start, end] episode windows","windows":windows,
         "total_steps":sum(w["counted_steps"] for w in windows),"total_four_wheel_steps":sum(w["four_wheel_steps"] for w in windows),
         "online_native_steps":sum(w["online_native_steps"] for w in windows)}
    (root/f"native-{args.phase}.json").write_text(json.dumps(out,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="windows"}))

if __name__=="__main__":
    main()
