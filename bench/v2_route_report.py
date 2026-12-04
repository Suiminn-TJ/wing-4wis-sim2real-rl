"""Evaluate a complete eight-case fast cohort against its frozen M1 control."""
import argparse
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def measure(regression, fast):
    def index(rows):
        expected={(e,c) for e in ("mujoco","gazebo") for c in ("nominal","friction","steer","extreme")}
        cases={(r["engine"],r["condition"]):r for r in rows}
        if len(rows)!=8 or cases.keys()!=expected:
            raise ValueError("missing or duplicate route conditions")
        return cases

    before=index(read(regression)["routes"])
    after=index(read(fast))

    def capped(row):
        return row["elapsed_s"] if row["reason"]=="success" else row["timeout_s"]

    def safety(r):
        return (r["observed_hits"]==0 and r["min_clearance_m"]>=.05
                and r["reason"] not in ("collision","off_wing","exam_interrupted"))

    pairs=[]
    for key,old in sorted(before.items()):
        new=after[key]
        paired=old["reason"]==new["reason"]=="success"
        pairs.append(dict(engine=key[0],condition=key[1],before_reason=old["reason"],after_reason=new["reason"],
                          before_s=old["elapsed_s"],after_s=new["elapsed_s"],
                          before_min_clearance_mm=old["min_clearance_m"]*1000,
                          after_min_clearance_mm=new["min_clearance_m"]*1000,
                          before_p5_mm=old["true_p5_mm"],after_p5_mm=new["true_p5_mm"],
                          paired_speedup=old["elapsed_s"]/new["elapsed_s"] if paired else None))
    old_iqm=mean(sorted(map(capped,before.values()))[2:6])
    new_iqm=mean(sorted(map(capped,after.values()))[2:6])
    old_count=sum(r["reason"]=="success" for r in before.values())
    new_count=sum(r["reason"]=="success" for r in after.values())
    safe=all(map(safety,after.values()))
    return dict(frozen_success=old_count,fast_success=new_count,all_safe=safe,paired=pairs,
                before_capped_iqm_s=old_iqm,after_capped_iqm_s=new_iqm,capped_iqm_speedup=old_iqm/new_iqm,
                passed=safe and new_count>=old_count and old_iqm/new_iqm>=2.)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen",type=Path,required=True)
    cli.add_argument("--fast",type=Path,required=True)
    args=cli.parse_args()
    result=measure(args.frozen,args.fast)
    print(json.dumps(result,indent=2,allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)
