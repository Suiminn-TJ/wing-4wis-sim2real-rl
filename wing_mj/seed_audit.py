"""Check preassigned final cases against retained simulation, learning and calibration ledgers."""
import csv
import json
from pathlib import Path
from .collect import digest,write_json
from .protocol import FIT_SEEDS,OUT,ROOT,target_cases,training_case,validation_cases

def seeds(obj):
    if isinstance(obj,dict):
        for k,v in obj.items():
            if k in ("seed","scene_seed","scenario_seed","train_seed","policy_seed","fit_seed","env_seed") and isinstance(v,(int,str)):
                try: yield int(v)
                except ValueError:pass
            else:yield from seeds(v)
    elif isinstance(obj,list):
        for v in obj: yield from seeds(v)

def main():
    targets={c["seed"] for c in target_cases()}
    source={training_case(s,m,i)["seed"] for s in FIT_SEEDS for m in ("B5","M1","M2") for i in range(1000)}
    source.update(v["seed"] for v in validation_cases())
    source.update({483021,4832991,101,102,202,*range(4833110,4833116)})
    if targets&source:raise RuntimeError("target overlaps source registration")
    locations=[ROOT/"evidence",Path.home()/"wing_tournament_runs"]
    historical=set()
    scanned={}
    for directory in locations:
        for pat in ("per-scenario.csv","episodes.jsonl","training-episodes.csv","focus-protocol.json","registration.json","protocol.json"):
            for p in sorted(directory.rglob(pat)):
                if OUT in p.parents:continue
                if p.suffix==".csv":
                    with p.open(newline="") as f:
                        for row in csv.DictReader(f):historical.update(seeds(row))
                elif p.suffix==".jsonl":
                    with p.open() as f:
                        for line in f:
                            if line.strip():historical.update(seeds(json.loads(line)))
                else:
                    obj=json.loads(p.read_text())
                    historical.update(seeds(obj))
                    for row in obj.get("scenarios",[]) if isinstance(obj,dict) else []:
                        if isinstance(row,list) and len(row)>2 and isinstance(row[2],int):
                            historical.add(row[2])
                scanned[str(p)]=digest(p)
    if targets&historical:raise RuntimeError(f"archived seed collision {targets&historical}")
    write_json(OUT/"seed-audit.json",dict(target=sorted(targets),historical_distinct=len(historical),
        source_checked=len(source),ledgers=len(scanned),collisions=[],files=scanned))
    print(len(targets),len(historical),len(scanned))

if __name__=="__main__": main()
