"""Index actual Gazebo source files and generated deliverables after closing every paired case."""
import csv
import hashlib
import json
from pathlib import Path
from .protocol import OUT,RUN
from .collect import write_json

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def main():
    report=OUT/"fast"
    target=(RUN/"fast-target").resolve()
    rows=json.loads((report/"per-scenario.json").read_text())
    if len(rows)!=176:raise ValueError("missing formal cases")
    table=[]
    for r in rows:
        paths=set(target/r[k] for k in ("trace","decisions_log","controls","native_proof","steering_trace","failure_trace") if r.get(k))
        trial=(target/r["trace"]).parent
        paths.update(trial/k for k in ("case.json","initial.json","terminal.json","deployment.json","native-window.json","sim2sim.json"))
        paths.update(trial.glob("engine-*/physics-attestation.json"))
        paths.update(trial.glob("engine-*/dr-transport.jsonl"))
        paths.update(trial.glob("engine-*/contacts.csv.gz"))
        paths.update(trial.glob("engine-*/spawn.sdf.gz"))
        for p in sorted(paths):
            resolved=p.resolve(strict=True)
            table.append(dict(method=r["method"],fit=r.get("train_seed"),field=r["condition"],seed=r["seed"],
                relative_to_target_root=str(resolved.relative_to(target)),size_bytes=resolved.stat().st_size,sha256=sha_file(resolved)))
    with (report/"raw-evidence-index.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    hashes={str(p.relative_to(OUT)):sha_file(p) for base in (report,OUT/"fast-bundles") for p in sorted(base.rglob("*"))
            if p.is_file() and p.name!="checksums.json"}
    for p in (OUT/"fast-protocol.json",OUT/"fast-target-release.json",OUT/"source-release.json"):
        hashes[p.name]=sha_file(p)
    write_json(report/"checksums.json",dict(target_root=str(target),cases=len(rows),raw_files=len(table),sha256=hashes))
    print(f"Indexed {len(table)} physical evidence files from 176 target cases")
if __name__=="__main__":main()
