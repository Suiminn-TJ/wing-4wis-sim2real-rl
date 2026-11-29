"""Archive the physical calibration, timing tests and immutable dispatch sheet."""
import argparse
import gzip
from importlib import metadata
import platform
from pathlib import Path
import shutil

from gate_b.final_campaign import ROOT, RUNS
from gate_b.tournament_eval.bundle import sha
from gate_b.tournament_eval.run import dump, read


def archive(root,out):
    out.mkdir(exist_ok=True,parents=True)
    guide=ROOT/"evidence/milestone3-final/REPRODUCE.md"
    if (out/guide.name).resolve()!=guide.resolve():
        shutil.copyfile(guide,out/guide.name)
    plan=read(root/"registration.json")
    old=root/"commissioning-attempts"
    decisions=[]
    for p in sorted(old.glob("*/registration.json")):
        earlier=read(p)
        if any(earlier[k] != v for k,v in plan.items() if k != "runtime"):
            raise ValueError("experimental design changed after the first commissioning run")
        decisions.append(dict(attempt=p.parent.name, registration_sha256=sha(p),
                         changed_runtime=[k for k in plan["runtime"] if earlier["runtime"][k]!=plan["runtime"][k]]))
    dump(out/"commissioning-history.json",dict(before_formal_trials=decisions,
        original_directories=str(old),physical_pad_retries_do_not_enter_tournament=True))
    command_dir=out/"command-receipts"
    command_dir.mkdir(exist_ok=True)
    for receipt in sorted((root/"commands").glob("*.json")):
        shutil.copyfile(receipt,command_dir/receipt.name)
    live=root/"live-audit.jsonl"
    if live.is_file():
        shutil.copyfile(live,out/live.name)
    for name in ("registration.json","clock.json","calibration-order.json"):
        shutil.copyfile(root/name,out/name)
    for trial in sorted((root/"calibration").glob("*/measured.json")):
        dest=out/"calibration"/trial.parent.name
        dest.mkdir(parents=True,exist_ok=True)
        for name in ("measured.json","physics-attestation.json","ode-wheels.csv"):
            shutil.copyfile(trial.parent/name, dest/name)
        trace=trial.parent/"force-steering.csv"
        raw=trace.read_bytes()
        (dest/"force-steering.csv.gz").write_bytes(gzip.compress(raw,compresslevel=3,mtime=0))
        assert gzip.decompress((dest/"force-steering.csv.gz").read_bytes())==raw
    for p in sorted((root/"development").glob("*/commissioning.json")):
        proof=read(p)
        dest=out/"development"/p.parent.name
        dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,dest/p.name)
        shutil.copyfile(Path(proof["engine"])/"dr-transport.jsonl",dest/"dr-transport.jsonl")
    # Files and weights remain identical to the nominal M2 release; the public
    # planner manifest embeds the signature of the common A6 implementation.
    for method,data in plan["models"].items():
        parents=list((root/"bundles"/method).glob("*/manifest.json"))
        if len(parents)!=1 or sha(parents[0])!=data["rebound"]:
            raise ValueError("model identity changed")
        target=out/"bundles"/method/parents[0].parent.name
        shutil.copytree(parents[0].parent,target,dirs_exist_ok=True)
    dump(out/"environment.lock.json",dict(linux=platform.release(),python=platform.python_version(),
        policy_packages=sorted((x.metadata["Name"],x.version) for x in metadata.distributions() if x.metadata["Name"]),
        simulator_conda_meta={q.name:sha(q) for q in sorted((Path.home()/".local/wing-sim/conda-meta").glob("*.json"))}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=RUNS/"m3-dr-final")
    parser.add_argument("--out",type=Path,default=ROOT/"evidence/milestone3-final")
    args=parser.parse_args()
    archive(args.root.resolve(),args.out.resolve())
