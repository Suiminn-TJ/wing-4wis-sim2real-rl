"""Check preregistered scenario IDs against earlier experiment assignments and episode records."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

from gate_b.final_campaign import RUNS, scenarios
from gate_b.tournament import immutable_json

FILES = {"assignments.json", "case.json", "registration.json", "focus-protocol.json", "selection.json",
         "episode.json", "episodes.jsonl", "ledger.jsonl", "per-scenario.csv", "per-scenario.json",
         "training-episodes.csv", "protocol.json", "protocol.yaml", "training.json", "resets.jsonl",
         "seeds.json", "evaluation-freeze.json", "manifest.json"}
SKIP = {".git","build","install","log","node_modules","__pycache__",".cache"}


def main(output):
    closure = {s[2] for s in scenarios(730129)}
    new = {s[2] for s in scenarios(731137)}
    assert len(new | closure) == 16
    pattern = re.compile(rb"(?<![0-9])(?:" + b"|".join(str(i).encode() for i in sorted(closure | new)) + rb")(?![0-9])")
    counts = Counter()
    hits = []
    index = hashlib.sha256()
    roots = sorted(p for p in Path.home().glob("wing_*") if p.is_dir())
    for root in roots:
        for directory, folders, files in os.walk(root):
            folders[:] = sorted(x for x in folders if x not in SKIP and not (
                Path(directory) == RUNS and (x.startswith("m2-a6-") or x in ("m3-dr-final","m3-prep")))
                and not (Path(directory).name=="evidence" and x in ("m2-a6-closure","milestone3-final","milestone3")))
            for name in sorted(files):
                if name not in FILES and not name.startswith("terminal-") and not (
                    "protocol" in name and Path(name).suffix in (".json",".yaml")):
                    continue
                path = Path(directory) / name
                if path.suffix not in (".json",".jsonl",".yaml",".csv"):
                    continue
                content = path.read_bytes()
                counts[name if not name.startswith("terminal-") else "terminal-*.json"] += 1
                index.update(str(path.relative_to(Path.home())).encode() + b"\x00" + hashlib.sha256(content).digest())
                hits.extend((str(path), m.group().decode()) for m in pattern.finditer(content))
    result = dict(closure=sorted(closure), extreme_and_controls=sorted(new), indexed_roots=[str(x) for x in roots],
                  archive_sha256=index.hexdigest(),counts=counts, found=hits)
    if hits or not counts["assignments.json"] or not counts["ledger.jsonl"]:
        raise ValueError(result)
    immutable_json(output, result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
