"""Resolve the original public-only planner for bundles signed before V2."""
from functools import lru_cache
import hashlib
import importlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType

from .native import ROOT
from .planning.policy import PUBLIC_SOURCE, RUNTIME

BASE = "2909484220a583eaacd1f59dcf8429ec097eaf23"
FROZEN_PLANNERS = (BASE, "95d8c05cfda9afae1321d5a6507e56fd8c14a792")


@lru_cache(maxsize=len(FROZEN_PLANNERS))
def frozen_tree(commit):
    temp = tempfile.TemporaryDirectory(prefix="wing-frozen-planner-")
    folder = Path(temp.name)
    for name in PUBLIC_SOURCE:
        data = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{commit}:{name}"])
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name in RUNTIME:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    return temp, folder


def public_tree(model):
    signature = model.get("public_source")
    if signature is None and model.get("probe") is True:
        return ROOT
    if not isinstance(signature, dict) or set(signature) != set(PUBLIC_SOURCE):
        raise ValueError("invalid public planner source manifest")

    def matches(directory):
        return all(hashlib.sha256((directory / name).read_bytes()).hexdigest() == signature[name]
                   for name in PUBLIC_SOURCE)

    if matches(ROOT):
        return ROOT
    for commit in FROZEN_PLANNERS:
        _, folder = frozen_tree(commit)
        if matches(folder):
            return folder
    raise ValueError("public planner implementation hash mismatch")


def load_frozen(file, model):
    folder = public_tree(model)
    if folder == ROOT:
        raise ValueError("expected an archived planner")
    # Keep the original relative imports and native allocator rooted in the
    # verified temporary tree, without replacing any candidate process modules.
    name = "_wing_frozen_" + hashlib.sha256(repr(sorted(model["public_source"].items())).encode()).hexdigest()
    package = ModuleType(name)
    package.__path__ = [str(folder / "gate_b")]
    sys.modules.setdefault(name, package)
    return importlib.import_module(name + ".planning.policy").load_policy(file)
