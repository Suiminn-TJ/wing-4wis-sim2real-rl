"""Freeze all source-selected deployments before opening the Gazebo target suite."""
import argparse
import json
import shutil
from pathlib import Path

from gate_b.tournament_eval.bundle import locate, publish, sha, verify
from .protocol import FIT_METHODS, FIT_SEEDS, OUT, RUN, freeze

BUNDLES = OUT / "bundles"
RELEASE = OUT / "target-release.json"


def selected(root, method, fit, *, receipt_name="refined-selection.json"):
    group = "m1" if method.startswith("M1") else method.lower()
    area = root / str(fit) / group
    receipt = area / receipt_name
    point = json.loads(receipt.read_bytes())
    physical_parity=None
    if method.startswith("M1"):
        variant = method.lower()
        directory = Path(point["models"]).resolve(strict=True)
        directory.relative_to(area.resolve())
        model = directory / variant / "model.json"
        score = point["variants"][variant]
        parity = None
    else:
        model = area / point["artifacts"]["onnx"]
        score = point["validation"] if method.startswith("M2") else point
        parity = point["artifacts"]["onnx_parity"]
        if (point["artifacts"]["onnx_sha256"] != sha(model) or parity["inputs"] != ["public","masks"]
                or not 32 <= parity["rows"] == parity["identical_actions"]
                or parity["illegal_nonzero_probabilities"] != 0):
            raise ValueError(f"source ONNX proof failed: {model}")
        from .frozen_parity import parity as real_parity
        physical_parity=real_parity(area,point)
    return model, dict(selected_sha256=sha(receipt), model_sha256=sha(model),
                       source_n=score["n"], success=score["success"],
                       capped_iqm_s=score["capped_iqm_s"], onnx_parity=parity,physical_source_parity=physical_parity)


def seal(source=RUN):
    src = OUT / "source-release.json"
    gate = json.loads(src.read_bytes())
    if gate["passed"] is not True:
        raise ValueError("source physical calibration did not pass")
    from .train import held_gate
    held_gate()
    result = {}
    best = {}
    for method in FIT_METHODS:
        records = {}
        for fit in FIT_SEEDS:
            path, info = selected(source, method, fit)
            manifest = publish(BUNDLES, method, fit, path, registered_seeds=FIT_SEEDS)
            info["manifest_sha256"] = sha(manifest)
            if method == "M1":
                head, proof = (path.parent.parent / "value-and-time.onnx", path.parent.parent / "head-parity.json")
                parity = json.loads(proof.read_bytes())
                if (parity.get("rows") != 32 or parity.get("onnx_sha256") != sha(head)
                        or parity.get("network_sha256") != sha(path.parent / "networks.npz")
                        or parity.get("inputs") != ["public","option"]):
                    raise ValueError("source value/residual ONNX proof differs from deployed planning weights")
                shared = OUT / "source-onnx" / "M1" / str(fit)
                shared.mkdir(parents=True, exist_ok=True)
                info["heads"] = {}
                for file in (head,proof):
                    saved = shared / file.name
                    if saved.exists() and sha(saved) != sha(file):
                        raise ValueError(f"selected head previously frozen with different bytes: {saved}")
                    if not saved.exists():
                        shutil.copyfile(file,saved)
                    info["heads"][file.name] = sha(saved)
            records[str(fit)] = info
        best[method] = max(FIT_SEEDS, key=lambda fit: (
            records[str(fit)]["success"], -records[str(fit)]["capped_iqm_s"]))
        result[method] = records
    for method, fit in [("B2",None),("B3",None),("B4",None),("B5",7321)]:
        m = locate(OUT.parent / "milestone3-final/bundles", method, fit)
        verify(m, method, fit)
        result["B5-archived" if fit else method] = {"archive_sha256": sha(m)}
    freeze(RELEASE, dict(artifacts=result, selected_on_source=best,
                         source_release_sha256=sha(src), convergence_protocol_sha256=sha(OUT/"convergence-extension.json"), target_protocol_sha256=sha(OUT/"target-protocol.json"),
                         selection_rule="Maximum source validation successes, then minimum capped IQM, then registered fit order."))
    return RELEASE


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=RUN)
    print(seal(parser.parse_args().source))
