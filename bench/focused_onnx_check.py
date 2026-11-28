"""Compare trained PyTorch actors and their deployed ONNX graphs under the revised mask."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from gate_b.actions import actor_progress_mask
from gate_b.learning.episode_store import atomic_json, sha
from gate_b.learning.smdp_ppo import TimedMaskablePPO


def check(root):
    result = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    for method, variant, graph in (("b5", "primary", "dagger"), ("m2", "primary", "m2"),
                                   ("m2", "no-steering", "m2")):
        folder = root / "learning" / method / variant / "7321"
        artifact = json.loads((folder / "training.json").read_bytes())["artifacts"][graph]
        for key in ("zip", "onnx"):
            if sha(folder / artifact[key]) != artifact[key+"_sha256"]:
                raise ValueError(f"changed {key} weights for {method}/{variant}")
        policy = TimedMaskablePPO.load(folder / artifact["zip"], device="cpu").policy
        actor = ort.InferenceSession(str(folder / artifact["onnx"]), sess_options=options,
                                     providers=["CPUExecutionProvider"])
        # Eight training episodes, four decision positions each. No evaluation data.
        features, masks = [], []
        episodes = sorted(folder.glob("episodes/*/trajectory.npz"))[:8]
        for episode in episodes:
            with np.load(episode, allow_pickle=False) as t:
                for i in np.linspace(0, len(t["actor"])-1, 4, dtype=int):
                    x = t["actor"][i]
                    features.append(x)
                    masks.append(actor_progress_mask(x, t["mask"][i]))
        x = np.stack(features).astype(np.float32)
        legal = np.stack(masks)
        if x.shape != (32, 100) or not legal.any(axis=1).all():
            raise ValueError("expected 32 legal public frames")
        with torch.inference_mode():
            law = policy.get_distribution(torch.from_numpy(x), action_masks=torch.from_numpy(legal))
            reference = law.distribution.probs.numpy()
        predicted, actions = actor.run(None, {"public": x, "masks": legal})
        np.testing.assert_allclose(predicted, reference, atol=1e-6, rtol=3e-6)
        np.testing.assert_array_equal(actions, reference.argmax(axis=1))
        if np.any(predicted[~legal] != 0):
            raise ValueError("illegal ONNX probability")
        result[f"{method}/{variant}"] = dict(rows=len(x), identical_actions=len(x),
            max_abs_probability_error=float(np.max(np.abs(predicted-reference))),
            illegal_nonzero=0, checkpoint_sha256=artifact["zip_sha256"], onnx_sha256=artifact["onnx_sha256"])
    return dict(passed=True, source="archived training episodes; no Gazebo", models=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.run)
    atomic_json(args.output, result)
    print(json.dumps(result))
