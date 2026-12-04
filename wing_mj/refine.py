"""Verify paired source-validation evidence before publishing weights."""
import math

from .collect import digest
from .protocol import validation_cases
from .train import read


def verify_validation(folder, score, model):
    """Pair outcomes by the registered seed identity before calculating flips or ranking."""
    from scipy.stats import trim_mean
    expected = validation_cases()
    model_hash = digest(model)
    rows = [read(folder/"episodes"/f"{i:05d}"/"episode.json") for i in range(len(expected))]
    for i,(r,case) in enumerate(zip(rows,expected,strict=True)):
        job = r["assignment"]
        if (job["case"]!=case or job["id"]!=i or job["mode"]!="validate"
                or job["policy_sha256"]!=model_hash or r["expert_calls"]!=0
                or r["success"]!=(r["reason"]=="success")
                or r["trajectory_sha256"]!=digest(folder/"episodes"/f"{i:05d}"/"trajectory.npz")):
            raise ValueError(f"unpaired source-validation receipt in {folder} at {i}")
    capped = [r["elapsed_s"] if r["success"] else 135. for r in rows]
    if (score["n"]!=len(rows) or score["success"]!=sum(r["success"] for r in rows)
            or score["terminal"]!=[r["reason"] for r in rows]
            or score["elapsed_s"]!=[r["elapsed_s"] for r in rows]
            or not math.isclose(score["capped_iqm_s"], float(trim_mean(capped,.25)), abs_tol=1e-8)):
        raise ValueError(f"source-validation metrics do not match receipts in {folder}")
