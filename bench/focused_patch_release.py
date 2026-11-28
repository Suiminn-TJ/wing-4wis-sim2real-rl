"""Bind the three offline repairs to the earlier physical acceptance and the revised B4 bundle."""
import argparse
from pathlib import Path

from gate_b.learning.episode_store import atomic_json, read, sha
from gate_b.learning.focus_protocol import PATCH_GATE, PRIOR_BATCH, PROJECT
from gate_b.planning import load_expert
from gate_b.planning.policy import PUBLIC_SOURCE
from gate_b.tournament_eval.bundle import publish


def qualify(model):
    area = PATCH_GATE.parent
    prior = read(PRIOR_BATCH / "teacher-release.json")
    checks = {name: read(area / name) for name in
              ("m1-exit.json", "shared-mask.json", "b5-sampling.json", "onnx32.json", "registration.json")}
    m1 = checks["m1-exit.json"]
    if m1["snapshots"] != 106 or m1["choices"]["archived"] != {"0": 106}:
        raise ValueError("missing original 106 dead-zone decisions")
    for name in ("pricing_only", "pricing_and_mask"):
        choices = m1["choices"][name]
        if set(choices)-{"5", "1"} or sum(choices.values()) != 106:
            raise ValueError("exit pricing did not reverse all 106 rankings")
    mask = checks["shared-mask.json"]
    replay = mask["archived_replay"]
    if not mask["passed"] or not mask["fixed_modes_unchanged"] or replay["scenarios"] != 72:
        raise ValueError("shared physical mask did not pass its replay")
    bc = checks["b5-sampling.json"]
    if not (bc["per_episode_cap"] == 128 and bc["all_strata_retained"] and bc["reproducible_sample"]
            and bc["stage_action_episode_weight_test"] and bc["archived_training_only"]["episodes"] == 24):
        raise ValueError("BC episode and phase allocation contract failed")
    models = checks["onnx32.json"]["models"]
    if len(models) != 3 or any(m["rows"] != 32 or m["identical_actions"] != 32 or m["illegal_nonzero"]
                                for m in models.values()):
        raise ValueError("revised masks failed native versus ONNX parity")
    cfg = checks["registration.json"]
    if not (cfg["train_episodes_per_seed"] == 240 and cfg["eval_first"] == 72 and cfg["clock_does_not_restart"]):
        raise ValueError("different focused budget")
    load_expert(model)
    original = Path(prior["model"])
    if sha(original.parent/"timing.json") != sha(model.parent/"timing.json"):
        raise ValueError("the calibrated B4 timing coefficients changed")
    manifest = publish(area/"bundles", "B4", None, model)
    paths = set(PUBLIC_SOURCE) | {"gate_b/learning/training_job.py", "gate_b/learning/imitation.py",
             "gate_b/tournament_eval/server.py", "gate_b/learning/focus_protocol.py", "gate_b/learning/focus_eval.py"}
    receipt = dict(passed=True, previous_batch="m2-focus8h-01", historical_development_model=prior["model"],
                   prior_teacher_sha256=prior["model_sha256"], original_physical_score_sha256=prior["score_sha256"],
                   model=str(model), model_sha256=sha(model), deployment_sha256=sha(manifest),
                   timing_sha256=sha(model.parent/"timing.json"),
                   worlds={str(a): sha(PROJECT/f"build/gate-scene/gate-minus{abs(a)}.world") for a in (-30,-40)},
                   sources={name: sha(PROJECT/name) for name in sorted(paths)},
                   checks={str((area/name).relative_to(PROJECT)): sha(area/name) for name in sorted(checks)})
    atomic_json(PATCH_GATE, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    print(qualify(parser.parse_args().model.resolve(strict=True))["model_sha256"])
