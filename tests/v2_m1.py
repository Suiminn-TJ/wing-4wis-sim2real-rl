"""Replay a reachable M1 switch boundary and the original frozen planner."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from gate_b.planning.model import DT, option, project
from gate_b.planning.policy import load_policy

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "evidence/sim2sim/fast-bundles/M1/591832/model.json"
FOLDER = Path.home() / "wing_mujoco_runs/sim2sim-01/591832/m1/fit-300/valid-m1/episodes/00006"


def packet():
    receipt = json.loads((FOLDER / "episode.json").read_bytes())
    tape = FOLDER / "trajectory.npz"
    assert hashlib.sha256(tape.read_bytes()).hexdigest() == receipt["trajectory_sha256"]
    assert receipt["assignment"]["policy_sha256"] == hashlib.sha256(POLICY.read_bytes()).hexdigest()
    with np.load(tape, allow_pickle=False) as archive:
        return archive["actor"][4508], archive["mask"][4508], int(archive["action"][4508])


def test_no_translation_inside_compulsory_halt():
    x, mask, _ = packet()
    action = 5
    assert mask[action] and 0 < x[51]*135 < .51
    q = option(x, action)
    # The first command tick and the moving-mode wait precede any traction.
    duration = DT + q.physical[3]
    assert q.physical[3] == .2 and q.remaining > duration
    next_x, _ = project(x, mask, q, duration)
    assert np.linalg.norm(next_x[34:36] - x[34:36])*8 < 1e-7
    assert np.max(np.abs(next_x[8:12])) <= .5/450


def test_original_m1_still_replays_same_decision():
    x, mask, action = packet()
    planner = load_policy(POLICY)
    assert planner.act(x, mask) == action


def test_frozen_m1_actor_isolated():
    from gate_b.tournament_eval.deployment import TournamentActor
    x, mask, action = packet()
    with TournamentActor(POLICY.with_name("manifest.json"), "M1", 591832) as actor:
        assert actor.act(x, mask) == action
        assert actor.identity["source_sha256"]["gate_b/planning/model.py"] == json.loads(
            POLICY.read_text())["public_source"]["gate_b/planning/model.py"]


def test_candidate_planner_matches_outer_p1_capture_boundary():
    from gate_b.planning.checks import example
    from gate_b.planning.model import PublicHorizon, reference
    x = example()
    x[27] = 0.
    x[28:32] = (.028746/6, 0., 0., 1.)
    x[32] = 1.
    assert reference(x, 5, (0,0))[0] > 0
    assert option(x, 5).physical[6] == 0.
    assert PublicHorizon.from_root(x).capture_m == .023


def test_frozen_calibrated_b4_still_serves_as_expert():
    from gate_b.planning.policy import load_expert
    model = ROOT/"evidence/milestone3-final/bundles/B4/static/model.json"
    x, mask, _ = packet()
    action = load_expert(model)(x, mask)
    assert mask[action]
