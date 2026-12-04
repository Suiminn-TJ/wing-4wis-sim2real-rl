"""The surrogate preserves the actor ABI, dose semantics, and batched transition bounds."""
import math

import pytest
import torch

from wing_mj.vector_env import VectorEnv, choose_device


def scripted(env):
    outputs = []
    for value in (5, 5, 0, 6, 1, 5, 5, 5):
        obs, mask, critic = env.observation()
        assert obs.shape == (env.batch, 100) and critic.shape == (env.batch, 4)
        assert mask.shape == (env.batch, 7) and mask.any(1).all()
        assert torch.isfinite(obs).all() and obs.abs().max() <= 1.
        action = torch.where(mask[:, value], value, 5)
        result = env.step(action)
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result[:, 1], .02 * result[:, 5])
        assert (result[:, 1] > 0).all() and (result[:, 5] <= 225).all()
        assert env.state[:, 22:26].abs().max() <= math.radians(100.00001)
        outputs.append(result.cpu())
    return torch.stack(outputs)


def test_cpu_vector_is_reproducible_and_ignores_inactive_lanes():
    a, b = (VectorEnv(16, seed=27, device="cpu", threads=2) for _ in range(2))
    torch.testing.assert_close(scripted(a), scripted(b), rtol=0, atol=0)
    state = a.state.clone()
    result = a.step(torch.full((16,), -1, dtype=torch.int64))
    assert not result.any()
    torch.testing.assert_close(a.state, state, rtol=0, atol=0)


def test_cuda_and_cpu_match_for_the_same_planar_state():
    if choose_device("auto") != "cuda":
        pytest.skip("no compatible CUDA runtime")
    a, b = VectorEnv(16, seed=311, device="cpu", threads=2), VectorEnv(16, seed=311, device="cuda")
    b.state.copy_(a.state)
    torch.testing.assert_close(scripted(a), scripted(b), rtol=2.e-4, atol=2.e-4)
