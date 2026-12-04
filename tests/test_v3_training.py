import numpy as np
import pytest
import torch

from wing_mj.v3.learn import Learner, masked_log_probs, update
from wing_mj.v3.vector import VectorRoutes


def test_cuda_cpu_macro_and_public_view_agree():
    pytest.importorskip("cupy")
    if not torch.cuda.is_available():
        pytest.skip("CUDA conformance requires the training device")
    cpu = VectorRoutes(31001, 3, "cpu", auxiliary=True, baseline=True)
    gpu = VectorRoutes(31001, 3, "cuda", auxiliary=True, baseline=True)
    for name in ("choices", "state", "history"):
        getattr(gpu, name).copy_(getattr(cpu, name))
    cpu.step(torch.tensor([5, 1, 0]))
    gpu.step(torch.tensor([5, 1, 0], device="cuda"))
    for lhs, rhs in zip(cpu.observe(), gpu.observe(), strict=True):
        torch.testing.assert_close(lhs, rhs.cpu(), atol=6.e-5, rtol=1.e-4)
    torch.testing.assert_close(cpu.output, gpu.output.cpu(), atol=6.e-5, rtol=1.e-4)
    assert cpu.output[:, 4].min() > 0


def test_critic_warmup_preserves_actor_and_aux_head_has_no_onnx_slots(tmp_path):
    model = Learner(3, 31001)
    rng = torch.Generator().manual_seed(17)
    features = torch.randn(4, 213, generator=rng).clamp(-1, 1)
    masks = torch.ones(4, 7, dtype=torch.bool)
    masks[:, 4] = False
    critic = torch.zeros(4, 4)
    flags = torch.ones(4, dtype=torch.bool)
    zero = torch.zeros(4, dtype=torch.long)
    ones = torch.ones(4)
    rewards = torch.tensor([1., 2., 3., 4.])
    with torch.no_grad():
        old = masked_log_probs(model.actor(features), masks)[:, 0]
        values = model.value(features, critic)
    before = [p.detach().clone() for p in model.actor.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    row = (features, masks, critic, zero, old, rewards, ones, flags, values, flags)
    receipt = update(model, optimizer, [row], torch.zeros(4), rng, warming=True)
    assert receipt["beta"] == 0 and receipt["aux_samples"] == 0
    for a, b in zip(before, model.actor.parameters(), strict=True):
        assert torch.equal(a, b)
    model.freeze_anchor()
    dense = [(features[:, -80:], torch.zeros(5, 20), torch.tensor([0, 0, 1, 2, 3]))]
    receipt = update(model, optimizer, [row], torch.zeros(4), rng, beta=0., dense=dense)
    assert receipt["beta"] == 0 and receipt["aux_samples"] == 5
    exported = model.publish(tmp_path / "actor.onnx", features.detach().numpy(), masks.numpy())
    assert exported["inputs"] == ["public", "masks"]
    assert exported["illegal_nonzero_probabilities"] == 0
    assert not any("aux" in name or "critic" in name for name in exported["graph_initializers"])


def test_native_exam_interrupts_inside_a_twenty_millisecond_command():
    from wing_mj.v3.native import CorridorExam, NativeRoute, _ExamStop
    from wing_mj.v3.route import domain, training_route

    seed = 31999
    ref = training_route(seed, 0)
    with NativeRoute(ref, domain(seed, 0, native=True), seed) as plant:
        _, mask, _ = plant.observe()
        assert mask[5]
        result = plant.step(5, auxiliary=True)
        assert not result.outcome
        assert plant.exam.steps == round(plant.elapsed * 1000)
        assert np.isfinite(result.dense).all()
        assert len(result.dense) == round(result.tau/.02)
        exam = plant.exam
        assert isinstance(exam, CorridorExam)
        plant.physics.data.qpos[1] = ref.samples[0, 4] - .22
        before = exam.steps
        with pytest.raises(_ExamStop):
            plant.physics.step(np.zeros(4), np.zeros(4))
        assert 0 < exam.steps - before < 20
