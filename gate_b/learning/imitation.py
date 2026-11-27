"""Masked BC on equal-weight classes; DAgger labels the actual visited public states."""
import numpy as np
import torch


def masked_bc_loss(policy, public, masks, labels, weights):
    law = policy.get_distribution(public, action_masks=masks)
    labels = labels.long()
    if not law.mask.gather(1, labels[:, None]).all():
        raise ValueError("an expert label violates the observed physical mask")
    importance = weights[labels]
    return -(importance * law.log_prob(labels)).sum() / importance.sum()


def fit_bc(policy, examples, *, epochs, batch_size=128, seed=0, lr=3e-4):
    if not examples:
        raise ValueError("BC requires labeled interactions")
    device = policy.device
    public, masks, labels = (torch.as_tensor(np.stack(v), device=device)
                             for v in zip(*examples))
    counts = labels.long().bincount(minlength=7).float()
    weights = torch.where(counts > 0, counts.sum() / counts.clamp(min=1), 0)
    opt = torch.optim.Adam(policy.actor.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(examples))
        for first in range(0, len(order), batch_size):
            batch = order[first:first + batch_size]
            opt.zero_grad()
            loss = masked_bc_loss(policy, public[batch].float(), masks[batch], labels[batch], weights)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    return losses


def collect_dagger(env, policy, expert, *, episodes, mixing, seed=0, ledger=None):
    """The VecEnv supplies one public expert label per reached state, including learner deviations."""
    from sb3_contrib.common.maskable.utils import get_action_masks
    if not 0 <= mixing <= 1 or episodes < 1:
        raise ValueError("invalid DAgger mixture or episode count")
    rng = np.random.default_rng(seed)
    obs = env.reset()
    from .quota import EpisodeQuota
    quota=EpisodeQuota(episodes,env.num_envs)
    examples = []
    while quota.live.any():
        masks = get_action_masks(env)
        labels = np.asarray([expert(row.copy(), mask.copy()) for row, mask in zip(obs["actor"], masks)],
                            dtype=np.int64)
        if np.any((labels < 0) | (labels > 6)) or not masks[np.arange(env.num_envs), labels].all():
            raise ValueError("expert proposed an illegal action")
        for i in np.flatnonzero(quota.live):
            examples.append((obs["actor"][i].copy(), masks[i].copy(), labels[i]))
        with torch.no_grad():
            public = torch.as_tensor(obs["actor"], dtype=torch.float32, device=policy.device)
            learner = policy.get_distribution(public, masks).get_actions(True).cpu().numpy()
        guided = rng.random(env.num_envs) < mixing
        actions = np.where(guided, labels, learner)
        obs, _, dones, infos = env.step(actions)
        quota.record(dones,infos,guided)
    if ledger is not None:
        ledger.update(quota.summary())
    return examples
