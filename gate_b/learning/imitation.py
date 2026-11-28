"""Episode-capped imitation on public states with balanced mission stages and teacher actions."""
import numpy as np
import torch


def _expert_log_prob(policy, public, masks, labels):
    law = policy.get_distribution(public, action_masks=masks)
    labels = labels.long()
    if not law.mask.gather(1, labels[:, None]).all():
        raise ValueError("an expert label violates the observed physical mask")
    return law.log_prob(labels)


def masked_bc_loss(policy, public, masks, labels, weights):
    scores = _expert_log_prob(policy, public, masks, labels)
    importance = weights[labels.long()]
    return -(importance * scores).sum() / importance.sum()


EPISODE_SAMPLE_CAP = 128
STAGES = ("p1", "patrol", "p5_approach", "p5_dock")


def mission_stages(public):
    from gate_b.observations import SLICES
    from gate_b.onboard_pose import DOCK_RADIUS_M

    near_next = public[:, SLICES["lookahead"]]
    patrol = public[:, SLICES["phase"]] > 0.5
    final = patrol & (near_next[:, :2] == near_next[:, 2:]).all(axis=1)
    docking = final & (np.linalg.norm(near_next[:, :2], axis=1) * 8. <= DOCK_RADIUS_M)
    return patrol.astype(np.int8) + final + docking


def episode_indices(stages, labels, seed, episode, cap=EPISODE_SAMPLE_CAP):
    """Round robin over observed stages, and within each stage over observed labels."""
    if len(stages) != len(labels) or cap < 1:
        raise ValueError("invalid imitation episode")
    if len(labels) <= cap:
        return np.arange(len(labels))
    rng = np.random.default_rng(np.random.SeedSequence([seed, episode]))
    stages_order = rng.permutation(np.unique(stages))
    groups = {}
    actions = {}
    for stage in stages_order:
        actions[stage] = list(rng.permutation(np.unique(labels[stages == stage])))
        for label in actions[stage]:
            rows = np.flatnonzero((stages == stage) & (labels == label))
            groups[stage, label] = list(rng.permutation(rows))
    selected = []
    while len(selected) < cap:
        for stage in stages_order:
            if actions[stage]:
                label = actions[stage].pop(0)
                pool = groups[stage, label]
                selected.append(pool.pop())
                if pool:
                    actions[stage].append(label)
                if len(selected) == cap:
                    break
    return np.sort(selected)


def example_weights(stages, labels, episodes=None):
    """Equal stage mass, then equal observed action mass, then equal contributing episode mass."""
    if len(labels) == 0:
        raise ValueError("empty imitation dataset")
    if episodes is None:
        episodes = np.zeros(len(labels), dtype=int)
    if not (len(stages) == len(labels) == len(episodes)):
        raise ValueError("inconsistent imitation identities")
    groups, membership, counts = np.unique(np.column_stack((stages, labels, episodes)),
                                          axis=0, return_inverse=True, return_counts=True)
    cells, cell_of_group, n_episodes = np.unique(groups[:, :2], axis=0, return_inverse=True, return_counts=True)
    active_stages, stage_of_cell, n_actions = np.unique(cells[:, 0], return_inverse=True, return_counts=True)
    mass = 1. / (len(active_stages) * n_actions[stage_of_cell[cell_of_group]] * n_episodes[cell_of_group])
    return (mass / counts)[membership] * len(labels)


def fit_bc(policy, examples, *, epochs, batch_size=128, seed=0, lr=3e-4, sample_weights=None):
    if not examples:
        raise ValueError("BC requires labeled interactions")
    device = policy.device
    stacked = [np.stack(v) for v in zip(*examples)]
    if sample_weights is None:
        sample_weights = example_weights(mission_stages(stacked[0]), stacked[2])
    if (np.shape(sample_weights) != (len(examples),) or not np.isfinite(sample_weights).all()
            or np.min(sample_weights) <= 0):
        raise ValueError("invalid imitation sample weights")
    public, masks, labels = (torch.as_tensor(v, device=device) for v in stacked)
    weights = torch.as_tensor(sample_weights / np.mean(sample_weights), dtype=torch.float32, device=device)
    opt = torch.optim.Adam(policy.actor.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(examples))
        for first in range(0, len(order), batch_size):
            batch = order[first:first + batch_size]
            opt.zero_grad()
            scores = _expert_log_prob(policy, public[batch].float(), masks[batch], labels[batch])
            # Use dataset-normalized weights. Normalizing again within each batch
            # would discard their effect for singleton and last partial batches.
            loss = -(weights[batch] * scores).mean()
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
    slots = [[] for _ in range(env.num_envs)]
    examples = []
    while quota.live.any():
        masks = get_action_masks(env)
        labels = np.asarray([expert(row.copy(), mask.copy()) for row, mask in zip(obs["actor"], masks)],
                            dtype=np.int64)
        if np.any((labels < 0) | (labels > 6)) or not masks[np.arange(env.num_envs), labels].all():
            raise ValueError("expert proposed an illegal action")
        for i in np.flatnonzero(quota.live):
            slots[i].append((obs["actor"][i].copy(), masks[i].copy(), labels[i]))
        with torch.no_grad():
            public = torch.as_tensor(obs["actor"], dtype=torch.float32, device=policy.device)
            learner = policy.get_distribution(public, masks).get_actions(True).cpu().numpy()
        guided = rng.random(env.num_envs) < mixing
        actions = np.where(guided, labels, learner)
        obs, _, dones, infos = env.step(actions)
        for i in np.flatnonzero(dones & quota.live):
            states, _, targets = zip(*slots[i])
            indices = episode_indices(mission_stages(np.stack(states)), np.asarray(targets), seed, int(quota.assigned[i]))
            examples.extend(slots[i][j] for j in indices)
            slots[i].clear()
        quota.record(dones,infos,guided)
    if ledger is not None:
        ledger.update(quota.summary())
    return examples
