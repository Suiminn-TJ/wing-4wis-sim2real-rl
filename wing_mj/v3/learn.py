"""Masked SMDP PPO, successful-trajectory SFT, and public-history auxiliary supervision."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gate_b.learning.export import export_actor
from gate_b.reward import GAMMA, LAMBDA
from .route import WIDTH

HISTORY, PARTIAL, ENCODED = 96, 16, 32
GRADIENT_CLIP, AUXILIARY_WEIGHT = .5, .15


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(HISTORY, ENCODED), nn.Tanh())
        self.policy = nn.Sequential(nn.Linear(WIDTH - HISTORY + ENCODED, 64), nn.Tanh(),
                                    nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 7))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=.01 if layer is self.policy[-1] else 1.414)
                nn.init.zeros_(layer.bias)

    def forward(self, public):
        encoded = self.history(public[..., -HISTORY:])
        return self.policy(torch.cat((public[..., :-HISTORY], encoded), dim=-1))


class Learner(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.actor = Actor()
        self.critic = nn.Sequential(nn.Linear(WIDTH + 4, 64), nn.Tanh(), nn.Linear(64, 64),
                                    nn.Tanh(), nn.Linear(64, 1))
        self.aux = nn.Linear(ENCODED, 4) if arm == 3 else None
        self.anchor = None

    def freeze_anchor(self):
        self.anchor = deepcopy(self.actor).eval().requires_grad_(False)

    def value(self, public, privileged):
        return self.critic(torch.cat((public, privileged), -1)).squeeze(-1)

    def publish(self, path, sample, masks):
        public = np.asarray(sample, dtype=np.float32)
        legal = np.asarray(masks, dtype=bool)
        interface = {"actor": SimpleNamespace(shape=(WIDTH,))}
        return export_actor(SimpleNamespace(actor=self.actor, observation_space=interface), path, public, legal)


def masked_log_probs(logits, mask):
    return logits.masked_fill(~mask, -1.e9).log_softmax(-1)


def select(model, public, mask, rng):
    logp = masked_log_probs(model.actor(public), mask)
    action = torch.multinomial(logp.exp(), 1, generator=rng)
    return action.squeeze(-1), logp.gather(-1, action).squeeze(-1)


def imitate(model, expert, device, seed):
    public, masks, actions = expert
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=3.e-4)
    losses = []
    for _ in range(5):
        for index in torch.randperm(len(actions), generator=generator).split(1024):
            xx, mm, aa = (data[index].to(device) for data in (public, masks, actions))
            loss = F.nll_loss(masked_log_probs(model.actor(xx), mm), aa)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.actor.parameters(), GRADIENT_CLIP)
            optimizer.step()
        losses.append(float(loss.detach()))
    model.freeze_anchor()
    return losses


def gae(rows, tail):
    reward, tau, done, values, live = (torch.stack([r[k] for r in rows]) for k in (5, 6, 7, 8, 9))
    advantage = torch.zeros_like(values)
    running = torch.zeros_like(tail)
    for k in range(len(rows) - 1, -1, -1):
        next_value = tail if k == len(rows) - 1 else values[k + 1]
        discount = GAMMA ** tau[k] * (~done[k])
        residual = reward[k] + discount * next_value - values[k]
        running = (residual + discount * (LAMBDA ** tau[k]) * running) * live[k]
        advantage[k] = running
    return advantage[live], (advantage + values)[live], live


def update(model, optimizer, rows, next_value, rng, *, warming=False, beta=0., dense=()):
    with torch.no_grad():
        advantage, targets, live = gae(rows, next_value)
        xx, mask, critic, act, old = [torch.stack([r[k] for r in rows])[live] for k in range(5)]
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1.e-5)
    minibatches = [idx for _ in range(4) for idx in
                   torch.randperm(len(act), generator=rng, device=xx.device).split(2048)]
    groups = [(prefix, tick, lane) for prefix, ticks, lanes in dense
              for tick, lane in zip(ticks.split(8192), lanes.split(8192), strict=True)]
    assignments = np.array_split(np.arange(len(groups)), len(minibatches))
    kl_mean = aux_total = aux_count = 0.
    for j, idx in enumerate(minibatches):
        optimizer.zero_grad(set_to_none=True)
        loss = .5 * (model.value(xx[idx], critic[idx]) - targets[idx]).square().mean()
        if not warming:
            logp = masked_log_probs(model.actor(xx[idx]), mask[idx])
            ratio = (logp.gather(1, act[idx, None])[:, 0] - old[idx]).exp()
            loss -= torch.minimum(ratio * advantage[idx], ratio.clamp(.8, 1.2) * advantage[idx]).mean()
            if beta:
                with torch.no_grad():
                    expert = masked_log_probs(model.anchor(xx[idx]), mask[idx])
                kl = (logp.exp() * (logp - expert)).sum(-1).mean()
                loss += beta * kl
                kl_mean += float(kl.detach())
        loss.backward()
        count = sum(len(groups[i][1]) for i in assignments[j])
        for i in assignments[j]:
            prefix, ticks, lanes = groups[i]
            ticks = ticks.to(device=xx.device, dtype=torch.float32)
            history = torch.cat((prefix[lanes].to(xx.device), ticks[:, :PARTIAL]), -1)
            prediction = model.aux(model.actor.history(history))
            score = F.smooth_l1_loss(prediction, ticks[:, PARTIAL:], reduction="sum") / 4
            (AUXILIARY_WEIGHT * score / count).backward()
            aux_total += float(score.detach())
            aux_count += len(ticks)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite PPO loss")
        nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP, error_if_nonfinite=True)
        optimizer.step()
    return dict(loss=float(loss.detach()), kl=kl_mean / len(minibatches), beta=beta,
                aux_samples=int(aux_count), aux_loss=(aux_total / aux_count if aux_count else None))
