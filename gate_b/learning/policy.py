"""The deployment network has two inputs: public features and a legal-action mask."""
import copy

from ..observations import ACTOR_N, ACTOR_HISTORY_N

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


class LegalActions:
    def __init__(self, logits, masks):
        self.mask = torch.as_tensor(masks, dtype=torch.bool, device=logits.device)
        if self.mask.ndim == 1 and logits.ndim == 2 and logits.shape[0] == 1:
            self.mask = self.mask.unsqueeze(0)
        if self.mask.shape != logits.shape or not self.mask.any(dim=-1).all():
            raise ValueError("every policy row needs seven mask bits and a legal action")
        self.distribution = Categorical(logits=logits.masked_fill(~self.mask, -torch.inf))

    def get_actions(self, deterministic=False):
        return (self.distribution.logits.argmax(dim=-1) if deterministic
                else self.distribution.sample())

    def log_prob(self, actions):
        return self.distribution.log_prob(actions.long().reshape(-1))

    def entropy(self):
        return self.distribution.entropy()

    def kl_to(self, reference):
        # Avoid the undefined difference -inf - -inf outside the common support.
        ours = self.distribution.logits.masked_fill(~self.mask, 0)
        theirs = reference.distribution.logits.masked_fill(~self.mask, 0)
        return (self.distribution.probs * (ours - theirs)).sum(dim=-1)


def network(n_input, n_output, gain):
    layers = nn.Sequential(nn.Linear(n_input, 64), nn.Tanh(), nn.Linear(64, 64),
                           nn.Tanh(), nn.Linear(64, n_output))
    for layer in layers:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2) if layer is not layers[-1] else gain)
            nn.init.zeros_(layer.bias)
    return layers


class AsymmetricPolicy(MaskableActorCriticPolicy):
    def _build(self, lr_schedule):
        spaces = self.observation_space.spaces
        width, = spaces["actor"].shape
        if width not in (ACTOR_N, ACTOR_HISTORY_N) or spaces["critic"].shape!=(4,) or self.action_space.n!=7:
            raise ValueError("unsupported actor, critic or action space")
        self.actor = network(width, 7, .01)
        self.critic = network(width+4, 1, 1.)
        self.anchor = copy.deepcopy(self.actor).requires_grad_(False)
        self.register_buffer("anchor_ready", torch.tensor(False))
        self.optimizer = self.optimizer_class(
            (p for p in self.parameters() if p.requires_grad), lr=lr_schedule(1),
            **self.optimizer_kwargs)

    def freeze_anchor(self):
        """Take the BC/DAgger snapshot once, after pretraining, before PPO."""
        self.anchor.load_state_dict(self.actor.state_dict())
        self.anchor_ready.fill_(True)

    def get_distribution(self, obs, action_masks=None):
        public = obs["actor"] if isinstance(obs, dict) else obs
        if action_masks is None:
            raise ValueError("Gate B requires an explicit public action mask")
        return LegalActions(self.actor(public), action_masks)

    def predict_values(self, obs):
        return self.critic(torch.cat((obs["actor"], obs["critic"]), dim=-1))

    def forward(self, obs, deterministic=False, action_masks=None):
        law = self.get_distribution(obs, action_masks)
        action = law.get_actions(deterministic)
        return action, self.predict_values(obs), law.log_prob(action)

    def evaluate_actions(self, obs, actions, action_masks=None):
        law = self.get_distribution(obs, action_masks)
        return self.predict_values(obs), law.log_prob(actions), law.entropy()


class DeployActor(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, public, masks):
        logits = self.actor(public).masked_fill(~masks, -torch.inf)
        return torch.softmax(logits, dim=-1), torch.argmax(logits, dim=-1)
