"""Timed, masked PPO; demonstration prefixes never enter an on-policy minibatch."""

import numpy as np
import torch
from torch.nn import functional as F
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.utils import obs_as_tensor

from gate_b.reward import smdp_gae
from gate_b.observations import SLICES
from .policy import AsymmetricPolicy, LegalActions


class TimedBuffer(MaskableDictRolloutBuffer):
    def reset(self):
        super().reset()
        shape = (self.buffer_size, self.n_envs)
        self.durations = np.zeros(shape)
        self.next_values = np.zeros(shape)
        self.terminated = np.zeros(shape, dtype=bool)
        self.episode_ends = np.zeros(shape, dtype=bool)
        self.learner = np.zeros(shape, dtype=bool)
        self.used = 0

    def add(self, *args, duration, next_values, terminated, episode_ends, learner, **kwargs):
        for key, value in (("durations", duration), ("next_values", next_values),
                           ("terminated", terminated), ("episode_ends", episode_ends), ("learner", learner)):
            getattr(self, key)[self.pos] = value
        super().add(*args, **kwargs)

    def finish(self):
        self.used = self.buffer_size if self.full else self.pos
        k = slice(0,self.used)
        adv, ret = smdp_gae(self.rewards[k], self.values[k], self.next_values[k], self.durations[k],
                            self.terminated[k], self.episode_ends[k], self.gamma, self.gae_lambda)
        self.advantages[k] = adv
        self.returns[k] = ret

    def get(self, batch_size=None):
        if not self.used:
            raise RuntimeError("rollout has not finished")
        if not self.generator_ready:
            self.observations = {k:self.swap_and_flatten(v[:self.used]) for k,v in self.observations.items()}
            for k in ("actions","values","log_probs","advantages","returns","action_masks"):
                setattr(self,k,self.swap_and_flatten(getattr(self,k)[:self.used]))
            self.generator_ready = True
        # The upstream dict buffer flattens environment first, then the time axis.
        indices = np.random.permutation(np.flatnonzero(self.learner[:self.used].T.reshape(-1)))
        size = batch_size or self.buffer_size * self.n_envs
        for i in range(0, len(indices), size):
            yield self._get_samples(indices[i:i+size])


class TimedMaskablePPO(MaskablePPO):
    def __init__(self, policy=AsymmetricPolicy, env=None, *, expert=None, start_horizon=0,
                 anchor_beta=.1, **kwargs):
        if start_horizon < 0 or not 0 <= anchor_beta <= 1:
            raise ValueError("invalid curriculum or anchor weight")
        self.expert = expert
        self.start_horizon = start_horizon
        self.anchor_beta = anchor_beta
        self.decision_index = None
        self.quota = None
        kwargs.setdefault("rollout_buffer_class", TimedBuffer)
        super().__init__(policy, env, **kwargs)

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "expert", "decision_index", "quota"]

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps, use_masking=True):
        if not use_masking:
            raise ValueError("specify a mask ablation in the environment; preserve the Mode-Switch & Handover FSM interlock")
        self.policy.set_training_mode(False)
        buf = rollout_buffer
        buf.reset()
        n = env.num_envs
        if self.decision_index is None or len(self.decision_index) != n:
            self.decision_index = np.zeros(n, dtype=int)
        callback.on_rollout_start()
        for _ in range(n_rollout_steps):
            if self.quota is not None and not self.quota.live.any():
                break
            eligible = self.quota.live.copy() if self.quota is not None else np.ones(n,dtype=bool)
            before = self._last_obs
            masks = get_action_masks(env).astype(bool)
            self.decision_index[self._last_episode_starts] = 0
            prefix = round(self.start_horizon * max(0., self._current_progress_remaining))
            teachers = eligible & (self.decision_index < prefix) & (before["actor"][:,SLICES["phase"]] == 0)
            with torch.no_grad():
                inputs = obs_as_tensor(before, self.device)
                law = self.policy.get_distribution(inputs, masks)
                actions = law.get_actions().cpu().numpy()
                values = self.policy.predict_values(inputs)
                for i in np.flatnonzero(teachers):
                    proposed = (self.expert(before["actor"][i].copy(), masks[i].copy()) if self.expert
                                else env.env_method("expert_action", indices=int(i))[0])
                    if not 0 <= int(proposed) < 7 or not masks[i,int(proposed)]:
                        raise ValueError("invalid JSRL prefix action")
                    actions[i] = int(proposed)
                log_probs = law.log_prob(torch.as_tensor(actions, device=self.device))
            new_obs, rewards, dones, infos = env.step(actions)
            self.num_timesteps += n
            callback.update_locals(locals())
            if not callback.on_step():
                return False
            self._update_info_buffer(infos, dones)
            times = np.array([info["tau_s"] for info in infos], dtype=float)
            if not (np.isfinite(times) & (times > 0)).all():
                raise ValueError("each macro-action must advance finite, positive simulation time")
            trunc = np.array([bool(info.get("TimeLimit.truncated",False)) for info in infos])
            terminated = dones & ~trunc
            if any(t and i.get("reason",i.get("outcome"))=="timeout" for i,t in zip(infos,trunc)):
                raise ValueError("Gate B hard horizon must be a true terminal")
            with torch.no_grad():
                next_v = self.policy.predict_values(obs_as_tensor(new_obs, self.device)).flatten().cpu().numpy()
                next_v[terminated] = 0
                for i in np.flatnonzero(dones & trunc):
                    # new_obs[i] already belongs to the next episode under SubprocVecEnv.
                    last = self.policy.obs_to_tensor(infos[i]["terminal_observation"])[0]
                    next_v[i] = self.policy.predict_values(last).item()
            buf.add(before, actions[:,None], rewards, self._last_episode_starts, values, log_probs,
                    action_masks=masks, duration=times, next_values=next_v, terminated=terminated,
                    episode_ends=dones, learner=eligible & ~teachers)
            if self.quota is not None:
                self.quota.record(dones,infos,teachers)
            self._last_obs = new_obs
            self._last_episode_starts = dones
            self.decision_index += 1
        buf.finish()
        callback.on_rollout_end()
        return True

    def learn_episodes(self, episodes, callback=None):
        """Allocate exactly N complete Gazebo episodes to training across the three workers."""
        from .quota import EpisodeQuota
        self.quota = EpisodeQuota(episodes, self.n_envs)
        self.decision_index = None
        _, cb = self._setup_learn(total_timesteps=episodes,callback=callback)
        self._current_progress_remaining = 1.
        cb.on_training_start(locals(),globals())
        try:
            while self.quota.live.any():
                if not self.collect_rollouts(self.env,cb,self.rollout_buffer,self.n_steps):
                    raise RuntimeError("episode-budgeted training was interrupted")
                self._current_progress_remaining = 1. - self.quota.finished / episodes
                self.train()
                self.logger.dump(step=self.num_timesteps)
            return self.quota.summary()
        finally:
            cb.on_training_end()
            self.quota = None

    def train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        progress = max(0., self._current_progress_remaining)
        beta = self.anchor_beta * progress
        if beta and not self.policy.anchor_ready.item():
            raise ValueError("freeze an imitation anchor before KL training, or explicitly use anchor_beta=0")
        clip = self.clip_range(progress)
        vf_clip = self.clip_range_vf(progress) if self.clip_range_vf else None
        metrics = []
        for _ in range(self.n_epochs):
            early = False
            for data in self.rollout_buffer.get(self.batch_size):
                law = self.policy.get_distribution(data.observations, data.action_masks)
                logp = law.log_prob(data.actions)
                diff = logp-data.old_log_prob
                ratio = diff.exp()
                approx_kl = ((ratio-1)-diff).detach().mean()
                if self.target_kl is not None and approx_kl.item() > 1.5*self.target_kl:
                    early = True
                    break
                adv = data.advantages
                if self.normalize_advantage and adv.numel() > 1:
                    adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
                surrogate = torch.minimum(ratio*adv, ratio.clamp(1-clip,1+clip)*adv)
                pred = self.policy.predict_values(data.observations).flatten()
                if vf_clip is not None:
                    pred = data.old_values+(pred-data.old_values).clamp(-vf_clip,vf_clip)
                vloss = F.mse_loss(pred,data.returns)
                entropy = law.entropy().mean()
                kl = torch.zeros((),device=self.device)
                if beta:
                    with torch.no_grad():
                        anchor = LegalActions(self.policy.anchor(data.observations["actor"]),data.action_masks)
                    kl = law.kl_to(anchor).mean()
                loss = -surrogate.mean()+self.vf_coef*vloss-self.ent_coef*entropy+beta*kl
                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(),self.max_grad_norm)
                self.policy.optimizer.step()
                metrics.append([float(x.detach()) for x in (loss,vloss,entropy,kl,approx_kl)])
            self._n_updates += 1
            if early:
                break
        self.logger.record("train/learner_steps",int(self.rollout_buffer.learner.sum()))
        self.logger.record("train/expert_prefix_steps",int((~self.rollout_buffer.learner[:self.rollout_buffer.used]).sum()))
        self.logger.record("train/anchor_beta",beta)
        if metrics:
            for key,value in zip(("loss","value_loss","entropy","anchor_kl","approx_kl"),np.mean(metrics,axis=0)):
                self.logger.record("train/"+key,float(value))
