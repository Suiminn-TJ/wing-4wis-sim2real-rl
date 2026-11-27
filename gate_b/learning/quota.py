"""Assign whole episodes to slots at reset; never select transitions by outcome."""
import numpy as np


class EpisodeQuota:
    def __init__(self, episodes, n_envs):
        if episodes < 1 or n_envs < 1:
            raise ValueError("positive episode and slot counts required")
        self.total = episodes
        self.assigned = np.arange(n_envs)
        self.next_id = n_envs
        self.finished = 0
        self.records = []
        self.live_steps = 0
        self.unallocated_steps = 0
        self.expert_steps = 0
        self.times = np.zeros(n_envs)
        self.counts = np.zeros(n_envs, dtype=int)

    @property
    def live(self):
        return self.assigned < self.total

    def record(self, dones, infos, teachers):
        live = self.live
        self.live_steps += int(live.sum())
        self.unallocated_steps += int((~live).sum())
        self.expert_steps += int((teachers & live).sum())
        self.times += np.array([row["tau_s"] for row in infos])*live
        self.counts += live.astype(int)
        for i in np.flatnonzero(dones & live):
            self.records.append(dict(id=int(self.assigned[i]),slot=int(i),steps=int(self.counts[i]),
                                     sim_s=float(self.times[i]),reason=infos[i].get("reason")))
            self.finished += 1
            self.assigned[i] = self.next_id
            self.next_id += 1
            self.times[i] = 0
            self.counts[i] = 0

    def summary(self):
        if self.finished != self.total or sorted(r["id"] for r in self.records) != list(range(self.total)):
            raise ValueError("incomplete episode ledger")
        return dict(episodes=self.finished,steps=self.live_steps,expert_prefix=self.expert_steps,
                    allocated_learner_steps=self.live_steps-self.expert_steps,
                    unallocated_peer_steps=self.unallocated_steps,records=self.records)
