"""Two independent, epoch-bound FIFO links on the native simulation clock."""
from collections import deque
from dataclasses import dataclass
import math


def stamp_ns(sim_s):
    if not math.isfinite(sim_s):
        raise ValueError("non-finite simulation timestamp")
    return round(sim_s * 1_000_000_000)


@dataclass(frozen=True)
class Delivery:
    source_ns: int
    arrival_ns: int
    value: object


class DelayLink:
    """Packets can neither mature during a pause nor survive an epoch reset."""

    def __init__(self, delay_ms):
        if delay_ms not in (0, 20, 40, 60, 80):
            raise ValueError("expected an added one-way delay of 0, 20, 40, 60, or 80 ms")
        self.delay_ms = int(delay_ms)
        self.epoch = None

    def reset(self, epoch):
        self.epoch = epoch
        self.pending = deque()
        self.sent_ns = None
        self.now_ns = None
        self.sent = self.received = 0
        self.min_ns = self.max_ns = None
        self.samples = []

    def _check(self, epoch):
        if self.epoch is None or epoch != self.epoch:
            raise ValueError("packet belongs to a different simulation epoch")

    def send(self, epoch, sim_s, value):
        self._check(epoch)
        now = stamp_ns(sim_s)
        if ((self.sent_ns is not None and now <= self.sent_ns)
                or (self.now_ns is not None and now < self.now_ns)):
            raise ValueError("duplicate or rewound send stamp within an epoch")
        self.pending.append((now, value))
        self.sent_ns = now
        self.sent += 1

    def receive(self, epoch, sim_s):
        self._check(epoch)
        now = stamp_ns(sim_s)
        if self.now_ns is not None and now < self.now_ns:
            raise ValueError("simulation clock rewound without a new epoch")
        self.now_ns = now
        ready = []
        while self.pending and self.pending[0][0] + self.delay_ms * 1_000_000 <= now:
            source, value = self.pending.popleft()
            age = now - source
            self.received += 1
            self.min_ns = age if self.min_ns is None else min(self.min_ns, age)
            self.max_ns = age if self.max_ns is None else max(self.max_ns, age)
            if len(self.samples) < 4:
                self.samples.append([source, now])
            self.last = [source, now]
            ready.append(Delivery(source, now, value))
        return ready

    def summary(self):
        return dict(configured_ms=self.delay_ms, sent=self.sent, received=self.received,
                    pending=len(self.pending), min_ns=self.min_ns, max_ns=self.max_ns,
                    first_pairs_ns=self.samples, last_pair_ns=self.last if self.received else None)
