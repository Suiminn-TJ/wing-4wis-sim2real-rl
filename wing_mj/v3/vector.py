"""Torch/CuPy wrapper around the shared V3 option and planar chassis kernel."""
from functools import lru_cache
import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch

from wing_mj.vector_env import choose_device
from .route import LEVELS, WIDTH, training_route

SOURCE = Path(__file__).with_suffix(".cc")
STATE, DENSE_TICKS, DENSE_WIDTH = 136, 225, 20
BINDINGS = {"v3_reset": (6, 3), "v3_view": (9, 4), "v3_step": (8, 4),
            "v3_command": (3, 0), "v3_legacy": (3, 0)}
BANK = 32


@lru_cache(maxsize=1)
def library():
    cxx = os.environ.get("CXX") or shutil.which("c++") or str(
        Path.home() / ".local/wing-sim/bin/x86_64-conda-linux-gnu-c++")
    cache = Path.home() / ".cache/wing-vector"
    cache.mkdir(parents=True, exist_ok=True)
    version = subprocess.check_output([cxx, "--version"])
    exam = SOURCE.parents[2] / "gate_b/exam_geometry.h"
    digest = hashlib.sha256(SOURCE.read_bytes() + exam.read_bytes() + version).hexdigest()[:20]
    path = cache / ("v3-" + digest + ".so")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as stage:
            product = Path(stage) / "vector.so"
            subprocess.run([cxx, "-O3", "-fopenmp", "-shared", "-fPIC", str(SOURCE), "-o", str(product)],
                           check=True)
            os.replace(product, path)
    dll = ct.CDLL(str(path))
    for name, (pointers, integers) in BINDINGS.items():
        fn = getattr(dll, name)
        tail = ([ct.c_float, ct.c_int, ct.c_void_p] if name == "v3_command" else
                [ct.c_float, ct.c_void_p, ct.c_void_p, ct.c_void_p] if name == "v3_legacy" else
                [ct.c_int] * integers)
        fn.argtypes = [ct.c_void_p] * pointers + tail
        fn.restype = None
    dll.v3_wall_min.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int]
    dll.v3_wall_min.restype = ct.c_double
    dll.v3_tag.argtypes = [ct.c_void_p] * 3 + [ct.c_float, ct.c_float, ct.c_void_p]
    dll.v3_tag.restype = None
    return dll


def meta(ref):
    return np.array([len(ref.samples), ref.length, float(ref.closed_end)], dtype=np.float32)


def frame(p):
    return np.array([*p.pose, *p.twist, *p.angles, *p.rpm, p.mode], dtype=np.float32)


def command(ref, p, s, action):
    metadata, measured = meta(ref), frame(p)
    out = np.zeros(5, dtype=np.float32)
    if p.valid:
        library().v3_command(ref.samples.ctypes.data, metadata.ctypes.data, measured.ctypes.data,
                             s, action, out.ctypes.data)
    return out


def legacy(ref, p, station, history, elapsed):
    metadata, measured = meta(ref), frame(p)
    h = np.zeros((6, 16), dtype=np.float32)
    if len(history):
        h[-len(history):] = history
    old, mask = np.zeros(100, dtype=np.float32), np.zeros(7, dtype=np.float32)
    if not p.valid:
        mask[6] = 1
        return old, mask.astype(bool)
    library().v3_legacy(ref.samples.ctypes.data, metadata.ctypes.data, measured.ctypes.data,
                        station, h.ctypes.data, old.ctypes.data, mask.ctypes.data)
    old[51] = max(0., 1. - elapsed / 135)
    return old.clip(-1, 1), mask.astype(bool)


class VectorRoutes:
    def __init__(self, seed, batch, device="cuda", threads=4, bank=0, auxiliary=False, baseline=False):
        self.device = choose_device(device)
        self.batch, self.threads, self.auxiliary, self.baseline = batch, threads, auxiliary, baseline
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        refs = [training_route(seed * 100000 + bank * 1000 + i + BANK * level, level)
                for level in range(len(LEVELS)) for i in range(BANK)]
        self.fingerprints = tuple(r.fingerprint for r in refs)
        self.stride = max(len(r.samples) for r in refs)
        geometry = np.zeros((len(refs), self.stride, 6), np.float32)
        for i, ref in enumerate(refs):
            geometry[i, :len(ref.samples)] = ref.samples
        self.geometry = torch.as_tensor(geometry, device=self.device)
        self.meta = torch.from_numpy(np.stack(list(map(meta, refs)))).to(self.device)
        self.state = self.zeros(batch, STATE)
        self.history, self.choices = self.zeros(batch, 96), self.zeros(batch, 8)
        self.actor, self.masks, self.critic = self.zeros(batch, WIDTH), self.zeros(batch, 7), self.zeros(batch, 4)
        self.old = self.zeros(batch, 100) if baseline else self.zeros(1)
        self.output = self.zeros(batch, 7)
        self.dense = self.zeros(batch, DENSE_TICKS, DENSE_WIDTH) if auxiliary else self.zeros(1)
        self.level = 0
        if self.device == "cuda":
            import cupy
            self.cupy = cupy
            self.kernels = cupy.RawModule(code=SOURCE.read_text(), options=("--std=c++11",))
        else:
            self.kernels = library()
        self.reset(torch.ones(batch, dtype=torch.bool, device=self.device))

    def zeros(self, *shape):
        return torch.zeros(shape, device=self.device)

    def invoke(self, name, arrays, *flags):
        args = self.batch, self.stride, self.threads, *flags
        if self.device == "cuda":
            cp = self.cupy
            with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                self.kernels.get_function(name)(((self.batch + 63) // 64,), (64,),
                                                (*map(cp.from_dlpack, arrays), *map(np.int32, args)))
        else:
            getattr(self.kernels, name)(*(a.data_ptr() for a in arrays), *args)

    def reset(self, rows):
        draw = torch.rand((self.batch, 8), device=self.device, generator=self.rng)
        lo, rpm, delay, _, _ = LEVELS[self.level]
        choices = torch.stack(((draw[:, 0] * BANK).floor() + BANK * self.level,
                               lo + (.9 - lo) * draw[:, 1], rpm + (50 - rpm) * draw[:, 2],
                               (draw[:, 3] * (delay // 20 + 1)).floor(),
                               .018 * (draw[:, 4] - .5), .018 * (draw[:, 5] - .5),
                               .028 * (draw[:, 6] - .5), .98 + .035 * draw[:, 7]), dim=1)
        self.choices.copy_(torch.where(rows[:, None], choices, self.choices))
        self.invoke("v3_reset", (self.state, self.choices, self.geometry, self.meta, self.history, rows.float()))

    def observe(self):
        self.invoke("v3_view", (self.state, self.choices, self.geometry, self.meta, self.history,
                                self.actor, self.masks, self.critic, self.old), int(self.baseline))
        return self.actor, self.masks.bool(), self.critic

    def step(self, actions):
        self.invoke("v3_step", (self.state, self.choices, self.geometry, self.meta, self.history,
                                actions.float().contiguous(), self.output, self.dense), int(self.auxiliary))
        return self.output
