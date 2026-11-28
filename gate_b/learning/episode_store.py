"""Crash-safe, seed-bound training episodes. The native terminal is authoritative."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from gate_b.reward import TERMINAL_BONUS, potential, transition_reward


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def synced_replace(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as out:
            writer(out)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_json(path, data):
    encoded = (json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n").encode()
    synced_replace(path, lambda out: out.write(encoded))


def read(path):
    return json.loads(Path(path).read_bytes())


def append(f, row):
    f.write((json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n").encode())
    f.flush()
    os.fsync(f.fileno())


def raw_rows(path):
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line)
            elif f.tell() != path.stat().st_size:
                raise RuntimeError("damaged training journal")


def terminal_reply(pending, native):
    score = native["score"]
    tau = native["terminal_s"] - pending["time"]
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("invalid recovered native terminal time")
    reward, terms = transition_reward(tau, pending["potential"], potential(score["remaining_m"],
        score["heading_error_rad"]), score["min_clearance_m"],
        bool(score["p1_reached"]) and not pending["collected_p1"], native["outcome"])
    return dict(kind="response", reward=reward, tau_s=tau, reason=native["outcome"],
                physics=native["metrics"], executed_action=pending["executed_action"],
                shield_intervention=pending["action"]!=pending["executed_action"], reward_terms=terms)


def seal(base, attempt, spec, weights):
    """Finish an intact journal, including the narrow native-commit/broker-reply crash window."""
    result = base/"episode.json"
    if result.exists():
        row = read(result)
        if (row["assignment"]!=spec or row["behavior_sha256"]!=weights
                or row["trajectory_sha256"]!=sha(base/"trajectory.npz")):
            raise ValueError(f"assignment, behavior or stored samples changed: {base}")
        return row
    header = attempt/"reset.json"
    journal = attempt/"actions.jsonl"
    if not header.exists() or not journal.exists():
        return None
    run = read(header)
    if run["assignment"]!=spec or run["behavior_sha256"]!=weights:
        raise ValueError("attempt belongs to a different preregistration")
    lines = list(raw_rows(journal))
    if any(r["kind"] != ("request" if i%2==0 else "response") for i,r in enumerate(lines)):
        raise ValueError("training journal event order")
    native_path = Path(run["terminal_path"]) if run.get("terminal_path") else None
    native = read(native_path) if native_path and native_path.is_file() else None
    if native is not None and (native["seed"]!=spec["scene_seed"] or native["options"]["layout"]!=spec["layout"]
            or native["generation"]!=run["generation"] or native["slot"]!=spec["slot"]):
        raise RuntimeError("native terminal belongs to a different registered episode")
    if len(lines)%2 and native is not None:
        lines.append(terminal_reply(lines[-1],native))
    if len(lines)<2 or len(lines)%2 or not lines[-1].get("reason"):
        if native is not None:
            raise RuntimeError("recorded physical terminal lacks the corresponding action journal")
        return None
    req, rep = lines[::2], lines[1::2]
    if any(item["reason"] is not None for item in rep[:-1]) or rep[-1]["reason"] not in TERMINAL_BONUS:
        raise ValueError("incorrect training episode termination")
    if run["source"]=="gazebo" and (native is None or native["outcome"]!=rep[-1]["reason"]):
        raise ValueError("business episode has no matching physical terminal")
    arrays = {k:np.asarray([r[k] for r in req], dtype=dt) for k,dt in
              (("actor",np.float32),("critic",np.float32),("mask",bool),("hard_mask",bool),
               ("label",np.int8),("action",np.int8),("teacher",bool))}
    arrays.update({k:np.asarray([r[k] for r in rep],dtype=dt) for k,dt in
                   (("reward",np.float32),("tau_s",np.float64),("executed_action",np.int8))})
    if not (np.isfinite(arrays["tau_s"]) & (arrays["tau_s"]>0)).all():
        raise ValueError("invalid physical time in trajectories")
    total_s = float(arrays["tau_s"].sum())
    if native and abs(native["terminal_s"]-native["start_s"]-total_s)>1e-6:
        raise ValueError("native terminal and decision history disagree")
    traj = base/"trajectory.npz"
    synced_replace(traj,lambda f: np.savez_compressed(f, **arrays))
    # Preserve the original complete decision log with lossless compression.
    gz = attempt/"actions.jsonl.gz"
    def compress(out):
        with gzip.GzipFile(fileobj=out,mode="wb",mtime=0) as compressed, journal.open("rb") as src:
            shutil.copyfileobj(src,compressed)
    synced_replace(gz,compress)
    row = dict(assignment=spec,source=run["source"],behavior_sha256=weights,attempt=attempt.name,
               trajectory_sha256=sha(traj),raw_journal_sha256=sha(gz),
               native_terminal=str(native_path) if native else None,native_sha256=sha(native_path) if native else None,
               reason=rep[-1]["reason"],sim_s=total_s,steps=len(req),teacher_steps=int(arrays["teacher"].sum()),
               shield_interventions=sum(int(r["shield_intervention"]) for r in rep),
               return_sum=sum(r["reward"] for r in rep),physics=rep[-1]["physics"])
    atomic_json(result,row)
    journal.unlink()
    return row
