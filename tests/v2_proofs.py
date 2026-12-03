"""SMT certificates for the local transition relations used by the controller."""
from pathlib import Path
import json
import math

import numpy as np
import z3 as z


def contracts():
    old, target, actual, cap, margin, fraction = z.Reals("old target actual cap margin fraction")
    limit = z.RealVal("1.7453292519943295")
    clamp = lambda x, lo, hi: z.If(x < lo, lo, z.If(x > hi, hi, x))
    delta = target - old
    lead = old - actual
    toward = -lead
    remaining = z.If(z.Abs(lead) <= margin, delta, clamp(delta, z.If(toward < 0, toward, 0),
                                                         z.If(toward > 0, toward, 0)))
    advance = remaining * fraction
    step = clamp(advance, z.If(-margin-lead < 0, -margin-lead, 0),
                 z.If(margin-lead > 0, margin-lead, 0))
    yield "steer.stationary", [z.Abs(old) <= limit, z.Abs(actual) <= limit, z.Abs(target) <= limit,
                                cap > 0, margin > 0, fraction > 0, fraction <= 1, z.Abs(advance) <= cap], \
        z.And(z.Abs(old + step) <= limit, z.Abs(step) <= cap)
    rpm, peak, decel = z.Reals("rpm peak decel")
    scale = z.If(peak > decel, (peak-decel)/peak, 0)
    yield "traction.brake", [peak > 0, z.Abs(rpm) <= peak, decel > 0], \
        z.And(rpm * (rpm * scale) >= 0, z.Abs(rpm * scale) <= z.Abs(rpm), z.Abs(rpm * scale - rpm) <= decel)
    vx, vy, w, rx, ry, wx, wy = z.Reals("vx vy w rx ry wx wy")
    yield "body.reference-offset", [], z.And(vx-w*(wy-ry) == (vx+w*ry)-w*wy,
                                              vy+w*(wx-rx) == (vy-w*rx)+w*wx)
    dx, dy, sine, cosine = z.Reals("dock_dx dock_dy dock_sin dock_cos")
    lateral = z.Abs(dx*sine + dy*cosine)
    acquired = z.And(z.Abs(dx) <= z.RealVal(".22"), z.Abs(dy) <= z.RealVal(".004"),
                     z.Abs(sine) <= z.RealVal(".018"))
    retained = z.Abs(dy) + z.Abs(dx) * z.Abs(sine) <= z.RealVal(".008")
    yield "dock.run-in-lateral-budget", [z.Abs(cosine) <= 1, z.Or(acquired, retained)], lateral <= z.RealVal(".008")
    t, since, last, period, delay = z.Ints("t since last period delay")
    still, duplicate = z.Bools("still duplicate")
    start = z.If(z.Not(still), -1, z.If(z.Or(since < 0, t-last > period), t, since))
    release = z.And(z.Not(duplicate), start >= 0, t-start >= 200)
    yield "standstill.fresh-dwell-ms", [t >= last, period == 20, duplicate == (t == last)], \
        z.Implies(release, z.And(still, t > last, start == since, t-since >= 200))
    # At either physical stop endpoint, a gap starts a new witness at t.
    # On each later release step, the retained start came from an uninterrupted
    # run of eligible observations. This is the induction step for a ticket.
    eligible = z.Bool("eligible")
    next_start = z.If(z.Not(eligible), -1, z.If(z.Or(since < 0, t-last > period), t, since))
    confirmed = z.And(next_start >= 0, t-next_start >= 200)
    yield "ticket.consecutive-stop-receipts", [period == 20, t >= last, last >= 0, since <= last], \
        z.Implies(confirmed, z.And(eligible, since >= 0, next_start == since, t-last <= period))
    first, second = z.Ints("first second")
    yield "delay.fifo", [first < second, z.Or(*[delay == v for v in (0,20,40,60,80)])], \
        z.And(first+delay < second+delay, z.Implies(second+delay <= t, first+delay <= t))
    raw, lower, remaining_s = z.Reals("raw lower remaining_s")
    min_tau = z.If(lower < remaining_s, lower, remaining_s)
    tau = clamp(raw, min_tau, remaining_s)
    yield "m1.clamped-duration", [remaining_s > 0, lower >= z.RealVal(".02")], \
        z.And(tau > 0, tau <= remaining_s, z.Or(tau >= z.RealVal(".02"), tau == remaining_s))
    ticks, used = z.Ints("ticks used")
    yield "episode.deadline-rank", [ticks >= 1, used >= 1, used <= ticks], \
        z.And(ticks-used >= 0, ticks-used < ticks)


def verify():
    names = []
    for name, assumptions, conclusion in contracts():
        solver = z.Solver()
        solver.set(timeout=15000)
        solver.add(*assumptions)
        if solver.check() != z.sat:
            raise ValueError(f"{name}: inconsistent or unknown preconditions")
        solver.add(z.Not(conclusion))
        verdict = solver.check()
        if verdict != z.unsat:
            raise ValueError(f"{name}: {verdict}, {solver.reason_unknown() if verdict == z.unknown else solver.model()}")
        names.append(name)
    return names


def network_bounds(weights, head):
    """Absolute enclosure of both fp32 affine layers with a ReLU between them."""
    bound = 1.000002  # GateB public input validation; actions are one-hot.
    for index in (0, 1):
        w = np.abs(weights[f"{head}_w{index}"].astype(np.float64))
        b = np.abs(weights[f"{head}_b{index}"].astype(np.float64))
        # At most 2*n+1 binary32 operations per dot. gamma < 0.000013
        # for n<=100. Widen also for denormals/flush-to-zero in BLAS.
        assert w.shape[1] <= 100
        bound = 1.001 * (w @ np.broadcast_to(bound, w.shape[1]) + b) + 1e-34
        assert np.isfinite(bound).all() and (bound < np.finfo(np.float32).max).all()
    return math.ceil(bound.item())


def weight_certificates(root):
    result = {}
    for fit in (386761, 591832):
        folder = root / "evidence/sim2sim/fast-bundles/M1" / str(fit)
        with np.load(folder / "networks.npz", allow_pickle=False) as net:
            result[fit] = {head: network_bounds(net, head) for head in ("value", "residual")}
    return result


if __name__ == "__main__":
    print(json.dumps({"unsat": verify(), "head_abs_bounds": weight_certificates(Path.cwd())}, indent=2))
