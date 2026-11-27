"""Screen each concurrency, then confirm the selected rollout configuration on 50 common seeds."""
import argparse
import json
from pathlib import Path
import time

from cohort_benchmark import DEST, run
from cohort_sync import publish


def choose(rows):
    """Prefer the smallest healthy concurrency at 1.50, subject to the 3-vs-2 gain rule."""
    usable = {n:r["aggregate_rtf"] for n,r in rows.items() if r["healthy"]}
    if not usable: return None
    good = sorted(n for n, rtf in usable.items() if rtf >= 1.50)
    if good:
        if good[0] == 2 and 3 in good and usable[3] >= 1.10 * usable[2]:
            return 3
        return good[0]
    return max(usable, key=lambda n: (usable[n], -n))


def suite(prefix):
    quick, formal = {}, {}
    def ensure(stage, n):
        label = f"{prefix}{'screen' if stage=='quick' else 'formal'}-{n}"
        file = DEST / label / "summary.json"
        if file.is_file():
            result = json.loads(file.read_text())
            assert result["stage"] == stage and result["instances"] == n
            return result
        return run(n, stage, label)

    for n in (1, 2, 3):
        quick[n] = ensure("quick", n)
    candidate = choose(quick)
    # A failed quick gate is diagnostic. An all-low stop needs complete, healthy formal evidence.
    remaining = sorted((n for n in quick if quick[n]["healthy"] and n != candidate),
                       key=lambda n:quick[n]["aggregate_rtf"], reverse=True)
    if candidate is not None:
        for n in [candidate, *remaining]:
            formal[n] = ensure("formal", n)
            if formal[n]["healthy"] and formal[n]["aggregate_rtf"] >= 1.50:
                break
    selected = choose(formal)
    if selected is None:
        outcome = "incomplete: no healthy formal result"
    elif formal[selected]["aggregate_rtf"] >= 1.50:
        outcome = "continue: at or above 1.50"
    elif formal[selected]["aggregate_rtf"] >= 1.43:
        outcome = "continue: 1.43 to below 1.50"
    elif len(formal) == 3 and all(r["healthy"] for r in formal.values()):
        outcome = "pause: all three verified below 1.43"
    else:
        outcome = "incomplete: missing healthy formal evidence for an all-low stop"
    out = {"quick":quick,"formal":formal,"selected":selected,"outcome":outcome}
    publish(DEST / f"{prefix}decision.json",out)
    print(f"selected={selected} outcome={outcome}",flush=True)
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefix", default="")
    p.add_argument("--wait-screen-one", action="store_true",help="attach to an already running first screen")
    args=p.parse_args()
    if "/" in args.prefix or args.prefix in (".",".."): p.error("invalid prefix")
    if args.wait_screen_one:
        target=DEST / f"{args.prefix}screen-1" / "summary.json"
        deadline=time.monotonic()+600
        while not target.is_file() and time.monotonic()<deadline: time.sleep(.5)
        if not target.is_file(): raise SystemExit("first screen did not produce evidence")
    suite(args.prefix)
