"""Summarize an append-only wing simulation benchmark evidence file."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * p
    lo = math.floor(k)
    return values[lo] + (values[math.ceil(k)] - values[lo]) * (k - lo)


def summarize(records):
    meta = next(r for r in records if r["kind"] == "run")
    rows = [r for r in records if r["kind"] == "episode" and not r["warmup"]]
    warmups = [r for r in records if r["kind"] == "episode" and r["warmup"]]
    valid = [r for r in rows if r["ok"]]
    seconds = sum(r["sim_s"] for r in valid)
    busy = sum(r["active_wall_s"] for r in rows)
    total = sum(r["total_wall_s"] for r in rows)
    rates = [r["sim_s"] / r["total_wall_s"] for r in valid]
    result = {"kind": "summary", "planned": meta["episodes"], "attempted": len(rows),
              "passed": len(valid), "warmup_attempts": len(warmups),
              "warmup_failures": sum(not r["ok"] for r in warmups),
              "failed": len(rows) - len(valid), "valid_sim_s": seconds,
              "active_wall_s": busy, "total_wall_s": total,
              "active_rtf": seconds / busy if busy else None,
              "end_to_end_rtf": seconds / total if total else None,
              "per_episode_e2e_median": median(rates) if rates else None,
              "per_episode_e2e_p10": quantile(rates, 0.1),
              "peak_gzserver_rss_kib": max((r["gzserver_rss_kib"] for r in rows), default=0),
              "peak_bench_rss_kib": max((r["bench_rss_kib"] for r in rows), default=0),
              "peak_system_swap_used_kib": max((r["swap_used_kib"] for r in rows), default=0)}
    official = (len(valid) == len(rows) == meta["episodes"] == 50 and
                len(warmups) == meta["warmup"] == 3 and all(r["ok"] for r in warmups)
                and meta["duration"] == 30 and not meta["no_lidar"] and not meta["drop_command"])
    result["complete_lidar_50x30"] = official
    # Scene identity and qualification of its geometry are reviewed beside this evidence.
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.file.read_text().splitlines() if line.strip()]
    print(json.dumps(summarize(records), indent=2))
