"""Cross-world reset check and common monotonic start for independently clocked ROS domains."""
import json
from pathlib import Path
import time


def publish(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value))
    temp.replace(path)


def isolate(bench, cohort, worker):
    count = json.loads((cohort / "settings.json").read_text())["instances"]
    deadline = time.monotonic() + 140
    while (bench.clock is None or bench.clock < 2 or not bench.reset.service_is_ready()
           or bench.pub.get_subscription_count() != 1):
        bench.spin(deadline)
    clock_before, rewinds = bench.clock, bench.rewinds
    publish(cohort / f"joined-{worker}.json", {"clock": clock_before})
    while not all((cohort / f"joined-{i}.json").is_file() for i in range(count)):
        bench.spin(deadline)
    if worker == 0:
        future = bench.reset.call_async(bench.empty.Request())
        while not future.done() or bench.rewinds == rewinds:
            bench.spin(deadline)
        future.result()
        publish(cohort / "reset-zero.json", {"clock_after": bench.clock})
    else:
        while not (cohort / "reset-zero.json").is_file():
            bench.spin(deadline)
    until = bench.clock + .3
    while bench.clock < until:
        bench.spin(deadline)
    observed = bench.rewinds - rewinds
    result = {"worker": worker, "clock_before": clock_before, "clock_after": bench.clock,
              "rewinds_during_worker_zero_reset": observed, "pass": observed == int(worker == 0)}
    publish(cohort / f"isolation-{worker}.json", result)
    if not result["pass"]:
        raise RuntimeError(f"Cross-worker reset isolation failed: {result}")
    while not all((cohort / f"isolation-{i}.json").is_file() for i in range(count)):
        bench.spin(deadline)


def formal_barrier(bench, cohort, worker):
    publish(cohort / f"ready-{worker}.json", {"monotonic": time.monotonic()})
    release = cohort / "release.json"
    deadline = time.monotonic() + 360
    while not release.is_file():
        bench.spin(deadline)
    start = json.loads(release.read_text())["monotonic"]
    while time.monotonic() < start:
        time.sleep(min(.02, max(0., start - time.monotonic())))
