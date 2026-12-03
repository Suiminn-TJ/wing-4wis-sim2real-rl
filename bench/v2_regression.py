"""Run the published first-stage tests once against one frozen source cohort."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
TESTS = ["tests/test_invariants.py", "tests/test_golden_regression.py", "tests/test_golden_sensor_clock.py"]


def candidates():
    raw = subprocess.check_output(
        ["git","ls-files","-z","--cached","--others","--exclude-standard"],cwd=ROOT)
    paths = sorted(os.fsdecode(k) for k in raw.split(b"\0") if k)
    return {k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest()
            for k in paths if k.split("/")[0] not in ("evidence","assets","vendor")
            and Path(k).suffix.lower() != ".md" and (ROOT/k).is_file() and not (ROOT/k).is_symlink()}


def evidence_digests(out):
    names = {"case.json","result.json","initial.json","decisions.csv","decisions.jsonl","deployment.json","native.npz","exam-native-tail.npz","contacts.csv.gz",
             "controls.jsonl.gz","gate-conditions.csv","dr-transport.jsonl","native-window.json","pytest.xml",
             "samples.jsonl","trajectory-regression.json","h16-intervals-ns.json","original-delayed-rpm.json",
             "sensor-clock-attestation.json","native-sensor-clock.csv","native-imu.bin","ros-imu-link.jsonl",
             "startup-public.jsonl","physics-attestation.json","ros-joint-receipts.csv","ros-offers.txt"}
    result = {}
    for p in sorted(out.rglob("*")):
        if p.name in names and p.is_file():
            digest = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda:stream.read(2**20), b""):
                    digest.update(block)
            result[str(p.relative_to(out))] = digest.hexdigest()
    return result


def group(test):
    if "test_four_condition_full_route[" in test:
        if "[mujoco-" in test:
            return "mujoco"
        if test.endswith(("[gazebo-nominal]","[gazebo-friction]")):
            return "gazebo-slot2"
        if test.endswith(("[gazebo-steer]","[gazebo-extreme]")):
            return "gazebo-slot3"
        raise ValueError(f"unregistered condition: {test}")
    return "invariants" if test.startswith(TESTS[0]+"::") else "golden"


def route_gate(cases):
    engines = {"mujoco", "gazebo"}
    conditions = {"nominal", "friction", "steer", "extreme"}
    expected = {(e, c) for e in engines for c in conditions}
    complete = (len(cases) == len(expected)
                and {(c["engine"], c["condition"]) for c in cases} == expected)
    safe = complete and all(c["method"] == "M1" and c["observed_hits"] == 0
                            and c["min_clearance_m"] >= .050 and "wheel_feedback" in c for c in cases)
    finishes = [c for c in cases if c["reason"] == "success" and c["true_p5_mm"] <= 50.
                and set(c.get("native_dwells") or {}) == {"P1", "P5"}
                and all(w["qualified"] for w in c["native_dwells"].values())]
    misses = [c for c in cases if c not in finishes]
    # Each dose must show a real handoff and both engines must complete. For
    # the alternative criterion, account for every other trial on its native
    # clock: a timeout with a viable but missed handoff remains unexplained.
    recovered = ({c["condition"] for c in finishes} == conditions
                 and {c["engine"] for c in finishes} == engines
                 and all(c["reason"] == "timeout" and c.get("remaining_handoff_windows") == 0 for c in misses))
    return dict(complete=complete, all_safe=safe, completed=len(finishes),
                all_conditions_recovered=recovered, passed=safe and (len(finishes) >= 7 or recovered))


def run(*, routes_only=False):
    base = Path(os.environ.get("V2_RUN_ROOT",Path.home()/"wing_mujoco_runs/v2-fast-minimal-verified"))
    base.mkdir(parents=True,exist_ok=True)
    out = Path(mkdtemp(prefix="smoke." if routes_only else "regression.",dir=base))
    print(f"回归证据目录 {out}",flush=True)
    env = {**os.environ,"WING_ROUTE_COHORT":"1","WING_GOLDEN_ROOT":str(out/"golden"),"WING_SMOKE_ROOT":str(out/"smoke")}
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    sources = candidates()
    (out/"sources.json").write_text(json.dumps(sources,indent=2)+"\n")
    pytest = [sys.executable,"-m","pytest","-p","no:cacheprovider"]
    listing = subprocess.check_output([*pytest,"--collect-only","-q",*TESTS],cwd=ROOT,env=env,text=True)
    nodes = [line for line in listing.splitlines() if line.startswith(tuple(t+"::" for t in TESTS))]
    if routes_only:
        nodes = [n for n in nodes if "test_four_condition_full_route[" in n]
    shards = {}
    for test in nodes:
        shards.setdefault(group(test),[]).append(test)
    if not nodes or len(nodes)!=len(set(nodes)) or len(shards)!=(3 if routes_only else 5):
        raise RuntimeError("incomplete or duplicate test registration")
    (out/"registered.json").write_text(json.dumps(shards,indent=2)+"\n")

    def measure(key):
        print(f"运行 {key}，共 {len(shards[key])} 项",flush=True)
        with (out/f"{key}.log").open("x") as log:
            code = subprocess.run([*pytest,"-vv","--tb=short","--junitxml",str(out/f"{key}.xml"),
                                   *shards[key]],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        print(f"{key} 已结束，退出码 {code}",flush=True)
        return code

    # Sensor timing is measured first in an otherwise idle examination world.
    # Each Gazebo smoke worker owns a separate ROS domain and allocator slot.
    status = {} if routes_only else {"golden":measure("golden")}
    independent = [k for k in shards if k!="golden"]
    with ThreadPoolExecutor(max_workers=len(independent)) as pool:
        status.update(zip(independent,pool.map(measure,independent),strict=True))
    combined = ET.Element("testsuites")
    with (out/"pytest.log").open("x") as log:
        for key in shards:
            log.write((out/f"{key}.log").read_text())
            result = out/f"{key}.xml"
            if result.is_file():
                combined.extend(ET.parse(result).getroot().findall("testsuite"))
    ET.ElementTree(combined).write(out/"pytest.xml",encoding="utf-8",xml_declaration=True)
    items = combined.findall(".//testcase")
    failures = [r.attrib["name"] for r in items if any(r.find(k) is not None for k in ("error","failure","skipped"))]
    cases = [dict(file=str(p.relative_to(out)),**json.loads(p.read_bytes()))
             for p in sorted((out/"smoke").glob("*/*/*/result.json"))]
    routes = route_gate(cases)
    unchanged = sources == candidates()
    gates_pass = (not any(status.values()) and not failures and routes["passed"]
                  and unchanged and len(items)==len(nodes))
    (out/"native-sha256.json").write_text(json.dumps(evidence_digests(out),indent=2)+"\n")
    receipt = dict(head=revision,collected=len(items),registered=len(nodes),failed_or_skipped=failures,
                   shard_returncodes=status,pytest_returncode=max(status.values()),route_method="M1",source_unchanged_throughout=unchanged,
                   route_gate=routes, eight_route_receipts=routes["complete"],
                   stage_1_tests_passed=gates_pass and not routes_only,routes=cases)
    (out/"regression.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(f"M1 八场安全合格 {routes['all_safe']}，有效完赛 {routes['completed']}/8，"
          f"路线门禁{'通过' if routes['passed'] else '未通过'}", flush=True)
    print(f"{out}/regression.json",flush=True)
    return 0 if gates_pass else 1


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--routes-only", action="store_true")
    sys.exit(run(routes_only=parser.parse_args().routes_only))
