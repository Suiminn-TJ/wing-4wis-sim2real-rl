"""Run both first-stage gates in one evidence directory and write their verdict."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def candidates():
    raw = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT)
    # Reproducible source digests include uncommitted changes to the branch.
    return {k: hashlib.sha256((ROOT/k).read_bytes()).hexdigest()
            for k in sorted(os.fsdecode(raw).strip("\0").split("\0"))
            if k.split("/")[0] not in ("evidence", "assets", "vendor") and (ROOT/k).is_file()
            and (Path(k).suffix in (".py", ".c", ".cpp", ".cc", ".hpp", ".h", ".yaml", ".sh")
                 or k == "Makefile")}


def run():
    base = Path(os.environ.get("V2_RUN_ROOT", Path.home()/"wing_mujoco_runs/v2-fast-minimal-verified"))
    base.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix="regression.", dir=base))
    print(f"回归证据目录 {out}", flush=True)
    env = {**os.environ, "WING_GOLDEN_ROOT": str(out/"golden"), "WING_SMOKE_ROOT": str(out/"smoke")}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources = candidates()
    (out/"sources.json").write_text(json.dumps(sources, indent=2)+"\n")
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
           "--junitxml", str(out/"pytest.xml"), "tests/test_invariants.py", "tests/test_golden_regression.py"]
    with (out/"pytest.log").open("x") as log:
        job = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in job.stdout:
            print(line, end="", flush=True)
            log.write(line)
        status = job.wait()
    unchanged = sources == candidates()
    items = ET.parse(out/"pytest.xml").findall(".//testcase") if (out/"pytest.xml").is_file() else []
    failures = [r.attrib["name"] for r in items if any(r.find(k) is not None for k in ("error","failure","skipped"))]
    cases = [dict(file=str(p.relative_to(out)), **json.loads(p.read_bytes()))
             for p in sorted((out/"smoke").glob("*/*/*/result.json"))]
    complete = len(cases) == 8 and len({(c["condition"], c["engine"]) for c in cases}) == 8
    gates_pass = status == 0 and not failures and complete and unchanged and bool(items)
    receipt = dict(head=revision, collected=len(items), failed_or_skipped=failures, pytest_returncode=status,
                   source_unchanged_throughout=unchanged, eight_route_receipts=complete,
                   stage_1_tests_passed=gates_pass, routes=cases)
    (out/"regression.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    print(f"{out}/regression.json", flush=True)
    return 0 if gates_pass else 1


if __name__ == "__main__":
    sys.exit(run())
