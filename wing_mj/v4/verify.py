"""Build the report's regression receipt directly from test output and the SDK lock."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tests(path, expected=None, *, suites=None):
    cases = ET.parse(path).getroot().findall(".//testcase")
    if not cases or any(case.find(mark) is not None for case in cases for mark in ("failure", "error", "skipped")):
        raise ValueError(f"test failures, skips or missing cases in {path}")
    if expected is not None and len(cases) != expected:
        raise ValueError(f"expected {expected} registered cases in {path}, found {len(cases)}")
    if suites is not None and {case.attrib["classname"].removeprefix("tests.") for case in cases} != suites:
        raise ValueError(f"unexpected regression suites in {path}")
    return len(cases)


def verification(v2, v2_extra, v3, v4, lock, sdk=None):
    base_receipt = json.loads((v2 / "regression.json").read_text(encoding="utf-8"))
    if (base_receipt["pytest_returncode"] or base_receipt["failed_or_skipped"]
            or not base_receipt["source_unchanged_throughout"] or not base_receipt["route_gate"]["passed"]
            or base_receipt["registered"] != 75 or base_receipt["collected"] != 75):
        raise ValueError("V2 regression fails a frozen gate")
    v2_head = base_receipt["head"]
    subprocess.run(["git", "merge-base", "--is-ancestor", v2_head, "HEAD"], check=True)
    protected = subprocess.check_output(
        ["git", "diff", "--name-only", v2_head, "HEAD", "--", ".", ":(exclude)wing_mj/v4/**",
         ":(exclude)tests/test_v4*.py", ":(exclude)artifacts/v4-wing-multimode/**",
         ":(exclude)docs/v4_wing_multimode_report.md", ":(exclude)docs/v4_final_benchmark.md",
         ":(exclude)artifacts/v4-final-benchmark/**", ":(exclude)artifacts/v4-final-figures/**"], text=True)
    if protected.strip():
        raise ValueError(f"V2-relevant code changed after the full run: {protected}")
    frozen = json.loads(lock.read_text(encoding="utf-8"))
    sdk = sdk or Path(frozen["sdk_release_directory"])
    sdk_files = frozen["released_sdk_sha256"]
    if (len(sdk_files) != 40 or set(sdk_files) != {p.relative_to(sdk).as_posix() for p in sdk.rglob("*") if p.is_file()}
            or any(sha(sdk / name) != digest for name, digest in sdk_files.items())):
        raise ValueError("released SDK fails its 40-file archive lock")
    revisions = ("f5b9239", "2909484", "4a23efd", "a1a6c4f")
    identifiers = {}
    for revision in revisions:
        oid = subprocess.check_output(["git", "rev-parse", f"{revision}^{{commit}}"], text=True).strip()
        subprocess.run(["git", "merge-base", "--is-ancestor", oid, "HEAD"], check=True)
        identifiers[revision] = oid
    formal = _tests(v2 / "pytest.xml", 75)
    extra = _tests(v2_extra, 7, suites={"test_fast_envelope", "test_vector_env"})
    return dict(v2_passed=formal + extra, v2_formal=formal, v2_extra=extra, v2_head=v2_head,
                v2_pytest_sha256=sha(v2 / "pytest.xml"), v2_route_gate=base_receipt["route_gate"],
                v2_extra_sha256=sha(v2_extra),
                v3_passed=_tests(v3, 8), v3_pytest_sha256=sha(v3),
                v4_passed=_tests(v4), v4_pytest_sha256=sha(v4),
                sdk_verified=len(sdk_files), sdk_lock_sha256=sha(lock), archive_revisions=identifiers)


def gazebo_recheck(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if (result["engine"], result["condition"], result["method"], result["independent_exam"]) != (
            "gazebo", "nominal", "M1", True):
        raise ValueError(f"unexpected protected V2 recheck {path}")
    return {key: result[key] for key in ("reason", "elapsed_s", "min_clearance_m", "observed_hits")} | {
        "result_sha256": sha(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v2_regression", type=Path)
    parser.add_argument("v2_extra_xml", type=Path)
    parser.add_argument("v3_xml", type=Path)
    parser.add_argument("v4_xml", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--gazebo-recheck", type=Path, action="append", default=[])
    args = parser.parse_args()
    result = verification(args.v2_regression, args.v2_extra_xml, args.v3_xml, args.v4_xml,
                          Path("tests/v2_archive_lock.json"), args.sdk)
    if args.gazebo_recheck:
        result["v2_gazebo_nominal_rechecks"] = [gazebo_recheck(p) for p in args.gazebo_recheck]
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
