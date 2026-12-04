"""Join the frozen P5 dwell, delayed public stop gate and any original wheel receipts."""
import csv

from gate_h16.receipt import canonical_metrics
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAST = ROOT / "evidence/sim2sim/fast"
# sha256 of the archived 2909484 manifest containing the audit and raw-index digests.
MANIFEST_SHA256 = "02a89b2b5a3c55c976878a7fa545e6b8be5ad2044cfbe19ba720d825021d2d8e"
TICK_NS = 20_000_000
STEP_NS = 1_000_000
DWELL_NS = 500_000_000
DELAY_NS = 80_000_000


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"original evidence checksum mismatch: {path}")
    return data


def fixed_fifo(record, first_source, last_arrival, sent):
    delay_ticks = DELAY_NS // TICK_NS
    first_pairs = [[t, t+DELAY_NS] for t in range(first_source, first_source+4*TICK_NS, TICK_NS)]
    received = sent-delay_ticks
    if (record["configured_ms"] != DELAY_NS//1_000_000 or
            record["min_ns"] != DELAY_NS or record["max_ns"] != DELAY_NS or
            record["sent"] != sent or record["received"] != received or record["pending"] != delay_ticks or
            record["first_pairs_ns"] != first_pairs or record["last_pair_ns"] != [last_arrival-DELAY_NS,last_arrival] or
            last_arrival != first_source+(received-1)*TICK_NS+DELAY_NS):
        raise ValueError("delayed FIFO does not span the sealed 20 ms control clock")


def delayed_prefix(case, proof, initial, transport, terminal, result):
    generation = case["generation"]
    native = Path(case["native_source"])
    if (len(generation) != 2 or not generation[0] or
            any(value != generation for value in (proof["epoch"], transport["generation"], result["generation"],
                    initial["generation"], initial["ready"]["generation"], initial["ready"]["source_generation"])) or
            result["seed"] != case["scenario_seed"] or transport["seed"] != case["scenario_seed"] or
            result["method"] != case["method"] or result["train_seed"] != case["train_seed"] or
            proof["source"] != str(Path(native.parent.name)/native.name) or proof["source_sha256"] != case["native_sha256"]):
        raise ValueError("original mission identity mismatch")
    start, end = proof["start_exclusive_ns"], proof["end_inclusive_ns"]
    intervals, remainder = divmod(end-start,TICK_NS)
    metrics = canonical_metrics(terminal["physics"])
    if (remainder or intervals <= 0 or proof["missing_steps"] != 0 or
            proof["expected_steps"] != intervals*(TICK_NS//STEP_NS) or proof["counted_steps"] != proof["expected_steps"] or
            round(initial["time"]*1e9) != start or round(transport["sim_end_s"]*1e9) != end or
            round(terminal["elapsed_s"]*1e9) != end-start or metrics["control_intervals"] != intervals or
            metrics["control_ticks"] != intervals+1 or transport["scorer_native_last_ns"] != end-STEP_NS or
            transport["actuator_deadlines"]["control_period_s"] != .020):
        raise ValueError("incomplete original episode clock")
    fixed_fifo(transport["command"],start,end-TICK_NS,intervals)
    fixed_fifo(transport["observation"],start-DELAY_NS,end,intervals+1+DELAY_NS//TICK_NS)
    exit_receipt = canonical_metrics(transport["delivered_commands"]["exit"])
    dwell_end = case["p5_public_dwell_complete_ns"]
    if (case["delay_ms"] != 80 or result["delay_ms"] != 80 or
            case["reason"] != transport["outcome"] or result["reason"] != terminal["reason"] or
            terminal["reason"] != case["reason"] or result["p5_exit_result"] != "centered_and_released" or
            not metrics["p5_exit_in_progress"] or not metrics["handover_fsm_centered"] or metrics["owner_present"] or
            metrics["handover_fsm_phase"] != "idle" or exit_receipt["handover_fsm_phase"] != "halt" or
            exit_receipt["bus_kind"] != "H" or exit_receipt["axes"] != [0.,0.,0.] or
            exit_receipt["source_ns"] != dwell_end or exit_receipt["arrival_ns"] != dwell_end+DELAY_NS or
            (dwell_end-start)%TICK_NS or not start+DWELL_NS+DELAY_NS <= dwell_end < end-DELAY_NS):
        raise ValueError("no sealed P5 dwell handover on the original clock")
    # Frozen Plant updates public() after the tick. Its 26 consecutive successful
    # public RPM predicates saw native timestamps [D-580ms, D-80ms]. The
    # intersection with the physical dwell [D-500ms, D] is exactly 22 ticks.
    return list(range(dwell_end-DWELL_NS,dwell_end-DELAY_NS+TICK_NS,TICK_NS))


def native_poses(native, wanted, proof=None):
    poses = {}
    with gzip.open(native, "rt") as source:
        reader = csv.reader(source)
        fields = next(reader)
        clock = fields.index("sim_ns")
        axes = [fields.index(k) for k in ("x","y","z","roll","pitch","yaw")]
        previous = proof["start_exclusive_ns"] if proof else None
        for row in reader:
            clock_ns = int(row[clock])
            if proof and proof["start_exclusive_ns"] < clock_ns <= proof["end_inclusive_ns"]:
                if clock_ns != previous+STEP_NS:
                    raise ValueError("gap or duplicate on original native clock")
                previous = clock_ns
            stamp = clock_ns+STEP_NS  # WorldUpdateEnd labels the start of the completed integration.
            if stamp in wanted:
                pose = [float(row[i]) for i in axes]
                if stamp in poses or not all(map(math.isfinite,pose)):
                    raise ValueError("duplicate or invalid original native pose")
                poses[stamp] = pose
    if poses.keys() != wanted or proof and previous != proof["end_inclusive_ns"]:
        raise ValueError("incomplete original native pose window")
    return poses


def wheel_window(case, native, tapes, proved=(), proof=None):
    end = case["p5_public_dwell_complete_ns"]
    wanted = set(range(end-DWELL_NS,end+TICK_NS,TICK_NS))
    poses = native_poses(native,wanted,proof)
    readings, observed_poses, sources = {}, {}, {}
    for tape in tapes:
        seen = set()
        with gzip.open(tape, "rt") as source:
            for row in map(json.loads, source):
                stamp = round(row["end_s"]*1e9)
                # Verify the identity of a supplied tape even when none of its
                # timestamps happen to fall inside the missing dwell window.
                generation = case["generation"]
                if (row["seed"] != case["scenario_seed"] or
                        row["generation"] not in (generation,generation[-1]) or
                        row.get("world_id",generation[0]) != generation[0]):
                    raise ValueError("wrong original mission sample identity")
                if stamp not in wanted:
                    continue
                if stamp in seen or row["leg"] != 4:
                    raise ValueError("wrong or duplicate original terminal sample")
                # ScorerTape stored only the generation number. The original six
                # native pose values at this time bind the row to the indexed world.
                pose = row["true_pose"]
                if (len(pose) != 6 or not all(map(math.isfinite,pose)) or
                        max(abs(a-b) for a,b in zip(poses[stamp],pose)) > 6e-9):
                    raise ValueError(f"original physical pose does not match at {stamp}")
                rpm = row["measured_rpm"]
                if len(rpm) != 4 or not all(map(math.isfinite,rpm)):
                    raise ValueError("missing original wheel channel")
                if stamp in readings and (readings[stamp] != rpm or observed_poses[stamp] != pose):
                    raise ValueError("contradictory original wheel receipts")
                seen.add(stamp)
                readings[stamp] = rpm
                observed_poses[stamp] = pose
        sources[str(tape)] = hashlib.sha256(tape.read_bytes()).hexdigest()
    missing = sorted(wanted-set(proved)-readings.keys())
    violations = sorted(t for t,rpm in readings.items() if max(map(abs,rpm)) > .5)
    if set(proved).intersection(violations):
        raise ValueError("original wheel receipt contradicts the sealed delayed RPM bound")
    observed_peak = max((max(map(abs,rpm)) for rpm in readings.values()),default=None)
    return dict(start_ns=min(wanted),end_ns=end,frames=len(wanted),proved_at_most_half_rpm_ns=list(proved),
                required_original_ns=sorted(wanted-set(proved)),
                measured_frames=len(readings),measured_stamp_ns=sorted(readings),observed_peak_rpm=observed_peak,
                # An exact peak exists only if every physical sample was actually read.
                max_rpm=observed_peak if readings.keys()==wanted else None,
                missing_original_ns=missing,violations_ns=violations,
                rpm_qualified=False if violations else (None if missing else True),sources=sources)


def archive_status(evidence):
    if evidence["rpm_qualified"] is False:
        return "历史原件证实轮速超限"
    if evidence["rpm_qualified"] is True:
        return "历史原件及延迟前缀证实轮速合格"
    return "历史归档不可判定（非 V2 缺陷）"


def original_window(case, archive, tape):
    native = archive / case["native_source"]
    verified(native,case["native_sha256"])
    result = wheel_window(case,native,[tape])
    if result["missing_original_ns"]:
        raise ValueError("incomplete original 500 ms dwell")
    return dict(result,source=str(tape),sha256=result["sources"][str(tape)])


def recover():
    manifest = json.loads(verified(FAST/"checksums.json",MANIFEST_SHA256))["sha256"]
    audit = json.loads(verified(FAST/"early-finish-audit.json",manifest["fast/early-finish-audit.json"]))
    index_data = verified(FAST/"raw-evidence-index.csv",manifest["fast/raw-evidence-index.csv"])
    index = {r["relative_to_target_root"]: r for r in csv.DictReader(index_data.decode().splitlines())}
    archive = Path(os.environ.get("WING_ARCHIVED_GAZEBO",Path.home()/"wing_mujoco_runs/sim2sim-01/fast-target"))
    extra = os.environ.get("WING_V2_ORIGINAL_TELEMETRY")
    rows = []
    for case in audit["rows"]:
        if case["p5_qualified"] is not None:
            continue
        native = Path(case["native_source"])
        engine = native.parent
        attempt = engine.parent
        def indexed(path):
            record = index[str(path)]
            if (record["method"] != case["method"] or record["field"] != case["condition"] or
                    int(record["seed"]) != case["scenario_seed"] or record["fit"] != str(case["train_seed"] or "")):
                raise ValueError("archive index identifies a different original attempt")
            return verified(archive/path,record["sha256"])
        if index[str(native)]["sha256"] != case["native_sha256"]:
            raise ValueError("native source disagrees with the frozen audit")
        indexed(native)
        proof = json.loads(indexed(attempt/"native-window.json"))
        prefix = delayed_prefix(case,proof,json.loads(indexed(attempt/"initial.json")),
            json.loads(indexed(engine/"dr-transport.jsonl")),json.loads(indexed(attempt/"terminal.json")),
            json.loads(indexed(attempt/"sim2sim.json")))
        relative = engine/"controls.jsonl.gz"
        candidates = [archive/relative]
        if extra:
            candidates.append(Path(extra)/relative)
        tapes = [p for p in dict.fromkeys(candidates) if p.is_file()]
        result = wheel_window(case,archive/native,tapes,prefix,proof)
        if len(tapes) == 1:
            result.update(source=str(tapes[0]),sha256=result["sources"][str(tapes[0])])
        rows.append(dict(method=case["method"],train_seed=case["train_seed"],scenario_seed=case["scenario_seed"],
                         generation=case["generation"],native_sha256=case["native_sha256"],expected_original=str(relative),
                         archive_status=archive_status(result),wheel_evidence=result,
                         native_window=None if result["missing_original_ns"] else result))
    if len(rows) != 6:
        raise ValueError("frozen historical cohort identity mismatch")
    return rows
