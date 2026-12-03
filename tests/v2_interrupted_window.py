"""Verify the native tail when the external examiner killed a test mid-command."""
from collections import Counter
import csv
import gzip
import hashlib

from gate_b.verify_native import STEP_NS, engine_for


def interrupted_window(root, slot, start, terminal):
    begin_ns = round(start["time"] * 1e9)
    end_ns = round(terminal["stop_s"] * 1e9)
    if (terminal.get("reason") != "exam_interrupted" or end_ns <= begin_ns
            or end_ns - begin_ns != round(terminal["elapsed_s"] * 1e9)
            or (end_ns-begin_ns) % STEP_NS):
        raise ValueError("invalid independent interruption window")
    path = engine_for(root, slot, start) / "contacts.csv.gz"
    masks, hits = Counter(), Counter()
    end_row, last_step = None, None
    expected_ns = begin_ns + STEP_NS
    with gzip.open(path, "rt") as data:
        for row in csv.DictReader(data):
            stamp = int(row["sim_ns"])
            if stamp <= begin_ns:
                continue
            step = int(row["step"])
            if stamp != expected_ns or (last_step is not None and step != last_step+1) or stamp > end_ns:
                raise ValueError(f"discontinuous or post-stop native evidence at {stamp}")
            mask = int(row["mask"])
            if not 0 <= mask <= 15:
                raise ValueError("invalid wheel contact mask")
            masks[mask] += 1
            for key in ("body_wing","obstacle_mask","body_obstacle","ground_mask"):
                hits[key] += bool(int(row[key]))
            expected_ns += STEP_NS
            last_step = step
            end_row = dict(step=step, sim_ns=stamp, wheel_mask=mask)
    if expected_ns != end_ns + STEP_NS or not end_row:
        raise ValueError("independent examiner did not preserve the last physics step")
    return dict(slot=slot, epoch=start["generation"], source=str(path.relative_to(root)),
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), start_exclusive_ns=begin_ns,
                end_inclusive_ns=end_ns, expected_steps=(end_ns-begin_ns)//STEP_NS,
                counted_steps=sum(masks.values()), four_wheel_steps=masks[15], missing_steps=0,
                wheel_mask_histogram=dict(masks), contact_pairs_by_step=dict(hits),
                last_physical_step=end_row, terminal_control_feedback="interrupted")
