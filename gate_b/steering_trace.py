"""20 ms mechanical-angle evidence from the scorer for the continuous Mode 5 baseline."""
import csv
import math

from .safety import SteeringSafety

WHEELS = ("fl", "fr", "rl", "rr")
FIELDS = ["generation", "time_s", "raw_valid", *(
    f"{group}_{wheel}_rad" for group in ("raw", "reference", "actual") for wheel in WHEELS)]


class SteeringTrace:
    def __init__(self, stream):
        self.stream = stream
        self.writer = csv.writer(stream)
        self.writer.writerow(FIELDS)

    def record(self, row, raw=None):
        self.writer.writerow((row.generation, row.t, int(raw is not None),
                              *(raw if raw is not None else ("",) * 4),
                              *row.angle_targets, *row.angles))

    def flush(self):
        self.stream.flush()


def verify(path, generation, summary):
    measured = SteeringSafety()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("unexpected steering evidence columns")
        for row in reader:
            if int(row["generation"]) != generation:
                raise ValueError("steering trace crosses world generations")
            raw = [row[f"raw_{wheel}_rad"] for wheel in WHEELS]
            valid = row["raw_valid"]
            if valid not in ("0", "1") or any(bool(value) != (valid == "1") for value in raw):
                raise ValueError("invalid raw request coverage")
            ref = [float(row[f"reference_{wheel}_rad"]) for wheel in WHEELS]
            actual = [float(row[f"actual_{wheel}_rad"]) for wheel in WHEELS]
            measured.update(float(row["time_s"]), ref, actual,
                            [float(x) for x in raw] if valid == "1" else None)
    replay = measured.summary()
    for name, result in replay.items():
        if isinstance(result, list):
            equal = len(result) == len(summary[name]) and all(
                math.isclose(a, b, abs_tol=1e-9) for a, b in zip(result, summary[name]))
        elif result is None or summary[name] is None:
            equal = result is summary[name]
        else:
            equal = math.isclose(result, summary[name], abs_tol=1e-9)
        if not equal:
            raise ValueError(f"native B2 steering series and reported {name} disagree")
    return replay
