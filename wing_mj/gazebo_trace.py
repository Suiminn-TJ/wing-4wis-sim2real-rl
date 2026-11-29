"""Write-only scorer tape. Neither deployment nor the public map imports this module."""
import gzip
import json


class ScorerTape:
    def __init__(self, stack, output):
        self.file = stack.enter_context(gzip.open(output / "controls.jsonl.gz", "xt", compresslevel=1))

    def tick(self, plant, action, delivered, active, before, phase0, selection0, guard, raw):
        row = plant.row
        written = dict(
            seed=plant.seed, generation=row.generation, serial=plant.option_serial,
            start_s=before["t"], end_s=row.t, leg=plant.leg, request=action,
            delivered=delivered, active=active, guard=guard,
            phase_before=phase0, phase_after=plant.sim.control.phase,
            selection_before=selection0, selection_after=plant.sim.control.selection,
            public_steer_before=before["angles"], public_rpm_before=before["rpm"],
            public_settled_before=before["settled"], tag_age_s=before["p1"][4],
            raw_steer_rad=raw, applied_steer_rad=row.angle_targets,
            measured_steer_rad=row.angles, measured_rpm=row.rpm,
            settled=row.stopped, true_pose=row.pose, true_clearance_m=plant.clearance,
            contact_bits=row.contact_masks, public_pose=plant.xy)
        self.file.write(json.dumps(written, separators=(",", ":"), allow_nan=False) + "\n")
