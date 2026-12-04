"""Write-only examination trace, sampled after the public observation and before gate evaluation."""
import csv
import math

from .onboard_pose import endpoint_captured, endpoint_feedback, exit_wheels_straight
from wing_mj.p1 import tag_fresh


class GateTrace:
    def __init__(self, path):
        # Keep completed ticks if an independent examination terminates before H16 release.
        self.stream = path.open("a", newline="", buffering=1)
        self.writer = csv.writer(self.stream)
        if self.stream.tell() == 0:
            self.writer.writerow(("seed", "generation", "sim_s", "board_s", "leg", "action",
                "nav_x", "nav_y", "nav_yaw", "goal_x", "goal_y", "goal_yaw", "distance_m", "yaw_error_rad",
                "tag_fresh", "captured", "fixture", "angle_fl", "angle_fr", "angle_rl", "angle_rr",
                "rpm_fl", "rpm_fr", "rpm_rl", "rpm_rr", "straight", "quiet", "held",
                "public_dwell_start_before_s", "exiting_before", "phase", "owner", "centered",
                "stopped_public", "safety_stop", "deadline_preempts",
                "feedback_fresh", "feedback_consecutive", "p5_release_rule"))

    def close(self):
        self.stream.close()

    def tick(self, plant, packet, row, action, deadline):
        from gate_scene.geometry import TAG_YAW

        leg = plant.leg
        ingress = leg == 0
        x, y, yaw = plant.xy
        goal = plant.points[leg]
        goal_yaw = TAG_YAW if ingress else plant.patrol_heading
        distance = math.dist((x, y), goal)
        yaw_error = math.atan2(math.sin(goal_yaw-yaw), math.cos(goal_yaw-yaw))
        tag = tag_fresh(row.t, plant.nav.last_tag)
        straight = exit_wheels_straight(packet["angles"])
        _, fresh, consecutive, quiet = endpoint_feedback(
            plant.board["t"], row.t, plant.observation_link.delay_ms,
            plant.endpoint_source_ns, packet["rpm"])
        captured = endpoint_captured(distance, yaw_error, ingress, tag) if leg in (0, 4) else None
        held = captured and fresh and quiet if captured is not None else None
        ctrl = plant.sim.control
        self.writer.writerow((plant.seed, row.generation, row.t, plant.board["t"], leg, action,
            x, y, yaw, *goal, goal_yaw, distance, yaw_error, tag, captured, plant.local_p5_fixture, *packet["angles"], *packet["rpm"],
            straight, quiet, held, plant.dwell, plant.exiting, ctrl.phase, bool(row.owner), ctrl.centered,
            packet["settled"], plant.safety_stop is not None, row.t >= deadline-1e-8,
            fresh, consecutive, "public_capture_and_wheels"))
