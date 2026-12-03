"""Write-only examination trace, sampled after the public observation and before gate evaluation."""
import csv
import math

from .onboard_pose import endpoint_captured, exit_wheels_straight
from wing_mj.p1 import tag_fresh


class GateTrace:
    def __init__(self, path):
        # Keep completed ticks if an independent examination terminates before H16 release.
        self.stream = path.open("a", newline="", buffering=1)
        self.writer = csv.writer(self.stream)
        if self.stream.tell() == 0:
            self.writer.writerow(("seed", "generation", "sim_s", "board_s", "leg", "action",
                "nav_x", "nav_y", "nav_yaw", "goal_x", "goal_y", "goal_yaw", "distance_m", "yaw_error_rad",
                "tag_fresh", "captured", "fix_exists", "last_fit_s", "fix_age_s", "fix_age_ok",
                "fix_move_m", "fix_move_ok", "fit_spread_m", "goal_plus_spread_ok", "location_ready",
                "fix_accepted", "fix_rejected", "fixture", "angle_fl", "angle_fr", "angle_rl", "angle_rr",
                "rpm_fl", "rpm_fr", "rpm_rl", "rpm_rr", "straight", "quiet", "held",
                "public_dwell_start_before_s", "exiting_before", "phase", "owner", "centered",
                "stopped_public", "safety_stop", "deadline_preempts"))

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
        loc = plant.endpoint_location
        fit = loc.fix_pose
        last_fit = loc.last_fit if math.isfinite(loc.last_fit) else None
        age = row.t-last_fit if last_fit is not None else None
        move = math.dist((x, y), fit) if fit is not None else None
        spread = loc.spread if math.isfinite(loc.spread) else None
        ready = loc.ready(row.t, (x, y), goal)
        straight = exit_wheels_straight(packet["angles"])
        quiet = max(map(abs, packet["rpm"])) <= .5
        captured = endpoint_captured(distance, yaw_error, ingress, tag) if leg in (0, 4) else None
        held = (captured and (ingress or plant.local_p5_fixture or ready)
                and (ingress or plant.local_p5_fixture or straight) and quiet) if captured is not None else None
        ctrl = plant.sim.control
        self.writer.writerow((plant.seed, row.generation, row.t, plant.board["t"], leg, action,
            x, y, yaw, *goal, goal_yaw, distance, yaw_error, tag, captured, fit is not None,
            last_fit, age, age is not None and 0 <= age <= 1.05,
            move, move is not None and move <= .010, spread, spread is not None and distance+spread <= .030,
            ready, loc.accepted, loc.rejected, plant.local_p5_fixture, *packet["angles"], *packet["rpm"],
            straight, quiet, held, plant.dwell, plant.exiting, ctrl.phase, bool(row.owner), ctrl.centered,
            packet["settled"], plant.safety_stop is not None, row.t >= deadline-1e-8))
