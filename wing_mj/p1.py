"""Shared board-side ownership gate using AprilTag acquisition time, in seconds."""
import math

EXPOSURE_PERIOD_S = 0.100
MAX_CAMERA_LATENCY_S = 0.100
MAX_ADDED_UPLINK_S = 0.080
CONTROL_PERIOD_S = 0.020
P1_FRESH_S = round(EXPOSURE_PERIOD_S + MAX_CAMERA_LATENCY_S + MAX_ADDED_UPLINK_S + CONTROL_PERIOD_S, 3)


def tag_fresh(now, capture):
    age = now - capture
    return math.isfinite(age) and 0.0 <= age <= P1_FRESH_S + 1e-9
