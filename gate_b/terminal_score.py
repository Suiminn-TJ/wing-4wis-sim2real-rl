"""Independent scoring for marker-referenced P1 and tagless P5, in metres and radians."""
import math

P1_TRUTH_M = 0.030
P5_TRUTH_M = 0.050
TRUTH_YAW_RAD = math.radians(3)


def within_truth_tolerance(distance_m, heading_error_rad, *, p1):
    radius = P1_TRUTH_M if p1 else P5_TRUTH_M
    return distance_m <= radius and abs(math.remainder(heading_error_rad, math.tau)) <= TRUTH_YAW_RAD
