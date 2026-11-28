"""Common measured-hazard protection for ordinary modes and evidence-based pivots."""
import math

UNKNOWN_SPEED_M_S = .08
UNKNOWN_YAW_RAD_S = .12
ENTRY_HALF_WIDTH_M = .20
ENTRY_END_MARGIN_M = .03


def in_entry_corridor(xy, entry, marker):
    dx, dy = marker[0]-entry[0], marker[1]-entry[1]
    length = math.hypot(dx, dy)
    if not length:
        return False
    x, y = xy[0]-entry[0], xy[1]-entry[1]
    along, cross = (x*dx+y*dy)/length, (y*dx-x*dy)/length
    return (-ENTRY_END_MARGIN_M <= along <= length+ENTRY_END_MARGIN_M
            and abs(cross) <= ENTRY_HALF_WIDTH_M)


def guarded_command(action, cmd, motion, check, entry_corridor):
    """Return effective stick request and a log label. Never change the map or its sectors."""
    reason = check["reason"]
    if check["obstacle_cells"]:
        reason = "obstacle"
    elif check["drop_cells"]:
        reason = "below_surface"
    elif check["authorized"] or reason=="hold_no_sweep":
        return cmd, "clear"
    elif action not in (3, 4) and reason in ("unknown_hull", "unknown_support", "unresolved_sweep"):
        if entry_corridor or check["hull_known"] or check["support_known"]:
            vx, vy, wz = motion
            ratio = min(1., UNKNOWN_SPEED_M_S/max(math.hypot(vx,vy),1e-12),
                        UNKNOWN_YAW_RAD_S/max(abs(wz),1e-12))
            effective = {**cmd, "forward":cmd["forward"]*ratio, "left":cmd["left"]*ratio}
            if cmd["mode"] != 2:
                effective["turn"] *= ratio
            return effective, "caution_entry" if entry_corridor else "caution_partial_observation"
        reason = "unobserved_direction"
    return {**cmd, "forward":0., "left":0., "turn":0.}, reason
