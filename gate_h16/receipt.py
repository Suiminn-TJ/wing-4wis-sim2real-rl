"""Map archived names at the read boundary while writing only the V2 schema."""
from pathlib import Path

INTERVAL_FILE = "handover-fsm-intervals-ns.json"
LEGACY_INTERVAL_FILE = "h16-intervals-ns.json"
INTERVAL_KEYS = {
    "fast":"stationary_fast_switch",
    "switch_while_moving":"moving_mode_switch",
    "exit_center":"terminal_center_and_release",
}


def intervals_ns(raw):
    return {INTERVAL_KEYS.get(key,key):value for key,value in raw.items()}


def interval_receipts(root: Path):
    for area in sorted(root.iterdir()) if root.is_dir() else ():
        new=area/INTERVAL_FILE
        old=area/LEGACY_INTERVAL_FILE
        if new.is_file():
            yield new
        elif old.is_file():
            yield old


def canonical_reason(reason):
    return "handover_fsm_fault" if reason=="h16_fault" else reason


def canonical_metrics(raw):
    aliases={"h16_phase":"handover_fsm_phase","h16_centered":"handover_fsm_centered"}
    return {aliases.get(key,key):value for key,value in raw.items()}
