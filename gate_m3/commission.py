"""Run plant calibrations and independent transport smokes before the sealed wing trials."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from bench.m3_physics_audit import verify_row
from gate_b.final_campaign import RUNS, case
from gate_b.learning.focus_watch import commands
from gate_b.tournament import exclusive_slots
from gate_b.tournament_eval.run import dump, read, work_case
from gate_m3.physical import PROFILES, key


def calibrate(root,slot):
    for mu,rpm in PROFILES[slot::3]:
        trial=root/"calibration"/key(mu,rpm)
        if (trial/"measured.json").exists() and read(trial/"measured.json")["checks_passed"]:
            continue
        args=[str(Path.home()/".local/bin/micromamba"),"run","-p",str(Path.home()/".local/wing-sim"),"bash",
              "gate_a/run.sh","--domain",str(108+slot),"--angle","-30","--out",str(trial)]
        subprocess.run(args,env={**os.environ,"WING_SIM_ENTRY":"gate_m3.calibrate_physics",
                                 "WING_M3_MU":str(mu),"WING_M3_STEER_RPM":str(rpm)},check=True)


def smoke(root,slot):
    delay=(0,40,80)[slot]
    os.environ.update(WING_M3_MU="1",WING_M3_STEER_RPM="50",WING_GATE_DELAY_MS=str(delay))
    area=root/"development"/str(delay)
    c=case("B2",-30,("parallel","diagonal","parallel")[slot],28016110+slot)
    if (area/"commissioning.json").exists():
        return
    from gate_b.tournament_eval.run import lines
    rows=[r for r in lines(area/"ledger.jsonl") if r["reason"]!="infrastructure_error"]
    row=rows[0] if rows else work_case(area,c,slot,root/"bundles")
    proof=verify_row(area,row,(1.,50,delay),read(root/"registration.json")["models"]["B2"]["rebound"])
    if not proof["had_moving_command"] or not proof["had_moving_observation"]:
        raise ValueError("loaded FIFO never delivered a moving command or moving wheel feedback")
    if row["success"] and not proof["had_center_command"]:
        raise ValueError("missing timestamped H16 exit command")
    dump(area/"commissioning.json",proof)
    print(c,proof["applied_command_packets"],proof["received_board_packets"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("physical","transport"))
    p.add_argument("--slot",type=int,choices=range(3))
    p.add_argument("--deadline-utc",type=float)
    args=p.parse_args()
    root=RUNS/"m3-dr-final"
    if args.slot is not None:
        (calibrate if args.op=="physical" else smoke)(root,args.slot)
        return
    if args.deadline_utc is None:
        p.error("an absolute deadline is required")
    args.deadline_utc=min(args.deadline_utc,read(root/"clock.json")["trial_cutoff_utc_s"])
    with exclusive_slots():
        cli=[[sys.executable,"-B","-m","gate_m3.commission",args.op,"--slot",str(slot)] for slot in range(3)]
        commands(root/"commands",args.op,cli,args.deadline_utc-time.time(),os.environ.copy())
        if args.op == "physical":
            receipt=root/"calibration-order.json"
            if not receipt.exists():
                folders=[str(root/"calibration"/key(*p)) for p in PROFILES]
                subprocess.run([sys.executable,"-B","-m","gate_m3.compare_calibration",*folders,
                                "--out",str(receipt)],check=True)
            if not read(receipt)["passed"]:
                raise ValueError("matched-condition dynamics calibration did not pass")


if __name__=="__main__":
    main()
