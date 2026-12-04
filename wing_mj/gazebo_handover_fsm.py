"""One high-angle reference trial of the actual frozen Mode-Switch & Handover FSM controller, in signed Gazebo."""
import argparse
from contextlib import ExitStack
from pathlib import Path

from gate_a.run import dump
from gate_b.tournament_profile import profiled_world
from gate_h16.selftest import CloudObserver, Run
from gate_h16.session import Session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=int, default=108)
    parser.add_argument("--angle", type=int, default=-30)
    parser.add_argument("--wheel-angle-deg", type=float, required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        socket, _ = stack.enter_context(profiled_world(args, args.out))
        cloud = CloudObserver()
        stack.callback(cloud.close)
        session = stack.enter_context(Session(socket))
        run = Run(session, args.out)
        stack.callback(run.trace.close)
        run.read()
        row = run.measure(rate=0., angle_deg=args.wheel_angle_deg)
        dump(args.out / "summary.json", dict(**row, valid_clouds=cloud.valid_frames))
        if not row.get("validated"):
            raise RuntimeError("physical Mode-Switch & Handover FSM trial did not satisfy centered-handoff checks")


if __name__ == "__main__":
    main()
