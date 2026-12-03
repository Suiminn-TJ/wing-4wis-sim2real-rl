"""The archived comparison fixes seven macro requests and its public P1 controller.

Only this fixture adopts the 2909484 public capture band. Each engine still maps
its measured sensors to commands and runs the candidate simulator and real H16.
"""
from contextlib import contextmanager
import time
import json
from unittest.mock import patch


@contextmanager
def archived_capture():
    from gate_b import plant
    with patch.object(plant, "marker_in_capture_band", lambda distance, fresh: fresh), \
         patch.object(plant, "endpoint_captured", plant.capture_geometry):
        yield


def placement_tick(now_ns):
    # Preserve the common phase of the 10 Hz lidar, 200 Hz IMU and 50 Hz
    # wire even if startup releases its first stopped sample later.
    archive, period = 2_081_000_000, 100_000_000
    cycles = max(0, (now_ns-archive+period-1)//period)
    return archive+cycles*period


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["--sequence"]:
        from gate_b.worker import RemotePlant
        from wing_mj.gazebo_sequence import main

        del sys.argv[1]
        with patch.object(RemotePlant, "entry_point", "tests.golden_stimulus"):
            main()
    else:
        from gate_a import mission
        from gate_b.plant import ActuatorSession, Plant, main

        # The archived first placement returns at 2.101 s. Start its command
        # one real control frame earlier, so scene setup speed cannot alter it.
        reset_pose = ActuatorSession.reset_pose

        def reset_on_fixture_clock(session, *args):
            if session.generation == 1:
                first_ns = round(session.row.t*1e9)
                import os
                from pathlib import Path
                offset=0
                if os.environ.get("WING_GOLDEN_PHASE_FILE"):
                    offset=(first_ns-2_081_000_000+10_000_000)%20_000_000-10_000_000
                    path=Path(os.environ["WING_GOLDEN_PHASE_FILE"])
                    pending=path.with_suffix(".tmp")
                    pending.write_text(str(offset))
                    pending.replace(path)
                target_ns = placement_tick(first_ns-offset)+offset
                print(f"Golden placement, first stopped frame {first_ns}, chosen same-phase frame {target_ns}",
                      file=sys.stderr,flush=True)
                while round(session.row.t * 1e9) < target_ns:
                    session.tick(switch="stop")
                    session.read()
                if round(session.row.t * 1e9) != target_ns:
                    raise RuntimeError(f"incompatible first fixture grid {session.row.t}, expected 2.081 s")
            return reset_pose(session, *args)

        # The original first scan after ingress falls in the first 20 ms.
        # Coordinate the 80 ms H16 claim with a fresh 10 Hz lidar sample.
        # Sensor phase is established by the current Gazebo process.
        def registered_readiness(sim, row, sensors, mode):
            sensors.begin(row.generation, row.t, time.time_ns())
            end = row.t + 2.
            while row.t < end:
                deadline = time.monotonic() + .05
                while time.monotonic() < deadline:
                    ready = sensors.ready(row.generation, row.t)
                    if ready is not None and 0 < round(row.t*1e9)-round(ready["cloud_stamp"]*1e9) < 20_000_000:
                        sensors.reset_proof = ready
                        return row
                    time.sleep(.001)
                sim.tick(switch="stop", mode=mode)
                row = sim.read()
            raise TimeoutError("no current public lidar/IMU/joint cohort before fixture claim")

        observe = Plant._observe

        def observe_after_publication(plant):
            now_ns = round(plant.row.t*1e9)
            # Native H16 blocks publication of now's joints until this client replies.
            # DDS retransmits only the already-completed, preceding sample while waiting.
            deadline = time.monotonic() + 2.
            while True:
                with plant.sensors.lock:
                    stamps={name:sorted(round(t*1e9) for t,_ in seq if round(t*1e9)<=now_ns)
                            for name,seq in plant.sensors.data.items()}
                imu=stamps["imu"]
                joints=stamps["joints"]
                # The physical 200 Hz IMU measures the completed 1 ms ODE
                # step before each actual callback. Require all four messages.
                expected_imu = range(now_ns-16_000_000, now_ns, 5_000_000)
                complete=(all(t in imu for t in expected_imu)
                          and joints and 0 <= now_ns-joints[-1] <= 20_000_000)
                if plant.control_ticks==1:
                    clouds=stamps["cloud"]
                    complete=complete and clouds and clouds[-1]>=now_ns-20_000_000
                if complete or time.monotonic() >= deadline:
                    break
                time.sleep(.001)
            with (plant.archive/"startup-public.jsonl").open("a") as trace:
                trace.write(json.dumps(dict(tick=plant.control_ticks, at=now_ns,
                        sufficient=bool(complete), stamps={k:v[-5:] for k,v in stamps.items()}))+"\n")
            if not complete:
                raise TimeoutError(f"incomplete public startup cohort at {now_ns}: {stamps}")
            return observe(plant)

        with (archived_capture(), patch.object(ActuatorSession, "reset_pose", reset_on_fixture_clock),
              patch.object(mission, "wait_after_reset", registered_readiness),
              patch.object(Plant, "_observe", observe_after_publication)):
            main()
