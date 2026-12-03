"""The archived comparison fixes seven macro requests and its public P1 controller.

Only this fixture adopts the 2909484 public capture band. Each engine still maps
its measured sensors to commands and runs the candidate simulator and real H16.
"""
from contextlib import contextmanager
import time
from unittest.mock import patch


@contextmanager
def archived_capture():
    from gate_b import plant
    with patch.object(plant, "marker_in_capture_band", lambda distance, fresh: fresh), \
         patch.object(plant, "endpoint_captured", plant.capture_geometry):
        yield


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
                target_ns = 2_081_000_000
                while round(session.row.t * 1e9) < target_ns:
                    session.tick(switch="stop")
                    session.read()
                if round(session.row.t * 1e9) != target_ns:
                    raise RuntimeError(f"late first fixture sample {session.row.t}, expected 2.081 s")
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
                    if ready is not None and 0 <= row.t - ready["cloud_stamp"] < .02:
                        sensors.reset_proof = ready
                        return row
                    time.sleep(.001)
                sim.tick(switch="stop", mode=mode)
                row = sim.read()
            raise TimeoutError("no current public lidar/IMU/joint cohort before fixture claim")

        observe = Plant._observe

        def observe_after_publication(plant):
            if plant.control_ticks == 1:
                initial_scan = plant.board["scan"][0]
                deadline = time.monotonic() + .25
                while time.monotonic() < deadline:
                    stamp, cloud = plant.sensors.scan(plant.row.t)
                    if cloud is not None and stamp > initial_scan:
                        break
                    time.sleep(.001)
            return observe(plant)

        with (archived_capture(), patch.object(ActuatorSession, "reset_pose", reset_on_fixture_clock),
              patch.object(mission, "wait_after_reset", registered_readiness),
              patch.object(Plant, "_observe", observe_after_publication)):
            main()
