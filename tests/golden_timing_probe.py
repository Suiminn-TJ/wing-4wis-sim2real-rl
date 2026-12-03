"""Exercise the frozen sensor window and 20-ms heading integrator without writing the archive."""
import json
from gate_a.ros_sensors import SensorWindow
from gate_b.onboard_pose import RelativeHeading


def delayed_acquisition(arrives_before):
    t0,t1 = 4.101,4.121
    window=SensorWindow()
    window.begin(3,3.741,1)
    heading=RelativeHeading()
    window.put("imu",t0,2,(0.,0.,0.,0.))
    heading.rate(t0,window.heading_rates(t0))
    def deliver():
        window.put("imu",4.117,3,(.001,0.,0.,.001))
    if arrives_before:
        deliver()
    increment=heading.rate(t1,window.heading_rates(t1))*(t1-t0)
    if not arrives_before:
        deliver()
    return increment


def main():
    import inspect
    early,late = delayed_acquisition(True),delayed_acquisition(False)
    assert abs(early-.000012)<1e-12 and late==0
    print(json.dumps(dict(frozen_sensor_file=inspect.getfile(SensorWindow),frozen_heading_file=inspect.getfile(RelativeHeading),
                          early_integrated_rad=early,late_integrated_rad=late,
                          control_interval_s=[4.101,4.121],acquisition_s=4.117)))


if __name__=="__main__":
    main()
