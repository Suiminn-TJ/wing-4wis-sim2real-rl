"""Exercise reset ordering and freshness with the real ROS sensor message types."""
import argparse
import json
import math
from pathlib import Path
import struct
import time
from types import SimpleNamespace

from gate_a.ros_sensors import JOINTS, SensorWindow, Sensors, joint_count


def check():
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2, PointField, JointState

    s=Sensors()
    result={}
    try:
        imu=Imu()
        imu.orientation.w=1.0
        joints=JointState(name=list(JOINTS),position=[0.]*8,velocity=[0.]*8)
        points=PointCloud2(height=1,width=1,point_step=12,row_step=12,
            fields=[PointField(name=n,offset=i*4,datatype=7,count=1) for i,n in enumerate("xyz")],
            data=struct.pack("<fff",1.,0.,0.))
        for m in (joints,imu,points): m.header.stamp.sec=1
        pubs=[s.node.create_publisher(type(m),name,qos_profile_sensor_data) for m,name in
              ((imu,"/robot1/imu"),(points,"/robot1/velodyne_points"),(joints,"/robot1/joint_states"))]
        s.begin(7,.8,time.time_ns())
        deadline=time.monotonic()+8.
        while s.ready(7,1.) is None and time.monotonic()<deadline:
            for pub,m in zip(pubs,(imu,points,joints)):pub.publish(m)
            time.sleep(.015)
        proof=s.ready(7,1.)
        assert proof and proof["finite_xyz"]==1 and proof["joint_count"]==8
        result["real_ros_loopback"]=proof
        assert s.ready(8,1.) is None and s.ready(7,1.101) is None
        result["wrong_generation_and_stale_imu_blocked"]=True
    finally:
        s.close()
    w=SensorWindow()
    w.begin(8,.05,1000)
    # This delayed writer packet has a plausible sim stamp after rewind.
    for k,v in (("cloud",(17,None)),("imu",(0.,0.,0.)),("joints",8)):
        w.put(k,.07,999,v)
        w.put(k,.04,1001,v)
    assert w.ready(8,.07) is None
    w.put("joints",.07,1010,7)
    w.put("cloud",.07,1010,(0,None))
    w.put("imu",.07,1010,(0.,0.,0.))
    assert w.ready(8,.07) is None
    w.put("cloud",.07,1010,(17,None))
    assert w.ready(8,.07) is None
    w.put("joints",.07,1010,8)
    assert w.ready(8,.07) is not None and w.ready(8,.171) is None
    # Pausing advances no simulation time; a rewind starts a new epoch.
    w.begin(9,0.,2000)
    assert w.ready(9,0.) is None
    assert joint_count(SimpleNamespace(name=JOINTS,position=[0.]*8,velocity=[0.]*7+[float("nan")]))==7
    result.update(pre_reset_stamp_rejected=True,late_writer_after_rewind_rejected=True,
                  missing_channel_rejected=True,empty_cloud_rejected=True,nonfinite_joint_rejected=True,
                  pause_keeps_sim_age=True,rewind_clears_prior_evidence=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    path=parser.parse_args().output
    data=check()
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x") as out:json.dump(data,out,indent=2);out.write("\n")
    print("ROS loopback and reset rejection checks passed")
