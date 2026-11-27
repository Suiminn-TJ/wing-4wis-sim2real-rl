"""Receive normal onboard IMU/pointcloud topics in the private driver process."""
from collections import deque
import math
import threading

class Sensors:
    def __init__(self):
        import rclpy
        from sensor_msgs.msg import Imu, PointCloud2
        from rclpy.qos import qos_profile_sensor_data
        from bench.run_benchmark import finite_points
        self.ros=rclpy
        self.context=rclpy.context.Context()
        rclpy.init(context=self.context)
        self.node=rclpy.create_node("gate_a_onboard_receiver",context=self.context)
        self.lock=threading.Lock()
        self.rates=deque(maxlen=600)
        self.cloud_frames=0
        self.valid_points=0
        def imu(m):
            t=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
            if math.isfinite(m.angular_velocity.z):
                with self.lock:self.rates.append((t,float(m.angular_velocity.z)))
        def cloud(m):
            n=finite_points(m)
            with self.lock:
                self.cloud_frames+=1
                self.valid_points=n
        self.node.create_subscription(Imu,"/robot1/imu",imu,qos_profile_sensor_data)
        self.node.create_subscription(PointCloud2,"/robot1/velodyne_points",cloud,qos_profile_sensor_data)
        self.executor=rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread=threading.Thread(target=self.executor.spin,daemon=True)
        self.thread.start()
    def gyro(self,t):
        with self.lock:
            if self.rates:
                for stamp,v in reversed(self.rates):
                    if 0<=t-stamp<=.1:return v
        return None
    def close(self):
        self.executor.shutdown(timeout_sec=2.)
        self.thread.join(timeout=2.)
        self.node.destroy_node()
        self.ros.shutdown(context=self.context)
