"""Timestamped onboard sensor samples. All times used by the controller are sim seconds."""
from collections import deque
import math
import threading
import time

JOINTS = tuple(f"{wheel}_{joint}_joint" for wheel in ("fl", "fr", "rl", "rr")
               for joint in ("steer", "wheel"))


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def euler_yaw_rate(pitch, roll, q, r):
    """World-vertical heading rate from body-frame gyro, without an absolute yaw."""
    cp = math.cos(pitch)
    if abs(cp) < 1e-6 or not math.isfinite(q) or not math.isfinite(r):
        return None
    return (math.sin(roll)*q + math.cos(roll)*r) / cp


def joint_count(msg):
    if (len(msg.name) != len(set(msg.name)) or len(msg.name) != len(msg.position)
            or len(msg.name) != len(msg.velocity)):
        return 0
    return sum(name in JOINTS and math.isfinite(p) and math.isfinite(v)
               for name,p,v in zip(msg.name,msg.position,msg.velocity))


class SensorWindow:
    """Reject pre-reset acquisition, including late DDS packets after a sim-clock rewind."""
    def __init__(self):
        self.lock = threading.Lock()
        self.cloud_frames = 0
        self.valid_points = 0
        self.generation = None
        self.begin(None, -1., 0)

    def begin(self, generation, sim_t, wall_ns):
        with self.lock:
            self.generation, self.floor, self.writer_floor = generation, sim_t, wall_ns
            self.data = {key: deque(maxlen=64) for key in ("cloud","imu","joints")}
            self.valid_points = 0

    def put(self, key, t, source_ns, value):
        with self.lock:
            if not (t > self.floor and source_ns >= self.writer_floor and source_ns > 0):
                return
            self.data[key].append((t,value))
            if key == "cloud":
                self.cloud_frames += 1
                self.valid_points = value[0]

    def _last(self, key, now, age):
        return max(((t,v) for t,v in reversed(self.data[key]) if -1e-8 <= now-t <= age+1e-8),
                   key=lambda sample:sample[0], default=(None,None))

    def gyro(self, now):
        with self.lock:
            _, imu = self._last("imu",now,.10)
            return imu[0] if imu is not None else None

    def inertial(self, now):
        with self.lock:
            t, value = self._last("imu",now,.10)
            return t, value[:3] if value is not None else None

    def heading_rates(self, now):
        with self.lock:
            return [(t, v[3]) for t, v in self.data["imu"]
                    if t <= now+1e-9 and len(v) >= 4 and v[3] is not None]

    def scan(self, now):
        with self.lock:
            return self._last("cloud",now,.25)

    def ready(self, generation, now):
        with self.lock:
            ct,cloud = self._last("cloud",now,.25)
            it,imu = self._last("imu",now,.1)
            jt,joints = self._last("joints",now,.1)
            if (generation != self.generation or cloud is None or cloud[0] < 1
                    or imu is None or joints != len(JOINTS)):
                return None
            return dict(generation=generation,reset_stamp=self.floor,ready_stamp=now,
                        cloud_stamp=ct,finite_xyz=cloud[0],imu_stamp=it,joint_stamp=jt,
                        joint_names=list(JOINTS),joint_count=joints)


class Sensors(SensorWindow):
    def __init__(self):
        super().__init__()
        import numpy as np
        import rclpy
        from sensor_msgs.msg import Imu, JointState, PointCloud2
        from rclpy.qos import qos_profile_sensor_data
        self.ros=rclpy
        self.context=rclpy.context.Context()
        rclpy.init(context=self.context)
        self.node=rclpy.create_node("gate_onboard_receiver",context=self.context)

        import os
        source_clock=None
        if folder:=os.environ.get("WING_GOLDEN_IMU_DIR"):
            from .imu_source_stamp import ImuSourceStamp
            source_clock=ImuSourceStamp(folder)

        def imu(m, info):
            source_t=source_clock.match(m) if source_clock is not None else stamp(m)
            if source_t is None:
                return
            x,y,z,w = (getattr(m.orientation,k) for k in ("x","y","z","w"))
            wz = float(m.angular_velocity.z)
            norm = math.sqrt(x*x+y*y+z*z+w*w)
            if not math.isfinite(norm) or norm<.5 or not math.isfinite(wz):
                return
            x,y,z,w = (v/norm for v in (x,y,z,w))
            pitch = math.asin(max(-1.,min(1.,2*(w*y-z*x))))
            roll = math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
            yaw_rate = euler_yaw_rate(pitch,roll,float(m.angular_velocity.y),wz)
            self.put("imu",source_t,info["source_timestamp"],(wz,pitch,roll,yaw_rate))

        def joints(m, info):
            count = joint_count(m)
            if source_clock is not None:
                source_clock.joints.write(f"{m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec},"
                                          f"{info['source_timestamp']},{time.time_ns()},{count}\n")
            self.put("joints",stamp(m),info["source_timestamp"],count)

        def cloud(m, info):
            fields={f.name:f for f in m.fields}
            axes=[]
            for key in ("x","y","z"):
                f=fields.get(key)
                if f is None or f.count!=1 or f.datatype not in (7,8):
                    return
                dtype=np.dtype((">" if m.is_bigendian else "<")+{7:"f4",8:"f8"}[f.datatype])
                if f.offset+dtype.itemsize>m.point_step or len(m.data)<m.height*m.row_step:
                    return
                if not m.width or not m.height:
                    self.put("cloud",stamp(m),info["source_timestamp"],(0,None))
                    return
                axes.append(np.ndarray((m.height,m.width),dtype=dtype,buffer=m.data,offset=f.offset,
                                       strides=(m.row_step,m.point_step)))
            x,y,z=axes
            ok=np.isfinite(x)&np.isfinite(y)&np.isfinite(z)&((x!=0)|(y!=0)|(z!=0))
            local=ok & (np.abs(x)<=4) & (np.abs(y)<=4) & (np.abs(z)<=1)
            self.put("cloud",stamp(m),info["source_timestamp"],
                     (int(ok.sum()),np.column_stack([a[local] for a in axes])))

        def subscribe(message_type, topic, callback):
            qos = qos_profile_sensor_data
            if source_clock is not None:
                from rclpy.qos import QoSProfile, ReliabilityPolicy
                deadline = time.monotonic() + 5.
                while not (writers := self.node.get_publishers_info_by_topic(topic)):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"no golden publisher on {topic} before world release")
                    time.sleep(.01)
                if len(writers) != 1:
                    raise ValueError(f"golden topic {topic} has multiple publishers")
                offered = writers[0].qos_profile
                if topic.endswith("/joint_states") and offered.reliability != ReliabilityPolicy.RELIABLE:
                    raise ValueError("the registered chassis must offer reliable joint states")
                # Room for an entire acquisition cohort while the host is descheduled.
                qos = QoSProfile(depth=max(10, offered.depth), reliability=offered.reliability)
                with (source_clock.path.parent / "ros-offers.txt").open("a") as proof:
                    print(topic, offered.reliability.name, offered.depth, qos.depth, file=proof)
            self.node.create_subscription(message_type,topic,callback,qos)

        subscribe(Imu, "/robot1/imu", imu)
        subscribe(JointState, "/robot1/joint_states", joints)
        subscribe(PointCloud2, "/robot1/velodyne_points", cloud)
        # Humble's Python executor discards the writer timestamp from take_message().
        # Keep that metadata for these three subscriptions so rewind cannot revive old packets.
        class SensorExecutor(rclpy.executors.SingleThreadedExecutor):
            def _take_subscription(self, sub):
                with sub.handle:
                    return sub.handle.take_message(sub.msg_type,sub.raw)

            async def _execute_subscription(self, sub, pair):
                if pair is not None:
                    sub.callback(*pair)

        self.executor=SensorExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread=threading.Thread(target=self.executor.spin,daemon=True)
        self.thread.start()

    def close(self):
        self.executor.shutdown(timeout_sec=2.)
        self.thread.join(timeout=2.)
        self.node.destroy_node()
        self.ros.shutdown(context=self.context)


def wait_after_reset(sim, row, sensors, mode, timeout=25.):
    sensors.begin(row.generation,row.t,time.time_ns())
    deadline=time.monotonic()+timeout
    while True:
        proof=sensors.ready(row.generation,row.t)
        if proof:
            sensors.reset_proof=proof
            return row
        if time.monotonic()>=deadline:
            raise TimeoutError(f"reset sensor readiness watchdog for generation {row.generation}")
        sim.tick(switch="stop",mode=mode)
        row=sim.read()
        if row.generation!=sensors.generation or row.t<sensors.floor:
            sensors.begin(row.generation,row.t,time.time_ns())
