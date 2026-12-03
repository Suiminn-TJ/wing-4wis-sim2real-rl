"""Simulation link between actual ROS IMU payloads and their native acquisition clock."""
import json,struct,time
from pathlib import Path
class ImuSourceStamp:
    record=struct.Struct('=qqq10d')
    def __init__(self,root):
        self.path=Path(root)/'native-imu.bin'
        self.source=None
        self.tail=b''
        self.by_key={}
        self.log=(Path(root)/'ros-imu-link.jsonl').open('a')
        self.joints=(Path(root)/'ros-joint-receipts.csv').open('a', buffering=1)
    def read(self):
        if self.source is None:
            if not self.path.is_file():
                return
            self.source=self.path.open('rb',buffering=0)
        data=self.tail+self.source.read()
        complete=len(data)//self.record.size*self.record.size
        for row in self.record.iter_unpack(data[:complete]):
            emitted,acq,message,*values=row
            if acq!=message or acq>emitted:
                raise ValueError('IMU source clock contradicts native acquisition message')
            key=(emitted,tuple(values))
            if key in self.by_key and self.by_key[key]!=acq:
                raise ValueError('identical ROS IMU key has two native source clocks')
            self.by_key[key]=acq
        self.tail=data[complete:]
    def match(self,m):
        h=m.header.stamp
        ns=h.sec*1000000000+h.nanosec
        q,w,a=m.orientation,m.angular_velocity,m.linear_acceleration
        key=(ns,(q.x,q.y,q.z,q.w,w.x,w.y,w.z,a.x,a.y,a.z))
        deadline=time.monotonic()+.020
        while True:
            self.read()
            acq=self.by_key.get(key)
            if acq is not None or time.monotonic()>=deadline:
                break
            time.sleep(.0002)
        self.log.write(json.dumps(dict(ros_ns=ns,native_ns=acq))+'\n')
        return acq*1e-9 if acq is not None else None
