"""Check short-range downward lidar returns against the fixed aircraft mesh at rest."""
import argparse
import collections
import json
import math
import struct
import time

import rclpy
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

from prepare import REGION, WING, load_stl, overlaps, plane_height, world_vertex

def surface_facets():
    verts, faces = load_stl(WING)
    verts = [world_vertex(v) for v in verts]
    result = []
    for face in faces:
        if overlaps(face, verts):
            tri = [verts[i] for i in face]
            x,y,_ = zip(*tri)
            result.append((min(x),max(x),min(y),max(y),tri))
    return result

def surface_z(facets, x, y):
    hits = (plane_height(tri,x,y) for x0,x1,y0,y1,tri in facets
            if x0-1e-8 <= x <= x1+1e-8 and y0-1e-8 <= y <= y1+1e-8)
    return max((z for z in hits if z is not None), default=None)

def compare(msg, tf, facets):
    fields = {field.name:field for field in msg.fields}
    if any(fields[key].count != 1 or fields[key].datatype != PointField.FLOAT32 for key in "xyz"):
        raise ValueError("Expected named FLOAT32 XYZ fields")
    ox, oy, oz = (fields[k].offset for k in "xyz")
    read = struct.Struct(">f" if msg.is_bigendian else "<f").unpack_from
    data = memoryview(msg.data)
    q = tf.rotation
    t = tf.translation
    # Rotation rows from a normalized TF quaternion.
    r00,r01,r02 = 1-2*(q.y*q.y+q.z*q.z), 2*(q.x*q.y-q.w*q.z), 2*(q.x*q.z+q.w*q.y)
    r10,r11,r12 = 2*(q.x*q.y+q.w*q.z), 1-2*(q.x*q.x+q.z*q.z), 2*(q.y*q.z-q.w*q.x)
    r20,r21,r22 = 2*(q.x*q.z-q.w*q.y), 2*(q.y*q.z+q.w*q.x), 1-2*(q.x*q.x+q.y*q.y)
    residuals = []
    for row in range(msg.height):
        for col in range(msg.width):
            i = row*msg.row_step + col*msg.point_step
            x,y,z = read(data,i+ox)[0], read(data,i+oy)[0], read(data,i+oz)[0]
            if not .90 <= math.hypot(x,y,z) <= 1.80 or z >= -.10:
                continue
            wx = t.x + r00*x + r01*y + r02*z
            wy = t.y + r10*x + r11*y + r12*z
            if not (REGION[0] <= wx <= REGION[1] and REGION[2] <= wy <= REGION[3]):
                continue
            expected = surface_z(facets,wx,wy)
            if expected is not None:
                wz = t.z + r20*x + r21*y + r22*z
                residuals.append(abs(wz-expected))
    residuals.sort()
    n = len(residuals)
    return {"stamp_ns":Time.from_msg(msg.header.stamp).nanoseconds, "compared":n,
            "fraction_within_5cm":sum(x <= .05 for x in residuals)/n if n else 0.,
            "median_height_error_m":residuals[n//2] if n else None,
            "p95_height_error_m":residuals[math.ceil(.95*n)-1] if n else None}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames",type=int,default=3)
    parser.add_argument("--timeout",type=float,default=15)
    args = parser.parse_args()
    if args.frames < 1 or args.timeout <= 0:
        parser.error("frames and timeout must be positive")
    deadline = time.monotonic()+args.timeout
    facets = surface_facets()
    rclpy.init()
    node = rclpy.create_node("wing_lidar_geometry_probe", parameter_overrides=[
        Parameter("use_sim_time",Parameter.Type.BOOL,True)])
    tf = Buffer(cache_time=Duration(seconds=30))
    listener = TransformListener(tf,node)
    clouds = collections.deque(maxlen=12)
    sub = node.create_subscription(PointCloud2,"/robot1/velodyne_points",clouds.append,qos_profile_sensor_data)
    rows = []
    last_tf_error = ""
    try:
        while len(rows) < args.frames and time.monotonic() < deadline:
            rclpy.spin_once(node,timeout_sec=.1)
            if not clouds:
                continue
            cloud = clouds[0]
            if cloud.header.frame_id != "robot1/velodyne_base_link":
                raise ValueError(f"Unexpected lidar frame: {cloud.header.frame_id}")
            try:
                transform = tf.lookup_transform("world",cloud.header.frame_id,Time.from_msg(cloud.header.stamp))
            except TransformException as err:
                last_tf_error = str(err)
                continue
            clouds.popleft()
            row = compare(cloud,transform.transform,facets)
            if not rows or row["stamp_ns"] > rows[-1]["stamp_ns"]:
                rows.append(row)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    passed = len(rows) == args.frames and all(r["compared"] >= 30 and
                                               r["fraction_within_5cm"] >= .90 for r in rows)
    print(json.dumps({"passed":passed, "frames":rows, "last_tf_lookup_error":last_tf_error},indent=2))
    return 0 if passed else 1

if __name__ == "__main__":
    raise SystemExit(main())
