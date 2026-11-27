"""Use real ROS endpoints inside the policy namespace and in the scorer domain."""
import json
import os
from pathlib import Path
import socket
import sys
import time
from urllib.parse import urlparse

def probe(spec):
    import rclpy
    from gazebo_msgs.srv import GetEntityState
    from nav_msgs.msg import Odometry
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import String
    from std_srvs.srv import Empty
    from tf2_msgs.msg import TFMessage
    os.environ["ROS_DOMAIN_ID"]=str(spec["domain"])
    rclpy.init(args=[])
    node=rclpy.create_node("gate_a_policy_boundary_probe_"+str(os.getpid()))
    rx={"odom":0,"dynamic_truth":0,"world_odom":0,"self_echo":0}
    qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT)
    def odom(msg):
        rx["odom"]+=1
    def tf(msg):
        for trans in msg.transforms:
            parent,child=trans.header.frame_id.lstrip("/"),trans.child_frame_id.lstrip("/")
            if (parent,child)==("robot1/odom","robot1/base_link"): rx["dynamic_truth"]+=1
            if (parent,child)==("world","robot1/odom"): rx["world_odom"]+=1
    def echo(msg):
        if msg.data=="local-control": rx["self_echo"]+=1
    local=node.create_publisher(String,"/gate_a_probe_echo",10)
    node.create_subscription(String,"/gate_a_probe_echo",echo,10)
    node.create_subscription(Odometry,"/robot1/odom",odom,qos)
    node.create_subscription(TFMessage,"/tf",tf,qos)
    static=QoSProfile(depth=2,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(TFMessage,"/tf_static",tf,static)
    reset=node.create_client(Empty,"/reset_simulation")
    end=time.monotonic()+spec.get("seconds",4.)
    while time.monotonic()<end:
        local.publish(String(data="local-control"))
        rclpy.spin_once(node,timeout_sec=.04)
        time.sleep(.01)
    uri=urlparse(spec["master"])
    try:
        with socket.create_connection((uri.hostname,uri.port),timeout=.25):
            transport=True
    except OSError:
        transport=False
    entities=[name for name,_ in node.get_service_names_and_types() if name.endswith("/get_entity_state")]
    pose_read=False
    for name in entities:
        client=node.create_client(GetEntityState,name)
        if client.wait_for_service(timeout_sec=.5):
            future=client.call_async(GetEntityState.Request(name="robot1",reference_frame="world"))
            rclpy.spin_until_future_complete(node,future,timeout_sec=1.)
            if future.done() and future.result() is not None:
                pose_read=bool(future.result().success)
    result={**rx,"entity_pose_read":pose_read,"domain":spec["domain"],"reset_service":reset.service_is_ready(),
            "model_state_services":[name for name,_ in node.get_service_names_and_types()
                                    if name.endswith(("get_entity_state","get_model_state"))],
            "gazebo_transport":transport,"scorer_path_visible":Path(spec["scorer_path"]).exists(),
            "network_namespace":os.readlink("/proc/self/ns/net"),
            "ipc_namespace":os.readlink("/proc/self/ns/ipc")}
    node.destroy_node()
    rclpy.shutdown()
    return result

if __name__=="__main__":
    print(json.dumps({"ready":True}),flush=True)
    for line in sys.stdin:
        print(json.dumps(probe(json.loads(line))),flush=True)
