"""Real LeKiwi <-> ROS 2. Talks to the control page (~/lekiwi_control), which owns the robot.

Out (namespace /lekiwi_real): joint_states, odom, pose, map, cloud, ros_control, front|wrist/image_raw[/compressed], tf
In: cmd_vel (Twist, m/s and rad/s), arm_cmd (JointState, radians, any subset of the arm joints)
"""
import json
import math
import threading
import time

import rclpy
import zmq
from geometry_msgs.msg import PoseStamped, Quaternion, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image, JointState, PointCloud2, PointField
from std_msgs.msg import Bool
from tf2_ros import TransformBroadcaster

from .joints import ARM, to_model, to_robot, wheel_rates


def quat(yaw):
    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


class Bridge(Node):
    def __init__(self):
        super().__init__("bridge", namespace="lekiwi_real")
        port = self.declare_parameter("port", 5565).value
        ctx = zmq.Context.instance()
        self.rx, self.tx = ctx.socket(zmq.SUB), ctx.socket(zmq.PUSH)
        self.rx.setsockopt(zmq.RCVHWM, 20)
        self.rx.setsockopt(zmq.SUBSCRIBE, b"")
        self.tx.setsockopt(zmq.IMMEDIATE, 1)
        self.tx.setsockopt(zmq.SNDHWM, 5)
        self.tx.setsockopt(zmq.LINGER, 0)
        self.rx.connect(f"tcp://127.0.0.1:{port}")
        self.tx.connect(f"tcp://127.0.0.1:{port + 1}")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.joints = self.create_publisher(JointState, "joint_states", 10)
        self.odom = self.create_publisher(Odometry, "odom", 10)
        self.pose = self.create_publisher(PoseStamped, "pose", 10)
        self.map = self.create_publisher(OccupancyGrid, "map", latched)
        self.cloud = self.create_publisher(PointCloud2, "cloud", latched)
        self.active = self.create_publisher(Bool, "ros_control", latched)
        self.raw = {c: self.create_publisher(Image, f"{c}/image_raw", qos_profile_sensor_data) for c in ("front", "wrist")}
        self.jpg = {c: self.create_publisher(CompressedImage, f"{c}/image_raw/compressed", qos_profile_sensor_data) for c in ("front", "wrist")}
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self.on_twist, 1)
        self.create_subscription(JointState, "arm_cmd", self.on_arm, 1)
        self.wheels, self.t_state, self.was, self.seen = {}, None, None, False
        threading.Thread(target=self.receive, daemon=True).start()

    # ----- ROS -> robot -----
    def send(self, m):
        try:
            self.tx.send_string(json.dumps(m), zmq.NOBLOCK)
        except zmq.Again:
            pass
        if self.was is False:
            self.get_logger().warn('Command ignored: turn on "Enable control" and "ROS 2 control" on the page.', throttle_duration_sec=5)

    def on_twist(self, m):
        self.send({"vel": [m.linear.x, m.linear.y, math.degrees(m.angular.z)]})

    def on_arm(self, m):
        arm = {n.removeprefix("arm_"): p for n, p in zip(m.name, m.position)}
        bad = [n for n in arm if n not in ARM]
        if bad:
            self.get_logger().warn(f"Unknown arm joints: {bad}", throttle_duration_sec=5)
        arm = {j: to_robot(j, p) for j, p in arm.items() if j in ARM and math.isfinite(p)}
        if arm:
            self.send({"arm": arm})

    # ----- robot -> ROS -----
    def receive(self):
        while rclpy.ok():
            if not self.rx.poll(2000):
                if self.t_state is None or time.monotonic() - self.t_state > 2:
                    self.get_logger().warn("No robot data. Is the control page running and the robot connected?", throttle_duration_sec=10)
                    self.seen = False
                continue
            kind, *data = self.rx.recv_multipart()
            try:
                getattr(self, "got_" + kind.decode())(*data)
            except Exception as e:  # noqa: BLE001 - one bad message must not end the bridge
                if not rclpy.ok():
                    return
                self.get_logger().error(f"{kind}: {e!r}", throttle_duration_sec=5)

    def got_state(self, data):
        s, now, t = json.loads(data), self.get_clock().now().to_msg(), time.monotonic()
        dt = min(t - self.t_state, 0.2) if self.t_state else 0.0
        self.t_state = t
        if not self.seen:
            self.get_logger().info("Receiving the real robot.")
            self.seen = True
        vx, vy, wz = s["vel"][0], s["vel"][1], math.radians(s["vel"][2])
        rates = wheel_rates(vx, vy, wz)
        for n, r in rates.items():
            self.wheels[n] = (self.wheels.get(n, 0.0) + r * dt) % (2 * math.pi)
        js = JointState()
        js.header.stamp = now
        arm = [j for j in ARM if j in s["arm"]]
        js.name = ["arm_" + j for j in arm] + list(self.wheels)
        js.position = [to_model(j, s["arm"][j]) for j in arm] + list(self.wheels.values())
        self.joints.publish(js)

        (x, y, a), (mx, my, ma) = s["odom"], s["pose"]
        o = Odometry()
        o.header.stamp, o.header.frame_id, o.child_frame_id = now, "odom", "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.orientation = x, y, quat(a)
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = vx, vy, wz
        self.odom.publish(o)
        p = PoseStamped()
        p.header.stamp, p.header.frame_id = now, "map"
        p.pose.position.x, p.pose.position.y, p.pose.orientation = mx, my, quat(ma)
        self.pose.publish(p)
        d = ma - a                                       # map -> odom = map -> base * (odom -> base)^-1
        c, sn = math.cos(d), math.sin(d)
        self.tf.sendTransform([self.transform(now, "odom", "base_link", x, y, a),
                               self.transform(now, "map", "odom", mx - c * x + sn * y, my - sn * x - c * y, d)])
        if s["ros"] != self.was:
            self.was = s["ros"]
            self.active.publish(Bool(data=self.was))
            self.get_logger().info("ROS 2 controls the robot." if self.was else "Watching only: ROS 2 commands are ignored.")

    @staticmethod
    def transform(stamp, parent, child, x, y, yaw):
        t = TransformStamped()
        t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.rotation = x, y, quat(yaw)
        return t

    def got_image(self, cam, jpg):
        cam, now = cam.decode(), self.get_clock().now().to_msg()
        if self.jpg[cam].get_subscription_count():
            m = CompressedImage(format="jpeg", data=jpg)
            m.header.stamp, m.header.frame_id = now, f"{cam}_camera"
            self.jpg[cam].publish(m)
        if self.raw[cam].get_subscription_count():
            import cv2
            import numpy as np
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            m = Image(height=img.shape[0], width=img.shape[1], encoding="bgr8", step=img.shape[1] * 3)
            m.header.stamp, m.header.frame_id = now, f"{cam}_camera"
            m.data = img.tobytes()
            self.raw[cam].publish(m)

    def got_map(self, head, cells):
        h, m = json.loads(head), OccupancyGrid()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
        m.info.width, m.info.height, m.info.resolution = h["w"], h["h"], h["res"]
        m.info.origin.position.x, m.info.origin.position.y = h["x"], h["y"]
        m.info.origin.orientation.w = 1.0
        import array
        m.data = array.array("b", cells)
        self.map.publish(m)

    def got_cloud(self, data):
        """The dense 3D map: x, y, z in millimetres (int16) for all points, then red, green, blue for all points."""
        import array
        import numpy as np
        n = len(data) // 9
        a = np.zeros(n, [("p", "<f4", 3), ("c", "u1", 4)])
        a["p"] = np.frombuffer(data, "<i2", 3 * n).reshape(n, 3) / 1000
        a["c"][:, 2::-1] = np.frombuffer(data, np.uint8, 3 * n, 6 * n).reshape(n, 3)       # "rgb" is stored as b, g, r, 0
        m = PointCloud2(height=1, width=n, point_step=16, row_step=16 * n, is_dense=True)
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
        m.fields = [PointField(name=k, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, k in enumerate(("x", "y", "z", "rgb"))]
        m.data = array.array("B", a.tobytes())
        self.cloud.publish(m)


def main():
    rclpy.init()
    node = Bridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
