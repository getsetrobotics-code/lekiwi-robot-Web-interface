#!/usr/bin/env python3
"""Keyboard teleop for the LeKiwi sim (ROS 2 Humble, system python3.10).

Publishes
  /lekiwi/cmd_vel  geometry_msgs/Twist        base (kiwi/holonomic)
  /lekiwi/arm_cmd  sensor_msgs/JointState     arm joint position targets (rad)

Base:  w/s forward/back   a/d strafe left/right   q/e rotate left/right   space STOP
       (base velocity is latched: it keeps moving until you press space)
Arm :  1/2 pan -/+   3/4 shoulder_lift -/+   5/6 elbow -/+   7/8 wrist_flex -/+
       9/0 wrist_roll -/+   o/c gripper open/close   h arm home   x quit
"""
import select
import sys
import termios
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import JointState

# Must match the joint names the sim reports on /lekiwi/joint_states. Override with ROS params.
DEFAULT_ARM = ["arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex",
               "arm_wrist_flex", "arm_wrist_roll", "arm_gripper"]

ARM_KEYS = {"1": (0, -1), "2": (0, 1), "3": (1, -1), "4": (1, 1), "5": (2, -1), "6": (2, 1),
            "7": (3, -1), "8": (3, 1), "9": (4, -1), "0": (4, 1), "o": (5, 1), "c": (5, -1)}
BASE_KEYS = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0),
             "q": (0, 0, 1), "e": (0, 0, -1)}


class Teleop(Node):
    def __init__(self):
        super().__init__("lekiwi_keyboard_teleop")
        self.declare_parameter("arm_joint_names", DEFAULT_ARM)
        self.declare_parameter("lin_speed", 0.2)
        self.declare_parameter("ang_speed", 0.8)
        self.declare_parameter("arm_step", 0.08)
        self.names = list(self.get_parameter("arm_joint_names").value)
        self.lin = self.get_parameter("lin_speed").value
        self.ang = self.get_parameter("ang_speed").value
        self.step = self.get_parameter("arm_step").value
        self.arm = [0.0] * len(self.names)
        self.vel_pub = self.create_publisher(Twist, "/lekiwi/cmd_vel", 10)
        self.arm_pub = self.create_publisher(JointState, "/lekiwi/arm_cmd", 10)
        self.twist = Twist()
        self.create_timer(0.05, self.tick)  # 20 Hz keeps the sim watchdog fed

    def tick(self):
        self.vel_pub.publish(self.twist)
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = self.names
        js.position = list(self.arm)
        self.arm_pub.publish(js)

    def handle(self, k):
        if k in BASE_KEYS:
            x, y, w = BASE_KEYS[k]
            self.twist = Twist()
            self.twist.linear.x, self.twist.linear.y = x * self.lin, y * self.lin
            self.twist.angular.z = w * self.ang
        elif k == " ":
            self.twist = Twist()
        elif k in ARM_KEYS:
            i, s = ARM_KEYS[k]
            self.arm[i] += s * self.step
        elif k == "h":
            self.arm = [0.0] * len(self.names)
        elif k == "x":
            return False
        return True


def main():
    rclpy.init()
    node = Teleop()
    print(__doc__)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        run = True
        while rclpy.ok() and run:
            rclpy.spin_once(node, timeout_sec=0.02)
            if select.select([sys.stdin], [], [], 0)[0]:
                run = node.handle(sys.stdin.read(1))
            # base velocity is latched: it keeps moving until you press space or another base key
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        node.vel_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
