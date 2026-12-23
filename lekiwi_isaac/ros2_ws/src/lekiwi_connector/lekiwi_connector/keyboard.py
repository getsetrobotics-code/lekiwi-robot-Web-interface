"""Drive the REAL LeKiwi over ROS 2 from this terminal. The page must have "ROS 2 control" on.

Hold a key to move:  w/s forward/back   a/d left/right   z/x rotate left/right   Space stop
Arm (small steps):   j/l pan   i/k lift   o/u elbow   m/n wrist flex   g/t wrist roll   v/c gripper open/close
+/- speed            q quit
"""
import math
import select
import sys
import termios
import time
import tty

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .joints import to_model, to_robot

BASE = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0), "z": (0, 0, 1), "x": (0, 0, -1)}
ARM = {"j": ("shoulder_pan", -1), "l": ("shoulder_pan", 1), "k": ("shoulder_lift", -1), "i": ("shoulder_lift", 1),
       "u": ("elbow_flex", -1), "o": ("elbow_flex", 1), "n": ("wrist_flex", -1), "m": ("wrist_flex", 1),
       "t": ("wrist_roll", -1), "g": ("wrist_roll", 1), "c": ("gripper", -1), "v": ("gripper", 1)}


class Keyboard(Node):
    def __init__(self):
        super().__init__("keyboard", namespace="lekiwi_real")
        self.vel = self.create_publisher(Twist, "cmd_vel", 1)
        self.arm = self.create_publisher(JointState, "arm_cmd", 1)
        self.create_subscription(JointState, "joint_states", self.on_joints, 1)
        self.now, self.goal, self.speed, self.drive, self.until = {}, {}, 0.1, (0, 0, 0), 0.0
        self.create_timer(0.05, self.tick)

    def on_joints(self, m):
        self.now = {n[4:]: to_robot(n[4:], p) for n, p in zip(m.name, m.position) if n.startswith("arm_")}

    def tick(self):
        """Terminals only repeat a held key, so each press drives for a moment; silence stops the robot."""
        if self.until and time.monotonic() > self.until:
            self.drive, self.until = (0, 0, 0), 0.0
            self.vel.publish(Twist())
        if self.until:
            t = Twist()
            t.linear.x, t.linear.y = self.drive[0] * self.speed, self.drive[1] * self.speed
            t.angular.z = self.drive[2] * self.speed * math.radians(300)
            self.vel.publish(t)

    def key(self, k):
        if k in BASE:
            held = self.until > 0 and self.drive == BASE[k]
            self.drive, self.until = BASE[k], time.monotonic() + (0.15 if held else 0.55)
        elif k == " ":
            self.until = 1e-9
        elif k in "+=":
            self.speed = min(0.3, self.speed + 0.05)
        elif k == "-":
            self.speed = max(0.05, self.speed - 0.05)
        elif k in ARM and self.now:
            j, d = ARM[k]
            t, g = self.goal.get(j, (0, 0))
            start = g if time.monotonic() - t < 1 else self.now[j]      # always start from where the joint is
            g = min(100.0, max(0.0 if j == "gripper" else -100.0, start + 2 * d))
            self.goal[j] = (time.monotonic(), g)
            self.arm.publish(JointState(name=["arm_" + j], position=[to_model(j, g)]))


def main():
    rclpy.init()
    node, fd = Keyboard(), sys.stdin.fileno()
    print(__doc__)
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if select.select([sys.stdin], [], [], 0)[0]:
                k = sys.stdin.read(1)
                if k == "q":
                    break
                node.key(k)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        if rclpy.ok():
            node.vel.publish(Twist())
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
