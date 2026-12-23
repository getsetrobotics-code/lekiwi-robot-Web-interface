#!/usr/bin/env python3
"""Episode recorder for VLA / imitation learning (LeRobot-style fields, plain .npz output).

Samples the latest front image, wrist image, joint state and commanded action at a fixed rate and
writes one file per episode to ~/lekiwi_isaac/data/episode_XXXX.npz

Services-free control through a std_msgs/String topic:
  ros2 topic pub --once /lekiwi/recorder/cmd std_msgs/msg/String "{data: start}"   # begin episode
  ros2 topic pub --once /lekiwi/recorder/cmd std_msgs/msg/String "{data: stop}"    # save episode
  ros2 topic pub --once /lekiwi/recorder/cmd std_msgs/msg/String "{data: discard}" # drop episode
Optional language instruction stored with the episode: parameter `task` (VLA prompt).
"""
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String


def img_to_np(msg: Image):
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4}.get(msg.encoding)
    if ch is None:
        return None
    a = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, ch)
    return a[..., :3].copy()


class Recorder(Node):
    def __init__(self):
        super().__init__("lekiwi_recorder")
        self.declare_parameter("rate_hz", 10.0)
        self.declare_parameter("out_dir", os.path.expanduser("~/lekiwi_isaac/data"))
        self.declare_parameter("task", "pick up the red cube and place it in the bowl")
        self.out = self.get_parameter("out_dir").value
        os.makedirs(self.out, exist_ok=True)
        self.front = self.wrist = self.js = self.arm_cmd = None
        self.twist = np.zeros(3, dtype=np.float32)
        self.rec = False
        self.buf = {k: [] for k in ("front", "wrist", "state", "action", "t")}
        self.create_subscription(Image, "/lekiwi/front/image_raw", lambda m: setattr(self, "front", img_to_np(m)), 1)
        self.create_subscription(Image, "/lekiwi/wrist/image_raw", lambda m: setattr(self, "wrist", img_to_np(m)), 1)
        self.create_subscription(JointState, "/lekiwi/joint_states", lambda m: setattr(self, "js", m), 10)
        self.create_subscription(JointState, "/lekiwi/arm_cmd", lambda m: setattr(self, "arm_cmd", m), 10)
        self.create_subscription(Twist, "/lekiwi/cmd_vel", self.on_twist, 10)
        self.create_subscription(String, "/lekiwi/recorder/cmd", self.on_cmd, 10)
        self.create_timer(1.0 / self.get_parameter("rate_hz").value, self.sample)
        self.get_logger().info("recorder ready; send start/stop/discard on /lekiwi/recorder/cmd")

    def on_twist(self, m):
        self.twist = np.array([m.linear.x, m.linear.y, m.angular.z], dtype=np.float32)

    def on_cmd(self, m):
        c = m.data.strip().lower()
        if c == "start":
            self.buf = {k: [] for k in self.buf}
            self.rec = True
            self.get_logger().info("recording...")
        elif c == "stop" and self.rec:
            self.rec = False
            self.save()
        elif c == "discard":
            self.rec = False
            self.buf = {k: [] for k in self.buf}
            self.get_logger().info("discarded")

    def sample(self):
        if not self.rec or self.js is None or self.front is None or self.wrist is None:
            return
        state = np.array(self.js.position, dtype=np.float32)
        act = (np.concatenate([np.array(self.arm_cmd.position, dtype=np.float32), self.twist])
               if self.arm_cmd is not None else np.concatenate([np.zeros(6, np.float32), self.twist]))
        self.buf["front"].append(self.front)
        self.buf["wrist"].append(self.wrist)
        self.buf["state"].append(state)
        self.buf["action"].append(act)
        self.buf["t"].append(time.time())

    def save(self):
        n = len(self.buf["t"])
        if n < 2:
            self.get_logger().warn("episode too short, not saved")
            return
        idx = len([f for f in os.listdir(self.out) if f.startswith("episode_")])
        path = os.path.join(self.out, f"episode_{idx:04d}.npz")
        np.savez_compressed(
            path,
            front=np.stack(self.buf["front"]), wrist=np.stack(self.buf["wrist"]),
            state=np.stack(self.buf["state"]), action=np.stack(self.buf["action"]),
            t=np.array(self.buf["t"]), joint_names=np.array(self.js.name),
            task=np.array(self.get_parameter("task").value),
        )
        self.get_logger().info(f"saved {path} ({n} frames)")


def main():
    rclpy.init()
    n = Recorder()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
