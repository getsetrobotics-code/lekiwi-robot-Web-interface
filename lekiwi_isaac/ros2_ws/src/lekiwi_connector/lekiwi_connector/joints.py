"""Angles of the real arm <-> joint angles of LeKiwi.urdf (radians). Pure maths, no ROS.

The robot reports -100..100 (gripper 0..100) over each joint's calibrated range. The middle of
that range is the zero pose of the SO-101 model; LeKiwi.urdf was drawn in a folded pose, so each
joint needs an offset, and most turn the other way. test/test_joints.py checks this against the
SO-101 model.
"""
import math

import numpy as np

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
# range_max - range_min in my_lekiwi.json on the Orin, 4095 steps per turn. Update after recalibrating the arm.
STEPS = {"shoulder_pan": 2239, "shoulder_lift": 2191, "elbow_flex": 2209, "wrist_flex": 2265, "wrist_roll": 4095, "gripper": 1382}
SIGN = {"shoulder_pan": 1, "shoulder_lift": -1, "elbow_flex": -1, "wrist_flex": -1, "wrist_roll": -1, "gripper": -1}
OFFSET_DEG = {"shoulder_pan": 0.0, "shoulder_lift": -95.1, "elbow_flex": 85.3, "wrist_flex": 74.8, "wrist_roll": 90.0, "gripper": 11.0}

# LeKiwi.urdf: +y is the robot's front. Centre between the wheels, axle height and wheel layout in its base frame.
CENTRE = np.array([0.0, -0.0126])
WHEEL_R = 0.05
GROUND = WHEEL_R - 0.018           # the base plate's height above the floor
WHEELS = {"base_left_wheel": ((-0.086, 0.049), (-0.866, 0.5)), "base_back_wheel": ((0.001, -0.119), (0.0, -1.0)),
          "base_right_wheel": ((0.086, 0.051), (0.866, 0.5))}


def _deg_per_unit(j):
    return STEPS[j] * 360 / 4095 / (100 if j == "gripper" else 200)


def to_model(j, value):
    return math.radians(OFFSET_DEG[j] + SIGN[j] * value * _deg_per_unit(j))


def to_robot(j, rad):
    v = (math.degrees(rad) - OFFSET_DEG[j]) * SIGN[j] / _deg_per_unit(j)
    return min(100.0, max(0.0 if j == "gripper" else -100.0, v))


def wheel_rates(vx, vy, wz):
    """Turning rate (rad/s) of each wheel joint for a robot velocity (forward, left, turn left)."""
    v = np.array([-vy, vx])        # robot axes -> model axes
    out = {}
    for name, (p, axis) in WHEELS.items():
        r = np.array(p) - CENTRE
        tangent = np.array([-axis[1], axis[0]])
        out[name] = -float((v + wz * np.array([-r[1], r[0]])) @ tangent) / WHEEL_R
    return out
