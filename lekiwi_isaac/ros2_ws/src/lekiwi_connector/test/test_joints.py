"""The mapped LeKiwi model must take the same arm pose as the SO-101 model. Needs the two URDF files."""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lekiwi_connector.joints import ARM, STEPS, WHEELS, to_model, to_robot, wheel_rates  # noqa: E402

LK, SO = (os.path.expanduser(p) for p in ("~/LeKiwi_src/URDF/LeKiwi.urdf", "~/so101_pbvs/config/so101_kin.urdf"))


def rpy(r, p, y):
    c, s = np.cos, np.sin
    return (np.array([[c(y), -s(y), 0], [s(y), c(y), 0], [0, 0, 1]]) @ np.array([[c(p), 0, s(p)], [0, 1, 0], [-s(p), 0, c(p)]])
            @ np.array([[1, 0, 0], [0, c(r), -s(r)], [0, s(r), c(r)]]))


def turn(a, q):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def joints(path, q, prefix=""):
    """{joint: (position, axis)} in the base frame."""
    tree, f = {}, lambda e, k: np.array([float(v) for v in e.get(k, "0 0 0").split()])
    for j in ET.parse(path).getroot().findall("joint"):
        tree[j.find("child").get("link")] = j

    def frame(link):
        if link not in tree:
            return np.eye(3), np.zeros(3)
        j = tree[link]
        R, t = frame(j.find("parent").get("link"))
        o = j.find("origin")
        R, t = R @ rpy(*f(o, "rpy")), t + R @ f(o, "xyz")
        n = j.get("name").removeprefix(prefix)
        return (R @ turn(f(j.find("axis"), "xyz"), q[n]), t) if n in q else (R, t)
    out = {}
    for link, j in tree.items():
        n = j.get("name").removeprefix(prefix)
        if n in ARM:
            R, t = frame(link)
            out[n] = t, R @ f(j.find("axis"), "xyz")
    return out


rng, worst = np.random.default_rng(0), 0
M = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])       # LeKiwi.urdf axes -> x forward, y left
for _ in range(200):
    v = {j: rng.uniform(0 if j == "gripper" else -100, 100) for j in ARM}
    for j in ARM:
        assert abs(to_robot(j, to_model(j, v[j])) - v[j]) < 1e-6
    so = joints(SO, {j: np.radians(v[j] * STEPS[j] * 360 / 4095 / 200) for j in ARM if j != "gripper"})
    lk = joints(LK, {j: to_model(j, v[j]) for j in ARM if j != "gripper"}, "arm_")
    sign = {"shoulder_pan": 1}
    for j in ARM:
        a, b = so[j][1], sign.get(j, -1) * (M @ lk[j][1])
        worst = max(worst, np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    for a, b in (("shoulder_lift", "elbow_flex"), ("elbow_flex", "wrist_flex")):
        p, q = so[b][0] - so[a][0], M @ (lk[b][0] - lk[a][0])
        worst = max(worst, np.degrees(np.arccos(np.clip(p @ q / np.linalg.norm(p) / np.linalg.norm(q), -1, 1))))
print("largest difference in direction between the two models: %.1f deg" % worst)
assert worst < 5
f, l, t = wheel_rates(.1, 0, 0), wheel_rates(0, .1, 0), wheel_rates(0, 0, 1)
assert abs(f["base_back_wheel"]) < 1e-3 and f["base_left_wheel"] * f["base_right_wheel"] < 0        # forward: back wheel slides
assert abs(l["base_back_wheel"] + l["base_left_wheel"] + l["base_right_wheel"]) < .1 and len({np.sign(v) for v in t.values()}) == 1
print("joints: all checks passed")
