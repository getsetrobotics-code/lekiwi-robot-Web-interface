"""Safety rules of control.py. Run: python tests/test_control.py"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from control import JOINTS, Control
L = {"xy": 0.3, "theta": 90, "arm_units_per_s": 40, "arm_max_lead": 25}
M = {j: 10.0 for j in JOINTS}


def run(c, meas, t, n, dt=0.04, keep=None):
    a = None
    for _ in range(n):
        t += dt
        if keep: c.set_drive(*keep, t)
        a = c.step(meas, t, dt)
    return a, t


c = Control(L); c.set_drive(1, 0, 0, 0); c.set_joint("gripper", 90)
assert c.step(M, 0, .04) is None, "nothing is sent before enabling"
assert not c.enable({}, 0) and c.enable(M, 0)
a, t = run(c, M, 0, 1, keep=(0, 0, 0)); assert all(a[f"arm_{j}.pos"] == 10 for j in JOINTS), "enabling does not move the arm"
a, t = run(c, M, t, 50, keep=(9, -9, 999)); assert (a["x.vel"], a["y.vel"], a["theta.vel"]) == (.3, -.3, 90), a
a, t = run(c, M, t, 1, keep=(-.1, 0, 0)); assert a["x.vel"] == 0, "reversing passes through zero"
a, t = run(c, M, t, 9, keep=(.1, 0, 0)); a, t = run(c, M, t, 9); assert a["x.vel"] == 0 and c.armed, "silence stops the wheels"
a, t = run(c, M, t, 50); assert not c.armed and a is None, "long silence disarms"
c.enable(M, t); c.set_joint("elbow_flex", 100)
a, t = run(c, M, t, 5, keep=(0, 0, 0)); assert abs(a["arm_elbow_flex.pos"] - 18) < .01, "arm speed is limited"
a, t = run(c, M, t, 100, keep=(0, 0, 0)); assert a["arm_elbow_flex.pos"] <= 35, "a blocked joint is not pushed further"
c.set_joint("elbow_flex", 0); b, t = run(c, M, t, 5, keep=(0, 0, 0)); assert b["arm_elbow_flex.pos"] < a["arm_elbow_flex.pos"]
c.stop(); a, t = run(c, M, t, 1); assert a["x.vel"] == 0 and a["arm_elbow_flex.pos"] == b["arm_elbow_flex.pos"], "stop holds the arm"
a, t = run(c, M, t, 10); assert a is None
c.enable(M, t); c.set_drive(float("nan"), 0, 0, t); c.set_joint("gripper", float("nan")); c.set_joint("nope", 1); c.set_joint("gripper", -50)
assert c.drive[0] == 0 and c.target["gripper"] == 0
print("control: all checks passed")
