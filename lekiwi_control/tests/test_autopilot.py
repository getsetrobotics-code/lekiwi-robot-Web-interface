"""Decisions of the autopilot that need no simulator."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np
from autopilot import Autopilot, World
from control import JOINTS
from navigation import BINS, Grid, Scan


def scan(dist, t): return Scan(np.full(len(BINS), dist), np.full(len(BINS), dist), np.zeros(3), t)
g = Grid(np.array([[0., 0, a] for a in np.arange(0, 6.3, .5)]), [scan(2.0, 0)] * 13)
P = np.zeros(3)
a = Autopilot(); a.start("goto", World(0, P, 0, g), (1.2, 0.0))
assert a.step(World(.1, P, 0, g, scan(3, .1)))[0] > .1, "drives when clear"
assert a.step(World(.2, P, 0, g, scan(.37, .2)))[0] == 0, "stops at an obstacle"
assert a.step(World(.3, P, 0, g, None))[0] == 0 and a.step(World(2, P, 0, g, scan(3, 1)))[0] == 0, "stops without a fresh scan"
t = 3
while a.mode and t < 60: t += .1; a.step(World(t, P, 0, g, scan(.37, t)))
assert not a.mode and t < 20, t; print("gives up after", round(t - 3), "s:", a.text)
a.start("goto", World(0, P, 0, g), (1.2, 0.0)); a.step(World(.1, P, 0, g, scan(3, .1), blind=2)); assert not a.mode; print(a.text)
a.start("follow", World(0, P, 0)); v = a.step(World(.1, P, 0, None, scan(3, .1), [(0.0, 2.0)], .1)); assert v[0] > .2
assert a.step(World(.2, P, 0, None, scan(3, .2), [(0.0, .9)], .2)) == (0, 0, 0), "keeps its distance"
assert a.step(World(.3, P, 0, None, scan(3, .3), [(0.4, 2.0)], .3))[2] > 0, "turns left for a person on the left"
assert a.step(World(1.0, P, 0, None, scan(3, 1.0), [(0.0, 3.0)], .3)) == (0, 0, 0), "old sightings are ignored"
assert a.start("pick", World(0, P, 0)) and a.mode == "follow", "picking needs teaching"
a.taught = {k: dict.fromkeys(JOINTS, 0.0) for k in ("ready", "above", "grasp")} | {"cube": [.4, 0]}; pose = dict.fromkeys(JOINTS, 0.0)
a.start("pick", World(0, P, 0)); a.stage = "approach"; W = lambda t, c, ct: World(t, P, 0, None, scan(3, t), cube=c, cube_t=ct, arm=pose, setpoint=pose)
a.step(W(1, (.41, .03), 1)); assert a.step(W(2, (.41, .03), 1))[0] < 0, "backs up when a near cube leaves the picture"
a.step(W(5, (.41, .03), 1)); assert a.stage == "search", "but not for long"
a.stage = "approach"; a.step(W(6, (1.5, 0), 6)); assert a.step(W(7, (1.5, 0), 6)) == (0, 0, 0), "waits for a far cube"
print("autopilot: all checks passed")

# collecting samples: needs the cube in view, and waits while someone is close
from autopilot import Autopilot as _A, World as _W
_arm = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}
_a = _A(); _a.taught = {"ready": _arm, "above": _arm, "grasp": _arm | {"gripper": 50.0}, "cube": [.4, 0.0]}
_w = lambda t, **k: _W(t, np.zeros(3), wheels=np.zeros(3), arm=_arm | {"gripper": 50.0}, setpoint=_arm | {"gripper": 50.0}, **k)
assert "does not see the cube" in _a.start("sample", _w(10)) and not _a.mode
assert _a.start("sample", _w(10, cube=(.6, 0), cube_t=10)) is None
for _t in np.arange(10, 30, .1): assert _a.step(_w(_t, cube=(.6, 0), cube_t=_t, people=[(0, .9)], people_t=_t)) == (0, 0, 0) and _a.stage == "start" and _a.arm_target == _arm | {"gripper": 50.0}
for _t in np.arange(30, 34, .1): _a.step(_w(_t, cube=(.6, 0), cube_t=_t))
assert _a.stage == "approach" and _a.events == ["begin"], (_a.stage, _a.events)
for _t in np.arange(34, 42, .1): _a.step(_w(_t))
assert not _a.mode and "out of view" in _a.text; print("sample: refuses without a cube, waits for people, stops when the cube is lost")
