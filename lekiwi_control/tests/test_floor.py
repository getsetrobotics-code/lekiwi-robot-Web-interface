"""FloorFit must recover true distances from depth that is wrong the way the network is."""
import pathlib, sys
sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import numpy as np
from perception import FloorFit
from navigation import scan_from_depth, Scan
from sim import Room, K, MOUNT
from vslam import camera_mount
room = Room(); R, t = camera_mount(MOUNT); k4 = K.copy(); k4[:2] /= 4
worst = 0
for pose in [(0, 0, 0), (0, 0, 1.2), (0.7, -1.05, 0), (-1, -1.5, 1.57), (2.3, 0, 0), (2.5, .5, .4), (.5, .7, 1.4)]:
    _, d = room.render(np.array(pose, float), True)
    for a, b in ((2.6, -.2), (1.0, 0.0), (3.5, .3)):
        wrong = 1 / np.maximum((1 / d - b) / a, .02) * (1 + np.random.default_rng(1).normal(0, .02, d.shape))
        f = FloorFit(); ok = f.update(wrong, k4, R, t, 1.0)
        if not ok: print(pose, a, "floor not found (robot would wait)"); continue
        true, got = (Scan(*scan_from_depth(x, k4, R, t), None, 0).ahead() for x in (d, f.apply(wrong)))
        worst = max(worst, abs(got - true) / true if true < 2.5 else 0)
        print(pose, a, b, "fit", f.ab.round(2), "clear ahead true %.2f got %.2f" % (true, got))
from perception import Ranger
r = Ranger.__new__(Ranger); r.slam = type("S", (), {"K": K})()
for tilt in (-4, 0, 7):   # the distance check must find the tilt
    room.R, _ = camera_mount({**MOUNT, "pitch_deg": tilt}); u, v = np.meshgrid(np.arange(640), np.arange(480))
    room.rays = np.stack([(u - 320) / 457.0, (v - 240) / 457.0, np.ones_like(u)], -1).reshape(-1, 3) @ room.R.T
    _, d = room.render(np.array((0.6, -1.05, 0.)), True); r.last_raw = 1 / ((1 / d + .2) / 2.6)
    p, got = r.distance_check(MOUNT, .15, .5); print("tilt", tilt, "found", p, "reads %.2f of 0.50" % got); assert abs(p - tilt) <= 1.5
assert worst < .12, worst; print("floor fit: passed, worst error %.0f%%" % (worst * 100))
