"""Lens measurement: draws the page's board as seen through a known lens, and must recover that lens."""
import pathlib, sys, tempfile, json
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import cv2, numpy as np
from lens import Lens, COLS, ROWS
K = np.array([[520., 0, 331], [0, 518, 228], [0, 0, 1]]); D = np.array([-.28, .07, .001, -.001, 0]); rng = np.random.default_rng(0)
q = 60; board = np.full((q * 9, q * 12), 255, np.uint8)
for y in range(7):
    for x in range(10):
        if (x + y) % 2 == 0: board[(y + 1) * q:(y + 2) * q, (x + 1) * q:(x + 2) * q] = 0
u, v = np.meshgrid(np.arange(640.), np.arange(480.)); rays = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, D)[:, 0]
rays = np.c_[rays, np.ones(len(rays))]
def view():
    R = cv2.Rodrigues(np.radians(rng.uniform(-32, 32, 3) * [1, 1, .4]))[0]; z = rng.uniform(.25, .6); s = .3 / 12   # 25 mm squares
    c = np.array([rng.uniform(-.28, .28) * z, rng.uniform(-.2, .2) * z, z]); n = R[:, 2]; X = rays * (c @ n / (rays @ n))[:, None]; p = (X - c) @ R
    m = ((p[:, :2] / s + [6, 4.5]) * q).reshape(480, 640, 2).astype(np.float32)
    im = cv2.remap(board, m[..., 0], m[..., 1], cv2.INTER_AREA, borderValue=45).astype(float) * .8
    return np.clip(cv2.GaussianBlur(im, (3, 3), 0) + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
class M: new_lens = None
d = pathlib.Path(tempfile.mkdtemp()); l = Lens(None, M, d); l.start_shots(); n = 0
while l.on and n < 200:
    f = {"front": cv2.cvtColor(view(), 8)}; n += 1; l.work(f, None); l.work(f, None)
print(n, "views:", l.text); assert l.done and M.new_lens
k, dist = M.new_lens; pts = np.stack(np.meshgrid(np.linspace(40, 600, 8), np.linspace(40, 440, 6)), -1).reshape(-1, 1, 2)
e = np.abs(cv2.undistortPoints(pts, K, D) - cv2.undistortPoints(pts, k, dist)).max() * 520
print("focal %.1f (true 520), worst error anywhere %.2f px" % (k[0, 0], e)); assert abs(k[0, 0] / 520 - 1) < .01 and e < 4
print("lens: passed")
