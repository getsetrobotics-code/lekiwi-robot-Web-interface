"""Automatic calibration on simulated cameras with other lenses. Slippery floor, wheels over-read turns by 20%. usage: test_selfcal.py [case]"""
import math, pathlib, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import cv2, numpy as np
from sim import Room, MOUNT
from selfcal import Failed, closes, features, moving, solve_lens, solve_mount
from autopilot import MAX_TURNS, STEPS, TURN
from vslam import camera_mount, compose
u, v = np.meshgrid(np.arange(640.), np.arange(480.)); px = np.stack([u, v], -1).reshape(-1, 1, 2)
G = np.array([[457., 0, 320], [0, 457, 240], [0, 0, 1]])
CASES = [(457, 0, .07, -7.5, 1), (520, -.12, .07, -6, 1), (400, -.2, .12, 3, 1), (560, .05, .07, -8, .2), (480, -.1, .15, 0, .5), (520, -.1, .07, -7, 1, .92), (360, .06, .07, -11.5, 1, 1.25), (520, -.1, .07, -7, 1, 1.05, -1.04)]   # the last one: forward and back swapped, must be refused
def shots(f, k1, H, pitch, dim, turn=1.2, fwd=1.04, seed=0, near=False):
    rng = np.random.default_rng(seed); r = Room(); r.cube = (.5, .02)
    K = np.array([[f, 0, 323.], [0, f, 236], [0, 0, 1]]); D = np.array([k1, 0, 0, 0, 0.])
    r.R, r.t = camera_mount({**MOUNT, "height_m": H, "pitch_deg": pitch, "yaw_deg": 1.5, "roll_deg": .5})
    r.rays = np.c_[cv2.undistortPoints(px, K, D, None, None, None)[:, 0], np.ones(640 * 480)] @ r.R.T
    def draw(q):
        img = r.render(q); n = np.random.default_rng(int(abs(q.sum()) * 1e6)).normal(0, 2, img.shape)
        return np.clip(cv2.GaussianBlur(img, (3, 3), 0) * dim + n, 0, 255).astype(np.uint8)
    p, o, S = np.zeros(3), np.zeros(3), []
    for s in STEPS:              # every move covers another share of what the wheels say
        if s:
            m = np.array([*s, 0.]); p = compose(p, m * rng.uniform(.75, 1.05) + [0, 0, rng.normal(0, .02)]); o = compose(o, m * [fwd, 1.04, 0])
        S.append((draw(p), o.copy()))
    if near: return S, K, D
    first = features(cv2.cvtColor(S[-1][0], 6))
    for k in range(MAX_TURNS):   # turns until the first view is back, drifting sideways
        p = compose(p, [*rng.normal(0, .01, 2), math.radians(TURN / turn) + rng.normal(0, .015)]); o = o + [0, 0, math.radians(TURN)]
        S.append((draw(p), o.copy())); f = features(cv2.cvtColor(S[-1][0], 6))
        if not k: first = moving(first, f)
        elif k * TURN > 200 and closes(first, f, 640): return S, K, D
    raise SystemExit("never closed the circle")
if sys.argv[1:2] == ["noise"]:       # height and tilt only, with other wheel errors each time
    out = []
    for seed in range(int(sys.argv[2]), int(sys.argv[3])):
        S, K, D = shots(520, -.1, .07, -7, .6, seed=seed, near=True)
        try: m, j = solve_mount([s[0] for s in S], [s[1] for s in S], K, D, {**MOUNT, "height_m": .072}, ["red"], -7, .5); out.append(m["height_m"] / .07 - 1); print(seed, f"height {out[-1]:+.1%}", "cube", j["cube"], j["size_cm"], "cm", flush=True)
        except Failed as x: print(seed, "refused", x, flush=True)
    assert len(out) >= len(range(int(sys.argv[2]), int(sys.argv[3]))) - 1 and np.abs(out).max() < .12; print("noise: passed"); sys.exit()
bad = 0
for c in (CASES if len(sys.argv) < 2 else [CASES[int(sys.argv[1])]]):
    S, K, D = shots(*c); t = time.time(); N = len(STEPS); ring = S[N - 1:]
    try:
        k, d, i = solve_lens([cv2.cvtColor(s[0], 6) for s in ring], [s[1][2] for s in ring], (640, 480), MOUNT["forward_m"], 457); t1 = time.time()
        L = np.stack(np.meshgrid(np.linspace(60, 580, 9), np.linspace(60, 420, 7)), -1).reshape(-1, 1, 2)
        e = np.abs(cv2.undistortPoints(L, K, D) - cv2.undistortPoints(L, k, d)); e = np.degrees(np.arctan(np.linalg.norm(e - np.median(e, 0), axis=2))).max()
        m, j = solve_mount([s[0] for s in S[:N]], [s[1] for s in S[:N]], k, d, {**MOUNT, "height_m": c[2] * 1.04}, ["red"], i["pitch"], i["roll"]); j.pop("found")
    except Failed as x: bad += c[-1] > 0 or len(c) < 7; print("refused", c, x); continue
    # what the robot uses: where on the floor is the thing in this pixel? (the wheels' 4% is not the camera's fault)
    Rt, tt = camera_mount({**MOUNT, "height_m": c[2], "pitch_deg": c[3], "yaw_deg": 1.5, "roll_deg": .5}); Re, te = camera_mount({**MOUNT, **m})
    err = {}
    for x in (.35, .5, .75, 1., 1.5):
        for y in (-.15, 0, .15):
            q = (np.array([x, y * x / .5, 0]) - tt) @ Rt; uv = cv2.projectPoints(q[None], np.zeros(3), np.zeros(3), K, D)[0].reshape(-1)
            if not (0 < uv[0] < 640 and 0 < uv[1] < 480): continue
            r = Re @ np.r_[cv2.undistortPoints(uv[None, None], k, d)[0, 0], 1]; g = te[:2] + r[:2] * te[2] / max(-r[2], 1e-6)
            err[x] = max(err.get(x, 0), float(np.hypot(*(g - [x, y * x / .5]))))
    ok = not (len(c) > 6 and c[-1] < 0) and abs(k[0, 0] / c[0] - 1) < .03 and all(e < .10 * x for x, e in err.items()); i = {"floor error cm": {x: round(e * 100, 1) for x, e in err.items()}, "cy": round(k[1, 2], 1), **i}
    bad += not ok; print("ok " if ok else "BAD", c, f"-> f {k[0,0]:.1f}", i, m, j, f"{t1-t:.0f} s + {time.time()-t1:.1f} s")
assert not bad; print("self calibration: passed")
