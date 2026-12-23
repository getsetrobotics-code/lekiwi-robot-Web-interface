"""Drive loops round the simulated room and compare VSLAM and raw odometry with the truth."""
import hashlib, math, os, pathlib, sys, tempfile, time
from multiprocessing.pool import ThreadPool
sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import cv2, numpy as np
from sim import K, MOUNT, Robot, Room
from vslam import PlanarSlam, compose, wrap
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
mode = sys.argv[2] if len(sys.argv) > 2 else "circle"
mount = dict(MOUNT, pitch_deg=float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "nodepth" else 0.0)
FOCAL, DIM = float(os.environ.get("FOCAL", 1)), float(os.environ.get("DIM", 1))   # wrong lens guess; dark room with camera noise
K = np.array(K, float) * [[FOCAL, 1, 1], [1, FOCAL, 1], [1, 1, 1]]
room, bot, slam = Room(), Robot(seed), PlanarSlam(K, np.zeros(5), mount)
if mode == "circle":
    plan = [(0.2, 0, 0.35)] * int(2 * 2 * math.pi / 0.35 / 0.1)  # two laps
elif mode == "spin":  # turn on the spot near a corner, then drive off, as when exploring
    bot.pose[:] = (-1.0, -1.5, 1.57)
    plan = [(0, 0, .52)] * 121 + [(.2, 0, 0)] * 60 + [(0, 0, -.52)] * 30 + [(.2, 0, 0)] * 70
elif mode == "tour":  # long drive round the furniture with many turns on the spot
    bot.pose[:] = (-1.0, -1.5, 1.57)
    plan, q = [(0, 0, .9)] * 70, bot.pose.copy()
    way = [(-1, 1.3), (0, .6), (.1, 1.5), (1.4, 1.5), (2.5, 1.4), (2.5, -.3), (2.4, -1.5), (.8, -1.5), (.6, -.4), (2.0, .3), (-.9, .2), (-1, -1.4), (.5, -1.5), (.6, 0)]
    for x, y in way[::-1] if seed % 2 else way:
        a = wrap(math.atan2(y - q[1], x - q[0]) - q[2]); n = max(1, round(abs(a) / .09))
        plan += [(0, 0, a / n / .1)] * n
        d = math.hypot(x - q[0], y - q[1]); n = max(1, round(d / .05))
        plan += [(d / n / .1, 0, 0)] * n
        q[:] = (x, y, q[2] + a)
elif mode == "short":  # small back-and-forth moves, as in a first manual drive
    W, X, A, D, Z = (.1, 0, 0), (0, 0, -.52), (0, .1, 0), (0, -.1, 0), (0, 0, .52)
    plan = [W] * 30 + [Z] * 15 + [X] * 15 + [A] * 25 + [D] * 40 + [W] * 20 + [A] * 30
else:
    seg = [(0.2, 0, 0)] * 45 + [(0, 0, 0.6)] * 26
    plan = seg * 6
dt = 0.1
odom, truth, odoms = np.zeros(3), [], []
for v in plan:
    bot.vel = np.array(v, float)
    m = bot.step(dt) * dt
    odom = compose(odom, [m[0], m[1], 0]) + [0, 0, m[2]]
    truth.append(bot.pose.copy()); odoms.append(odom)


def grey(pose):
    img, d = room.render(pose, True)
    # imperfect depth, as from a network: 12% too far, plus smooth 8% errors that change every frame
    noise = cv2.resize(np.random.default_rng(int(abs(pose[2]) * 1e6) % 2**32).normal(0, .08, (4, 5)), (160, 120), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), d * (1.12 + noise)


room._look(0, 0, 0)
cache = pathlib.Path(tempfile.gettempdir()) / f"lekiwi_sim_{mode}_{seed}_{hashlib.md5((pathlib.Path(__file__).parent / 'sim.py').read_bytes() + repr(plan).encode()).hexdigest()[:8]}.npz"
if cache.exists():
    c = np.load(cache); frames = list(zip(c["g"], c["d"]))
else:
    with ThreadPool(5) as pool:
        frames = pool.map(grey, truth, chunksize=8)
    np.savez(cache, g=np.array([f[0] for f in frames]), d=np.array([f[1] for f in frames], np.float32))
cv2.setNumThreads(4)
err_s, err_o, ms, st = [], [], [], {}
start = truth[0].copy()
from vslam import between
truth, odoms = [between(start, t) for t in truth], [between(odoms[0], o) for o in odoms]
use_depth = "nodepth" not in sys.argv
dark = np.random.default_rng(1)
for (g, dep), od, tr in zip(frames, odoms, truth):
    if DIM < 1: g = np.clip(g * DIM + dark.normal(0, 2.0, g.shape), 0, 255).astype(np.uint8)
    t = time.time(); p = slam.process(g, od, (lambda: dep) if use_depth else None); ms.append((time.time() - t) * 1e3)
    if mode == "tour":
        e = [math.hypot(*(p - tr)[:2]) * 100, math.degrees(wrap(p[2] - tr[2]))]
        if len(slam.loops) != st.get("_l", 0) or abs(e[1] - st.get("_y", 0)) > 2:
            print(f"  frame {len(err_s)} loops {len(slam.loops)} {slam.loops[-1][:2] if slam.loops else ''} error {e[0]:.0f} cm {e[1]:.1f} deg {slam.status} inliers {slam.inliers} kf {len(slam.kfs)}")
        st["_l"], st["_y"] = len(slam.loops), e[1]
    st[slam.status] = st.get(slam.status, 0) + 1
    err_s.append([*(p - tr)[:2], wrap(p[2] - tr[2])]); err_o.append([*(od - tr)[:2], wrap(od[2] - tr[2])])
E, T = np.array(err_s) + truth, np.array(truth)
q = T[:, :2] - T[0, :2]
print(f"  scale {np.sum(E[:, :2] * T[:, :2]) / np.sum(T[:, :2] ** 2):.3f} (wheels {np.sum(np.array(odoms)[:, :2] * T[:, :2]) / np.sum(T[:, :2] ** 2):.3f})", end=" ")
s, o = np.array(err_s), np.array(err_o)
f = lambda e: f"rms {np.sqrt((e[:, :2]**2).sum(1).mean())*100:.1f} cm, end {np.hypot(*e[-1, :2])*100:.1f} cm / {abs(math.degrees(e[-1, 2])):.1f} deg"
print(f"{mode} seed {seed} pitch {mount['pitch_deg']}: {len(plan)} frames, {slam.travelled:.1f} m | VSLAM {f(s)} | wheels only {f(o)} | "
      f"kf {len(slam.kfs)} pts {slam.alive.sum()} loops {len(slam.loops)} depth scale {slam.depth_scale:.3f} (true 0.893, {len(slam.ratios)}) tilt {slam.tilt()[0]:.2f}/{slam.tilt()[1]:.2f} | ms mean {np.mean(ms):.0f} p95 {np.percentile(ms,95):.0f} max {max(ms):.0f} | {st}")
