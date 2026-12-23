"""Dense map against the known simulated room, and how much better it is than the plain landmarks. Needs the graphics card."""
import math, os, pathlib, pickle, sys, time
sys.path[:0] = [str(pathlib.Path(__file__).parents[1]), str(pathlib.Path(__file__).parent)]
import cv2, numpy as np, torch
import dense, sim
from vslam import camera_mount

def surface_distance(P):
    """Distance from each point to the nearest real surface."""
    x0, x1, y0, y1 = sim.ROOM; x, y, z = P.T
    d = np.min([abs(x - x0), abs(x - x1), abs(y - y0), abs(y - y1), abs(z)], 0)
    for a, b, c, e, h in sim.BOXES:
        q = np.stack([np.abs(x - (a + b) / 2) - (b - a) / 2, np.abs(y - (c + e) / 2) - (e - c) / 2, np.abs(z - h / 2) - h / 2], 1)
        d = np.minimum(d, np.abs(np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)))
    return d

def covered(P, r=0.12):
    """Share of the room's walls below 1 m and box sides that have a point within 12 cm."""
    from scipy.spatial import cKDTree
    x0, x1, y0, y1 = sim.ROOM; s, zz = [], np.arange(.1, 1, .1)
    for z in zz:
        s += [(a, y, z) for a in (x0, x1) for y in np.arange(y0, y1, .1)] + [(x, b, z) for b in (y0, y1) for x in np.arange(x0, x1, .1)]
    return float((cKDTree(P).query(np.array(s))[0] < r).mean())

def drive(seed):
    """Drives round the room with drifting wheels and the real SLAM. Keyframes: true and estimated pose, picture, landmarks."""
    from multiprocessing.pool import ThreadPool
    from vslam import PlanarSlam, between, compose
    room, bot = sim.Room(), sim.Robot(seed); bot.pose[:] = (-.8, -.6, 0); room._look(0, 0, 0)
    plan, q = [(0, 0, .8)] * 40, np.array([-.8, -.6, .8 * 40 * .1])       # looks round, then visits these places
    for x, y in ((.2, .2), (1.4, .9), (2.1, .6), (2.2, -.5), (.7, -1.1), (-.6, -.9), (-.7, .9))[::-1 if seed % 2 else 1]:
        a = (math.atan2(y - q[1], x - q[0]) - q[2] + math.pi) % (2 * math.pi) - math.pi; n = max(1, round(abs(a) / .08)); plan += [(0, 0, a / n / .1)] * n
        d = math.hypot(x - q[0], y - q[1]); n = max(1, round(d / .025)); plan += [(d / n / .1, 0, 0)] * n; q[:] = x, y, q[2] + a
    odom, truth, odoms, dt = np.zeros(3), [], [], .2
    for v in plan:
        bot.vel = np.array(v, float) * .5; m = bot.step(dt) * dt; odom = compose(odom, [m[0], m[1], 0]) + [0, 0, m[2]]; truth.append(bot.pose.copy()); odoms.append(odom)
    T = np.array(truth); assert T[:, 0].min() > sim.ROOM[0] + .3 and T[:, 0].max() < sim.ROOM[1] - .3 and np.abs(T[:, 1]).max() < 1.7, 'the test drove into a wall'
    with ThreadPool(5) as pool: pics = pool.map(lambda p: room.render(p, True), truth, chunksize=8)
    slam, out, true = PlanarSlam(sim.K, np.zeros(5), sim.MOUNT), {}, {}
    for (img, d), o in zip(pics, odoms):
        n = len(slam.kfs); slam.process(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), o, lambda: d * 1.08)
        if len(slam.kfs) > n: out[len(slam.kfs) - 1] = cv2.resize(img, (dense.NW, dense.NH), interpolation=cv2.INTER_AREA); true[len(slam.kfs) - 1] = d
    ix = sorted(out); start = truth[0]
    at = np.array([k.pose[:2] for k in slam.kfs]); marks = [dense.landmarks(slam, slam.kfs[i], at) for i in ix]
    global LAST; LAST = slam
    return dict(true=[true[i] for i in ix], pics=[out[i] for i in ix], poses=[slam.kfs[i].pose for i in ix], marks=marks, tilt=slam.R_bc, start=start, sparse=slam.P[slam.alive & (slam.seen >= 3)],
                off=float(np.hypot(*(compose(start, slam.pose) - truth[-1])[:2])))

if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    f = pathlib.Path(os.environ.get("CACHE", "/tmp")) / f"dense_drive_{seed}.pkl"      # the drive does not depend on dense.py
    if not f.exists(): f.write_bytes(pickle.dumps(drive(seed)))
    g = pickle.loads(f.read_bytes()); t = camera_mount(sim.MOUNT)[1]; x, y, a = g["start"]; c, s = math.cos(a), math.sin(a)
    real = lambda P: P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [x, y, 0]          # map frame -> room
    pics, cams, marks = g["pics"], [dense.world(p, g["tilt"], t) for p in g["poses"]], g["marks"]
    dense.GAIN = dense.NEAR_GAIN = float(os.environ.get('GAIN', 1))          # the real camera's values do not fit the simulated one
    net, k = dense.Net(), dense.small_K(sim.K); D, V, C, M, ms, share, last = [], [], [], [], [], [], ()
    for i in range(len(pics)):
        b = time.time(); d, last = dense.view_depth(net, pics[i], cams[i], sim.K, None, last or None); ms.append((time.time() - b) * 1e3)
        D.append(d); V.append(cv2.resize(pics[i], (dense.W, dense.H))); C.append(cams[i]); M.append(marks[i])
    say = lambda n, P: print(f"  {n}: {len(P)} points, error median {np.median(surface_distance(P))*100:.1f} cm, 90% within {np.quantile(surface_distance(P),.9)*100:.1f} cm, over 15 cm off {np.mean(surface_distance(P)>.15)*100:.1f}%, walls covered {covered(P)*100:.0f}%")
    print(f"seed {seed}: {len(D)}/{len(pics)} views, SLAM {g['off']*100:.1f} cm off at the end, landmarks per view {np.median([len(m[1]) for m in M]):.0f}")
    say("old landmarks", real(g["sparse"]))
    for n, m in (("dense, floor only", None), ("dense", M)):
        b = time.time(); P, Q, info = dense.build(D, V, C, k, torch, m); sec = time.time() - b; say(n, real(P))
    e = surface_distance(real(P)); up = P[:, 2] > .05; print(f"  walls and boxes only: median {np.median(e[up])*100:.1f} cm, 90% within {np.quantile(e[up],.9)*100:.1f} cm")
    print(f"  views disagree {info['before']*100:.1f}% -> {info['after']*100:.1f}%, network {np.median(ms):.0f} ms per view, build {sec:.1f} s, GPU {torch.cuda.max_memory_allocated()>>20} MB")
    if os.environ.get("CACHE"): np.savez(os.environ["CACHE"] + "/simcloud.npz", P=real(P), Q=Q)
    ok = np.median(e[up]) < .15 and covered(real(P)) > .5;      # the network was tuned on the real camera, so this only finds big faults
    print("PASS" if ok else "FAIL"); sys.exit(not ok)
