"""Simulated LeKiwi: same ZMQ protocol as lekiwi_host, with a rendered room and drifting odometry."""
import argparse, base64, json, math, time
import cv2, numpy as np

K = np.array([[457.0, 0, 320], [0, 457.0, 240], [0, 0, 1]])  # 70 degree horizontal view
MOUNT = {"forward_m": 0.10, "left_m": 0.0, "height_m": 0.15, "pitch_deg": 0.0}
ROOM, HEIGHT = (-1.5, 3.0, -2.0, 2.0), 2.2
BOXES = [(1.2, 1.7, -1.3, -0.8, 0.5), (0.4, 0.8, 1.1, 1.5, 0.7)]
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def texture(seed, w=1380, h=600):
    rng = np.random.default_rng(seed)
    t = np.full((h, w, 3), 130, np.float32)
    for n in (6, 25, 90):
        g = rng.uniform(-45, 45, (max(2, n * h // w), n, 3)).astype(np.float32)
        t += cv2.resize(g, (w, h), interpolation=cv2.INTER_NEAREST if n > 6 else cv2.INTER_CUBIC)
    t = np.clip(t, 0, 255).astype(np.uint8)
    for _ in range(120):
        p = tuple(int(v) for v in (rng.integers(0, w), rng.integers(0, h)))
        cv2.circle(t, p, int(rng.integers(3, 16)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return t


class Room:
    def __init__(self, picture=None, small=False):
        from vslam import camera_mount
        self.R, self.t = camera_mount(MOUNT)
        self.tex = [texture(i) for i in range(7)] + [np.full((600, 1380, 3), (30, 30, 200), np.uint8)]
        self.floor = texture(20, 1380, 1230)
        self.cube = None  # (x, y) of a 4 cm red cube
        if picture is not None:  # a photo on the wall straight ahead, for the detector
            h = 260 if small else 480; w = int(picture.shape[1] * h / picture.shape[0])      # small: whole people fit in the view up close
            x, y = (600 - w // 2, 330) if small else (420, 100)
            self.tex[1][y:y + h, x:x + w] = cv2.resize(picture, (w, h))
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        self.rays = np.stack([(u - 320) / 457.0, (v - 240) / 457.0, np.ones_like(u)], -1).reshape(-1, 3) @ self.R.T

    def render(self, pose, with_depth=False):
        c, s = math.cos(pose[2]), math.sin(pose[2])
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        d = (self.rays @ Rz.T).astype(np.float32)
        d[np.abs(d) < 1e-6] = 1e-6
        o = (Rz @ self.t + [pose[0], pose[1], 0]).astype(np.float32)
        x0, x1, y0, y1 = ROOM
        lo, hi = np.array([x0, y0, 0], np.float32), np.array([x1, y1, HEIGHT], np.float32)
        t = np.maximum((lo - o) / d, (hi - o) / d)
        ax = t.argmin(1); T = t[np.arange(len(t)), ax]
        tid = ax * 2 + (d[np.arange(len(d)), ax] > 0)
        boxes = [(b, 6) for b in BOXES]
        if self.cube:
            x, y = self.cube
            boxes.append(((x - .02, x + .02, y - .02, y + .02, .04), 7))
        for b, look in boxes:
            lo, hi = np.array([b[0], b[2], 0], np.float32), np.array([b[1], b[3], b[4]], np.float32)
            a, e = (lo - o) / d, (hi - o) / d
            near, far = np.minimum(a, e), np.maximum(a, e)
            tn, tf = near.max(1), far.min(1)
            hit = (tn < tf) & (tn > 0.02) & (tn < T)
            T = np.where(hit, tn, T); ax = np.where(hit, near.argmax(1), ax); tid = np.where(hit, look, tid)
        P = o + d * T[:, None]
        self.depth = depth = T.reshape(480, 640)[2::4, 2::4]  # rays have unit depth
        # horizontal and vertical texture coordinates, 300 px per metre
        a = np.where(ax == 0, -P[:, 1] + 2.0, P[:, 0] + 1.5)
        b = np.where(ax == 2, P[:, 1] + 2.0, 2.0 - P[:, 2])
        ui, vi = (a * 300).astype(int) % 1380, (b * 300).astype(int) % 600
        img = self._look(tid, vi, ui)
        f = tid == 4       # the floor does not repeat
        img[f] = self.floor[((P[f, 1] + 2.05) * 300).astype(int).clip(0, 1229), ((P[f, 0] + 1.55) * 300).astype(int).clip(0, 1379)]
        img = cv2.GaussianBlur(img.reshape(480, 640, 3), (3, 3), 0)
        return (img, depth) if with_depth else img

    def _look(self, tid, v, u):
        if not hasattr(self, "stack"):
            self.stack = np.stack(self.tex)
        return self.stack[tid, v, u]


class Robot:
    def __init__(self, seed=0, odom_scale=1.04, yaw_scale=1.05, slippery=False):
        self.slippery, self.grip, self.push = slippery, 1.0, np.zeros(2)
        self.pose, self.vel, self.rng = np.zeros(3), np.zeros(3), np.random.default_rng(seed)
        self.scale, self.yaw_scale = odom_scale, yaw_scale

    def step(self, dt):
        """Moves the robot, returns the (imperfect) measured body velocity."""
        x, y, w = self.vel
        if self.slippery:       # like the real floor: each move covers another share, and turning drifts sideways
            if not np.abs(self.vel).max():
                self.grip = self.rng.uniform(0.75, 1.05); self.push = self.rng.normal(0, 0.03, 2)
            x, y = x * self.grip + self.push[0] * abs(w), y * self.grip + self.push[1] * abs(w)
        th = self.pose[2] + w * dt / 2
        self.pose += [(math.cos(th) * x - math.sin(th) * y) * dt, (math.sin(th) * x + math.cos(th) * y) * dt, w * dt]
        n = self.rng.normal(0, 1, 3) * [0.01, 0.01, 0.02] * (np.abs(self.vel).max() > 0)
        return self.vel * [self.scale, self.scale, self.yaw_scale] + n


def main():
    import zmq
    ap = argparse.ArgumentParser()
    ap.add_argument("--picture"); ap.add_argument("--height", type=float, default=0.15); ap.add_argument("--pitch", type=float, default=0.0); ap.add_argument("--forward", type=float, default=MOUNT["forward_m"]); ap.add_argument("--small", action="store_true"); ap.add_argument("--slippery", action="store_true"); ap.add_argument("--reverse", action="store_true"); ap.add_argument("--cube", type=float, nargs=2); ap.add_argument("--start", type=float, nargs=3, default=[0, 0, 0]); ap.add_argument("--cmd", type=int, default=5555); ap.add_argument("--obs", type=int, default=5556)
    a = ap.parse_args(); MOUNT.update(forward_m=a.forward, height_m=a.height, pitch_deg=a.pitch)
    room, bot = Room(cv2.imread(a.picture) if a.picture else None, a.small), Robot(yaw_scale=1.22 if a.slippery else 1.05, slippery=a.slippery)
    room.cube = a.cube and tuple(a.cube); bot.pose[:] = a.start; held, near = False, 9.0
    ctx = zmq.Context()
    rx, tx = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
    for s, p in ((rx, a.cmd), (tx, a.obs)):
        s.setsockopt(zmq.CONFLATE, 1); s.bind(f"tcp://127.0.0.1:{p}")
    arm = dict(zip(ARM, [5.0, -100.0, 100.0, 78.0, 6.0, 5.0])); goal = dict(arm)
    last, t_prev = time.time(), time.time()
    while True:
        t0 = time.time()
        try:
            m = json.loads(rx.recv_string(zmq.NOBLOCK)); last = t0
            bot.vel = np.array([-m["x.vel"] if a.reverse else m["x.vel"], m["y.vel"], math.radians(m["theta.vel"])])
            for j in ARM:
                goal[j] = m[f"arm_{j}.pos"]
        except zmq.Again:
            pass
        if t0 - last > 0.5:
            bot.vel[:] = 0
        for j in ARM:
            arm[j] += float(np.clip(goal[j] - arm[j], -6, 6))
        if room.cube and goal['gripper'] < 10 and abs(arm['shoulder_lift'] - 40) < 3:  # the taught grasp pose in the tests
            dx, dy = room.cube[0] - bot.pose[0], room.cube[1] - bot.pose[1]; c, s = math.cos(bot.pose[2]), math.sin(bot.pose[2])
            if math.hypot(c * dx + s * dy - 0.46, -s * dx + c * dy) < 0.025:
                held, room.cube = True, None
        if held and goal['gripper'] > 30 and abs(arm['shoulder_lift'] - 40) < 3:      # put down where it was grasped
            c, s = math.cos(bot.pose[2]), math.sin(bot.pose[2]); held, room.cube = False, (bot.pose[0] + .46 * c, bot.pose[1] + .46 * s)
        if held:
            arm['gripper'] = max(arm['gripper'], 18.0)
        v = bot.step(t0 - t_prev) * [-1 if a.reverse else 1, 1, 1]; t_prev = t0
        front = room.render(bot.pose)
        x0, x1, y0, y1 = ROOM; px, py = bot.pose[:2]
        near = min(near, px - x0, x1 - px, py - y0, y1 - py, *(math.hypot(max(b[0] - px, 0, px - b[1]), max(b[2] - py, 0, py - b[3])) for b in BOXES))
        wrist = np.full((640, 480, 3), 60, np.uint8); cv2.putText(wrist, "sim wrist", (120, 320), 0, 1.5, (255, 255, 255), 3)
        # The real host encodes RGB arrays as if they were BGR; do the same.
        enc = lambda i: base64.b64encode(cv2.imencode(".jpg", i[..., ::-1], [1, 90])[1]).decode()
        o = {f"arm_{j}.pos": p for j, p in arm.items()} | {"x.vel": v[0], "y.vel": v[1], "theta.vel": math.degrees(v[2]),
             "front": enc(front), "wrist": enc(wrist), "sim.truth": bot.pose.tolist(), "sim.near": near, "sim.held": held,
             "sim.depth": base64.b64encode(cv2.imencode(".png", (room.depth * 1000).astype(np.uint16))[1]).decode()}
        try:
            tx.send_string(json.dumps(o), zmq.NOBLOCK)
        except zmq.Again:
            pass
        time.sleep(max(0, 1 / 25 - (time.time() - t0)))


if __name__ == "__main__":
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
    main()
