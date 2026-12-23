"""YOLO, cube finding and depth. Everything here runs on the laptop."""
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from navigation import BINS, Scan, scan_from_depth
from vslam import camera_mount
from worker import Worker

HERE = Path(__file__).parent
COLOURS = {  # OpenCV hue ranges (0-180). Dim light turns yellow towards orange, so that border sits low.
    "red": [(0, 7), (170, 180)], "orange": [(8, 15)], "yellow": [(16, 35)], "green": [(38, 85)], "blue": [(92, 128)]}


def floor_point(u, v, K, R_bc, t_bc):
    """Where the pixel's ray meets the floor (x forward, y left), or None."""
    d = R_bc @ np.array([(u - K[0][0 + 2]) / K[0][0], (v - K[1][2]) / K[1][1], 1.0])
    if d[2] > -0.02:
        return None
    s = -t_bc[2] / d[2]
    return float(t_bc[0] + s * d[0]), float(t_bc[1] + s * d[1])


def _hsv(img):
    raw = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    # what counts as bright follows the picture, so a dark room does not hide the cube
    return raw, hsv, max(28, min(50, int(0.6 * np.median(hsv[..., 2]))))


def _in(hsv, colour, smin, vmin):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOURS[colour]:
        mask |= cv2.inRange(hsv, (lo, smin, vmin), (hi, 255, 255))
    return mask


def _boxy(c, bottom):
    a, (x, y, w, h) = cv2.contourArea(c), cv2.boundingRect(c)
    return a >= 90 and 0.55 < w / h < 1.45 and a / (w * h) >= 0.6 and a / cv2.contourArea(cv2.convexHull(c)) >= 0.85 and y + h < bottom


def blobs(img, colour, hsv=None):
    """Boxes of cube-shaped blobs of a colour, largest first, wherever they are."""
    raw, smooth, vmin = hsv or _hsv(img)
    H, W = img.shape[:2]
    found = []
    for smin in (130, 95, 65):          # bright light washes colours out
        mask = cv2.morphologyEx(_in(smooth, colour, smin, vmin), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if not _boxy(c, H - 1):
                continue
            x, y, w, h = cv2.boundingRect(c)
            mx, my = x + w / 2, y + h / 2
            if any(b[0] < mx < b[2] and b[1] < my < b[3] for b in found):
                continue
            # the true edge is where the colour has faded to half its strength
            x0, y0 = max(0, x - w // 2), max(0, y - h // 2)
            win = raw[y0:min(H, y + h + h // 2), x0:min(W, x + w + w // 2)]
            s = float(np.median(raw[y + h // 4:y + h - h // 4, x + w // 4:x + w - w // 4, 1]))
            # the hue of a mixed edge pixel is unsafe, so growing by one pixel from the sure part is allowed
            sure = cv2.dilate(_in(win, colour, max(40, int(0.75 * s)), vmin), np.ones((3, 3), np.uint8))
            m = sure & cv2.inRange(win, (0, max(35, int(0.5 * s)), int(0.6 * vmin)), (180, 255, 255))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            fine = [q for q in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                    if cv2.pointPolygonTest(q, (mx - x0, my - y0), False) >= 0 and _boxy(q, H - 1 - y0)]
            if fine:
                p, q, w, h = cv2.boundingRect(fine[0])
                x, y = x0 + p, y0 + q
            found.append((x, y, x + w, y + h))
    return sorted(found, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))


def find_cubes(img, K, R_bc, t_bc):
    """{colour: (box, (x, y))}: per colour the largest cube-like blob that stands on the floor."""
    hsv, out = _hsv(img), {}
    for colour in COLOURS:
        for x0, y0, x1, y1 in blobs(img, colour, hsv):
            p = floor_point((x0 + x1) / 2, y1, K, R_bc, t_bc)
            if p is None or not 0.1 < p[0] < 3:
                continue
            if 0.012 < (x1 - x0) * math.hypot(p[0] - t_bc[0], p[1]) / K[0][0] < 0.10:
                out[colour] = [x0, y0, x1, y1], p
                break
    return out


def find_cube(img, colour, K, R_bc, t_bc):
    return find_cubes(img, K, R_bc, t_bc).get(colour)


class FloorFit:
    """Corrects a depth network with the floor.

    Close to the ground the network gets shapes right but distances badly wrong. The camera's
    height says how far away each floor pixel must be, which fixes the relation
    1/true = a * 1/network + b for the whole picture.
    """

    def __init__(self):
        self.ab, self.t, self.rng = None, 0.0, np.random.default_rng(0)

    def update(self, d, K, R_bc, t_bc, now):
        h, w = d.shape
        v, u = np.mgrid[h // 2:h:2, 1:w:3]
        ray = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ R_bc.T
        y = (-ray[..., 2] / t_bc[2]).ravel()        # inverse distance if this pixel is floor
        x = 1 / np.maximum(d[v, u], 0.05).ravel()
        ok = y > 0.35
        x, y = x[ok], y[ok]
        if len(x) < 200:
            return False
        i, j = self.rng.integers(0, len(x), (2, 400))
        dx = x[i] - x[j]
        good = np.abs(dx) > 0.05
        a = (y[i] - y[j])[good] / dx[good]
        b = y[i][good] - a * x[i][good]
        keep = (a > 0.4) & (a < 8) & (np.abs(b) < 2.5)
        a, b = a[keep], b[keep]
        if not len(a):
            return False
        near = np.abs(a[:, None] * x + b[:, None] - y) < 0.05 * y + 0.03
        n = near.sum(1)
        k = int(n.argmax())
        m = near[k]
        if m.mean() < 0.2 or np.ptp(np.percentile(y[m], [5, 95])) < 0.5:
            return False
        a, b = np.polyfit(x[m], y[m], 1)
        if not (0.4 < a < 8 and abs(b) < 2.5):
            return False
        new = np.array([a, b])
        self.ab = new if self.ab is None or now - self.t > 3 else self.ab + 0.4 * (new - self.ab)
        self.t = now
        return True

    def apply(self, d):
        return 1 / np.maximum(self.ab[0] / np.maximum(d, 0.05) + self.ab[1], 0.2)   # at most 5 m


class Detector(Worker):
    def __init__(self, link, cfg):
        super().__init__(link)
        self.cfg, self.found, self.device, self.conf = cfg, {}, "", cfg["confidence"]
        self.t = 0.0

    def setup(self):
        import torch
        from ultralytics import YOLO
        self.device = "cpu"
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1.5e9:
            self.device = "cuda:0"
        self.model = YOLO(str(HERE / self.cfg["weights"]))
        self.model.predict(np.zeros((480, 640, 3), np.uint8), device=self.device, verbose=False)

    def idle(self):
        self.found = {}

    def work(self, frames, odom):
        out = {}
        for cam, img in frames.items():
            r = self.model.predict(img, conf=self.conf, imgsz=self.cfg["imgsz"], device=self.device, verbose=False)[0]
            out[cam] = [{"label": r.names[int(b.cls)], "conf": round(float(b.conf), 2),
                         "box": [int(v) for v in b.xyxy[0].tolist()]} for b in r.boxes]
        self.found, self.t = out, time.monotonic()


class Ranger(Worker):
    """Depth picture -> obstacle scan, distance to people, and the cube's place on the floor."""

    def __init__(self, link, detector, sim=False):
        super().__init__(link)
        self.det, self.sim = detector, sim
        self.slam, self.colour, self.scale, self.ready, self.floor_ok = None, "red", 1.0, False, False
        self.last_raw = None
        self.scan, self.people, self.people_t = None, [], 0.0
        self.cube, self.cube_box, self.cube_t, self.cubes = None, None, 0.0, {}
        self.floor, self.floor_lock = FloorFit(), threading.Lock()

    def setup(self):
        if self.sim:
            return
        import torch
        from transformers import AutoModelForDepthEstimation
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1e9 else "cpu"
        name = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
        try:
            m = AutoModelForDepthEstimation.from_pretrained(name, local_files_only=True)
        except OSError:
            m = AutoModelForDepthEstimation.from_pretrained(name)
        self.model = (m.half() if self.dev == "cuda" else m).to(self.dev).eval()

    def depth(self, img):
        if self.sim:
            return None if self.link.sim_depth is None else 1 / ((1 / self.link.sim_depth + 0.2) / 2.6)  # wrong like the network
        t = self.torch
        x = cv2.cvtColor(cv2.resize(img, (490, 364), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (x / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = t.from_numpy(x.transpose(2, 0, 1)[None]).to(self.dev, t.float16 if self.dev == "cuda" else t.float32)
        with t.inference_mode():
            d = self.model(x).predicted_depth[0].float().cpu().numpy()
        return cv2.resize(d, (160, 120), interpolation=cv2.INTER_AREA)

    def distance_check(self, mount, height, distance):
        """Find the camera tilt that makes an object read at its measured distance from the lens.

        Returns (pitch in degrees, reading in metres) or None."""
        d = self.last_raw
        if d is None:
            return None
        k4, best = self.slam.K.copy(), None
        k4[:2] /= 4
        want = distance + mount["forward_m"]
        for pitch in np.arange(-15, 30.1, 0.5):
            R, t = camera_mount({**mount, "height_m": height, "pitch_deg": float(pitch)})
            f = FloorFit()
            if not f.update(d, k4, R, t, 0.0):
                continue
            got = Scan(*scan_from_depth(f.apply(d), k4, R, t), None, 0).ahead(0.10)
            if best is None or abs(got - want) < abs(best[1] - want):
                best = (float(pitch), got)
        return best and (best[0], best[1] - mount["forward_m"])

    def floor_depth(self, img):
        """Depth in metres, or None while the floor has not been seen for a while."""
        d, s, now = self.depth(img), self.slam, time.monotonic()
        if d is None:
            return None
        self.last_raw = d
        k4 = s.K.copy()
        k4[:2] /= 4
        with self.floor_lock:
            self.floor.update(d, k4, s.R_bc, s.t_bc, now)
            self.floor_ok = self.floor.ab is not None and now - self.floor.t < 8
            return self.floor.apply(d) if self.floor_ok else None

    def raw_depth(self, img):
        return self.floor_depth(img) if self.ready else None

    def work(self, frames, odom):
        self.ready = True
        img, s, now = frames.get("front"), self.slam, time.monotonic()
        if img is None or s is None:
            return
        K, R, t = s.K, s.R_bc.copy(), s.t_bc
        self.cubes = find_cubes(img, K, s.R_cfg, t)      # the calibrated tilt: VSLAM's own estimate wanders by 2 degrees, which is 4 cm here
        c = self.cubes.get(self.colour)
        if c:
            self.cube_box, self.cube, self.cube_t = c[0], c[1], now
        d = self.floor_depth(img)
        if d is None:
            return   # no new scan: the autopilot does not drive forward without one
        self.scale = s.depth_scale
        d = d * self.scale
        k4 = K.copy()
        k4[:2] /= 4
        obstacle, free = scan_from_depth(d, k4, R, t)
        skip, people = np.zeros(len(BINS), bool), []
        for p in self.det.found.get("front", []):
            if p["label"] != "person":
                continue
            x0, y0, x1, y1 = p["box"]
            left, mid, right = (math.atan2(K[0, 2] - u, K[0, 0]) for u in (x0, (x0 + x1) / 2, x1))
            skip |= (BINS < left + 0.05) & (BINS > right - 0.05)
            mx, my = (x1 - x0) // 4, (y1 - y0) // 6
            part = d[(y0 + my) // 4:max((y1 - my) // 4, (y0 + my) // 4 + 1), (x0 + mx) // 4:max((x1 - mx) // 4, (x0 + mx) // 4 + 1)]
            if part.size and y1 - y0 > 60:
                people.append((mid, float(np.percentile(part, 35)) + t[0]))
        self.scan = Scan(obstacle, free, odom, now, skip, self.scale)
        self.people, self.people_t = people, self.det.t
