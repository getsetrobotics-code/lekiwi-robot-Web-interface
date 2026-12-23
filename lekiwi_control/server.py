"""LeKiwi control page: cameras, driving, arm, YOLO, mapping and autonomous modes. See README.md."""
import argparse
import asyncio
import base64
import json
import logging
import math
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "true")
import cv2
import numpy as np
import zmq
from aiohttp import WSMsgType, web

from autopilot import STEPS, Autopilot, World
from control import JOINTS, Control
import dense
from dense import Cloud
from lens import Lens
from navigation import ROUTES, Grid
from perception import COLOURS, Detector, Ranger, blobs
from ros_port import RosPort
from selfcal import closes, features, moving
from vslam import PlanarSlam, between, compose
from samples import Recorder
from worker import Worker

HERE = Path(__file__).parent
CAMS = ("front", "wrist")
NEAR = len(STEPS)     # calibration pictures taken before the full turn
log = logging.getLogger("lekiwi")


class Link(threading.Thread):
    """The only owner of the robot connection: receives observations, sends commands."""

    def __init__(self, cfg):
        super().__init__(daemon=True)
        self.cfg, self.lock, self.new = cfg, threading.Condition(), 0
        self.control = Control(cfg["limits"])
        self.frames, self.arm, self.vel = {}, {}, [0.0] * 3
        self.turn_scale = self.move_scale = 1.0        # real motion per wheel motion, measured by the calibration
        self.odom, self.t_obs, self.hz, self.sim, self.sim_depth = np.zeros(3), 0.0, 0.0, None, None

    def alive(self):
        return time.monotonic() - self.t_obs < 0.5

    def run(self):
        ctx = zmq.Context()

        def connect():
            rx, tx = ctx.socket(zmq.PULL), ctx.socket(zmq.PUSH)
            for s, p in ((rx, "port_obs"), (tx, "port_cmd")):
                s.setsockopt(zmq.CONFLATE, 1)
                s.setsockopt(zmq.LINGER, 0)
                s.setsockopt(zmq.IMMEDIATE, 1)  # never queue commands for a host that is away
                s.connect(f"tcp://{self.cfg['robot_ip']}:{self.cfg[p]}")
            return rx, tx

        rx, tx = connect()
        t_conn = time.monotonic()
        t_cmd = time.monotonic()
        while True:
            if rx.poll(10):
                try:
                    self.observe(json.loads(rx.recv_string()))
                except Exception:
                    log.exception("bad observation")
            now = time.monotonic()
            if now - max(self.t_obs, t_conn) > 3:
                # a robot that lost power or network never closes its connection: start a new one
                rx.close()
                tx.close()
                rx, tx = connect()
                t_conn = now
            if now - t_cmd < 0.04:
                continue
            dt, t_cmd = min(now - t_cmd, 0.1), now
            with self.lock:
                if not self.alive():   # the host stops the wheels by itself after 0.5 s
                    self.control.vel = [0.0] * 3
                    if now - self.t_obs > 1.5:
                        self.control.stop()
                        self.control.stop_frames = 0
                    continue
                action = self.control.step(self.arm, now, dt)
            if action:
                try:
                    tx.send_string(json.dumps(action), zmq.NOBLOCK)
                except zmq.Again:
                    pass

    def observe(self, o):
        now = time.monotonic()
        frames = {}
        for c in CAMS:
            if o.get(c):
                img = cv2.imdecode(np.frombuffer(base64.b64decode(o[c]), np.uint8), cv2.IMREAD_COLOR)
                if img is not None:  # the host encodes RGB as if it were BGR
                    frames[c] = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        with self.lock:
            v = [float(o.get(k, 0)) for k in ("x.vel", "y.vel", "theta.vel")]
            dt = now - self.t_obs
            if 0 < dt < 0.5:
                w, k = math.radians(v[2]) * dt * self.turn_scale, dt * self.move_scale
                m = compose([0, 0, w / 2], [v[0] * k, v[1] * k, 0])
                self.odom = compose(self.odom, [m[0], m[1], w])
                self.hz = 0.9 * self.hz + 0.1 / dt
            self.vel, self.t_obs, self.frames = v, now, frames
            self.arm = {j: float(o[f"arm_{j}.pos"]) for j in JOINTS if f"arm_{j}.pos" in o}
            if "sim.truth" in o:
                self.sim = {k[4:]: o[k] for k in ("sim.truth", "sim.near", "sim.held")}
                self.sim_depth = cv2.imdecode(np.frombuffer(base64.b64decode(o["sim.depth"]), np.uint8), -1) / 1000
            self.new += 1
            self.lock.notify_all()

    def wait(self, seq):
        """Next observation after seq: (seq, frames, odom)."""
        with self.lock:
            while not self.lock.wait_for(lambda: self.new != seq, 1.0):
                pass
            return self.new, self.frames, self.odom.copy()


class Mapper(Worker):
    def __init__(self, link, cfg, detector, ranger, data):
        super().__init__(link)
        self.ranger, self.data, self.scans, self.grid = ranger, data, [], None
        self.anchor = (np.zeros(3), np.zeros(3))   # (map pose, wheel pose) of the last processed picture
        self.design = cfg
        self.cfg, self.det, self.reset_flag, self.want_save = cfg, detector, False, None
        self.state, self.map, self.map_id, self.objects = {}, {}, 0, []
        self.uv, self.t_map, self.calibrated, self.checked, self.new_mount = np.zeros((0, 2)), 0, False, False, None
        self.new_lens, self.cloud = None, Cloud()

    def setup(self):
        f = self.data / "camera_front.json"
        self.calibrated = f.exists()
        if self.calibrated:
            c = json.loads(f.read_text())
            K, dist = c["K"], c["dist"]
        else:
            fx = 320 / math.tan(math.radians(self.cfg["assumed_hfov_deg"] / 2))
            K, dist = [[fx, 0, 320], [0, fx, 240], [0, 0, 1]], [0.0] * 5
        mount = self.data / "camera_mount.json"      # written by the distance check
        self.checked = mount.exists()
        if self.checked:
            self.cfg = {**self.cfg, **json.loads(mount.read_text())}
            self.link.turn_scale, self.link.move_scale = self.cfg.get("turn_scale", 1.0), self.cfg.get("move_scale", 1.0)
        self.slam = PlanarSlam(K, dist, self.cfg)
        self.slam.tilt_range = 5.0 if self.checked else 15.0
        self.slam.tilt_kfs = 25 if self.checked else 0        # a calibrated tilt is only fine-tuned
        self.limit_scale()
        self.ranger.slam = self.slam
        f = self.data / "depth_scale.json"   # learned on earlier drives
        if f.exists():
            self.slam.depth_scale = float(np.clip(json.loads(f.read_text()), *self.slam.scale_range))

    def limit_scale(self):
        """Slipping wheels must not talk the map out of distances that the calibration has proved."""
        self.slam.scale_range = (0.88, 1.12) if self.checked and self.depth_ok() else (0.5, 2.0)

    def idle(self):
        self.apply_calibration()
        self.uv, self.slam.last_odom = np.zeros((0, 2)), None
        self.state = {**self.state, "status": "off"}

    def apply_calibration(self):
        if self.new_lens:       # the camera's tilt was measured through the old lens values: check it again
            (self.slam.K, self.slam.dist), self.new_lens = self.new_lens, None
            self.calibrated, self.checked, self.reset_flag = True, False, True
            self.slam.depth_scale, self.slam.ratios, self.slam.tilt_range = 1.0, [], 15.0
            self.limit_scale()
            for n in ("camera_mount", "depth_scale"):
                f = self.data / f"{n}.json"
                if f.exists():
                    f.replace(self.data / f"{n}.before_lens.json")
        if self.new_mount:
            mount, self.new_mount = self.new_mount, None
            (self.data / "camera_mount.json").write_text(json.dumps(mount))
            (self.data / "depth_scale.json").unlink(missing_ok=True)
            self.cfg = {**self.cfg, "depth_ratio": 1.0, **mount}
            self.link.turn_scale, self.link.move_scale = self.cfg.get("turn_scale", 1.0), self.cfg.get("move_scale", 1.0)
            self.slam.set_mount(self.cfg, 5.0)
            self.slam.tilt_kfs = 25
            self.slam.depth_scale, self.slam.ratios, self.reset_flag, self.checked = 1.0, [], True, True
            self.limit_scale()

    def work(self, frames, odom):
        self.apply_calibration()
        if self.reset_flag:
            self.slam.reset()
            self.cloud.reset()
            self.reset_flag, self.objects, self.t_map, self.scans, self.grid = False, [], 0, [], None
        if "front" not in frames:
            self.uv, self.state = np.zeros((0, 2)), {"status": "no base camera"}
            return
        s = self.slam
        img, known = frames["front"], len(s.kfs)
        pose = s.process(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), odom, lambda: self.ranger.raw_depth(img))
        self.uv, self.anchor = s.draw_uv, (pose.copy(), odom.copy())
        if len(s.kfs) > known and self.checked:       # its size comes from the camera height
            self.cloud.add(len(s.kfs) - 1, img, s.K, s.dist, [d["box"] for d in self.det.found.get("front", []) if d["label"] == "person"])
        self.cloud.feed(s)
        self.add_scan(pose, odom)
        self.place_objects(pose)
        pitch, roll = s.tilt()
        self.state = {"status": s.status, "pose": [round(float(v), 3) for v in pose], "tracked": s.inliers,
                      "features": s.n_features, "keyframes": len(s.kfs), "loops": len(s.loops),
                      "travelled": round(s.travelled, 2), "pitch": round(pitch, 1), "roll": round(roll, 1),
                      "mismatch": s.direction_error()}
        now = time.monotonic()
        if now - self.t_map > 1:
            self.t_map, self.map = now, s.snapshot()
            if self.scans:   # scans hang on keyframes, so the map improves whenever those do
                P = np.array([compose(s.kfs[k].pose, rel) for k, rel, _ in self.scans])
                self.grid = Grid(P, [x for _, _, x in self.scans], s.depth_scale)
                if len(s.ratios) >= 10:
                    (self.data / "depth_scale.json").write_text(json.dumps(s.depth_scale))
                self.map["grid"] = self.picture()
            self.map_id += 1

    def save_mount(self, mount):
        self.new_mount = mount       # applied and stored by this worker's own thread

    def depth_ok(self):
        r = self.cfg.get("depth_ratio", 1.0)     # measured on the cube; by hand the box proves it
        return r is not None and 0.75 < r < 1.3

    def distance_check(self, height, distance):
        if not (0.03 <= height <= 0.6 and 0.25 <= distance <= 1.5):
            return "Enter the height (3 to 60 cm) and a distance between 25 and 150 cm."
        r = self.ranger.distance_check(self.cfg, height, distance)
        if r is None:
            return "The base camera cannot see enough floor. Point it lower or clear the floor in front."
        pitch, got = r
        if abs(got - distance) > 0.04:
            return f"No camera tilt explains that: the closest reading is {got * 100:.0f} cm. Check both measurements and that the object is straight ahead."
        mount = {"height_m": round(height, 3), "pitch_deg": round(pitch, 1)}
        self.save_mount(mount)
        return f"Saved: camera {height * 100:.0f} cm high, tilted {pitch:.1f} degrees down. The map was restarted."

    def add_scan(self, pose, odom):
        scan, kfs = self.ranger.scan, self.slam.kfs
        if scan is None or not kfs or (self.scans and self.scans[-1][2].t >= scan.t):
            return
        at = compose(pose, between(odom, scan.odom))
        k = len(kfs) - 1
        rel = between(kfs[k].pose, at)
        if self.scans:
            step = between(compose(kfs[self.scans[-1][0]].pose, self.scans[-1][1]), at)
            if math.hypot(step[0], step[1]) < 0.04 and abs(step[2]) < 0.06 and scan.t - self.scans[-1][2].t < 2:
                return
        self.scans.append((k, rel, scan))
        if len(self.scans) > 1500:
            self.scans = self.scans[::2]

    def picture(self):
        """The occupied/free map, cropped, as a PNG for the page."""
        g = self.grid
        ii, jj = np.where(g.occ | g.free)
        if not len(ii):
            return None
        i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
        img = np.zeros((i1 - i0, j1 - j0, 4), np.uint8)
        img[g.free[i0:i1, j0:j1]] = (66, 58, 50, 255)
        img[g.occ[i0:i1, j0:j1]] = (235, 235, 235, 255)
        img = img[::-1, ::-1]    # x up, y to the left
        x, y = g.point(i1 - 0.5, j1 - 0.5)
        return {"png": base64.b64encode(cv2.imencode(".png", img)[1]).decode(), "x": round(float(x), 3), "y": round(float(y), 3),
                "h": round((i1 - i0) * g.RES, 3), "w": round((j1 - j0) * g.RES, 3)}

    def place_objects(self, pose):
        """Put a detected object on the map using the landmarks seen inside its box."""
        now, uv, P = time.monotonic(), self.slam.draw_uv, self.slam.draw_pts
        for d in self.det.found.get("front", []):
            x0, y0, x1, y1 = d["box"]
            mx, my = 0.1 * (x1 - x0), 0.1 * (y1 - y0)
            q = P[(uv[:, 0] > x0 + mx) & (uv[:, 0] < x1 - mx) & (uv[:, 1] > y0 + my) & (uv[:, 1] < y1 - my)]
            if len(q) < 5:
                continue
            x, y = np.median(q[:, :2], 0)
            for o in self.objects:
                if o["label"] == d["label"] and math.hypot(o["x"] - x, o["y"] - y) < 0.6:
                    o.update(x=0.8 * o["x"] + 0.2 * x, y=0.8 * o["y"] + 0.2 * y, t=now, n=o["n"] + 1)
                    break
            else:
                self.objects.append({"label": d["label"], "x": x, "y": y, "t": now, "n": 1})
        self.objects = [o for o in self.objects if now - o["t"] < (120 if o["n"] >= 5 else 2)]

    def save(self):
        out = self.data / "maps"
        out.mkdir(exist_ok=True)
        name = time.strftime("map_%Y%m%d_%H%M%S")
        m = {**self.map, "objects": [{k: o[k] if k == "label" else round(float(o[k]), 3) for k in ("label", "x", "y")}
                                     for o in self.objects if o["n"] >= 5]}
        (out / f"{name}.json").write_text(json.dumps(m))
        pts = m.get("points", [])
        (out / f"{name}.ply").write_bytes(self.cloud.ply() or (
            f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
            + "\n".join("%g %g %g" % tuple(p) for p in pts) + "\n").encode())
        if self.map.get("grid"):
            (out / f"{name}.png").write_bytes(base64.b64decode(self.map["grid"]["png"]))
        return str(out / name)


class Pilot(Worker):
    """Runs the autopilot and passes its decisions to Control."""

    def __init__(self, link, ranger, mapper, data):
        super().__init__(link)
        self.r, self.m, self.auto, self.file = ranger, mapper, Autopilot(background=True), data / "cube.json"
        self.guard, self.solving = threading.RLock(), False
        self.ros_vel, self.ros_t = [0.0] * 3, -9.0   # newest velocity from ROS 2
        self.nav_file = data / "navigation.json"
        if self.nav_file.exists():
            self.set_nav(**json.loads(self.nav_file.read_text()))
        if self.file.exists():
            t = json.loads(self.file.read_text())
            ranger.colour = t.pop("colour", "red")
            self.auto.taught = t

    def set_nav(self, route=None, drive=None):
        a = self.auto
        if route in ROUTES and route != a.route:
            a.route, a.path = route, None        # plan again with the new one, also while driving
        if drive in ("path", "dwa"):
            a.drive = drive
        self.nav_file.write_text(json.dumps({"route": a.route, "drive": a.drive}))

    def world(self, odom):
        r, now = self.r, time.monotonic()
        pose, at = self.m.anchor
        with self.link.lock:
            arm, sp = dict(self.link.arm), dict(self.link.control.setpoint)
        return World(now, compose(pose, between(at, odom)), float(odom[2]), self.m.grid, r.scan, r.people, r.people_t, r.cube, r.cube_t,
                     arm, sp, odom.copy(), self.m.slam.blind)

    def start_mode(self, mode, goal=None):
        c = self.link.control
        if not c.armed:
            return "Click Enable control first."
        if mode not in ("calibrate", "ros") and not self.m.checked:
            return "Calibrate the camera first (under the map)."
        if mode in ("explore", "goto", "follow") and not self.m.depth_ok():
            return "Locked: obstacle distances did not agree with the cube, so the robot could hit something. Calibrate again with more light and clear floor."
        if mode == "ros":
            self.ros_t = -9.0
        elif mode == "calibrate":
            if self.r.error or not self.r.ready or "front" not in self.link.frames:
                return "The base camera or the depth model is not ready yet."
            if self.solving:
                return "Still calculating the last calibration."
            if not blobs(self.link.frames["front"], self.r.colour):
                return f"The base camera does not see the {self.r.colour} cube. Put it on the floor about 50 cm in front of the camera, or choose its colour."
            self.shots = []
        elif self.r.error or self.r.scan is None:
            return "Obstacle detection is not ready yet: the base camera must see some floor."
        if mode in ("explore", "goto") and not self.m.on:
            return "Turn VSLAM on first."
        if mode == "follow" and not self.r.det.on:
            return "Turn YOLO on first."
        with self.guard:
            note = self.auto.start(mode, self.world(self.link.odom.copy()), goal)
            if not note:
                with self.link.lock:
                    c.set_auto((0, 0, 0), time.monotonic())
            return note

    def stop_mode(self, text="Stopped"):
        with self.guard:
            self.auto.cancel(text)
            with self.link.lock:
                self.link.control.end_auto()

    def work(self, frames, odom):
        with self.guard:
            a, c = self.auto, self.link.control
            if not a.mode:
                return
            if not c.armed:
                a.cancel("Stopped")
                return
            try:
                if a.mode == "ros":
                    a.text = "ROS 2 is in control"
                    v = self.ros_vel if time.monotonic() - self.ros_t < 0.4 else (0, 0, 0)
                else:
                    v = a.step(self.world(odom))
            except Exception:
                a.cancel("Stopped because of an error")
                with self.link.lock:
                    c.end_auto()
                raise
            if a.mode == "calibrate":
                if a.shoot:
                    img = frames["front"]
                    self.shots.append((img.copy(), self.r.depth(img) if len(self.shots) < NEAR else None, odom.copy()))
                    if len(self.shots) >= NEAR:
                        f = features(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                        if len(self.shots) == NEAR:
                            self.first = f
                        elif len(self.shots) == NEAR + 1:
                            self.first = moving(self.first, f)
                        elif a.spun > 3.5:
                            a.closed = closes(self.first, f, img.shape[1])
                elif a.stage == "solve":
                    a.cancel("Calculating the lens and the camera's position. This takes about a minute")
                    self.solving = True
                    threading.Thread(target=self.finish_calibration, args=(self.shots,), daemon=True).start()
            with self.link.lock:
                if not a.mode:
                    c.end_auto()
                    return
                c.set_auto(v, time.monotonic())
                if a.arm_target:
                    for j, x in a.arm_target.items():
                        c.set_joint(j, x)

    def finish_calibration(self, shots):
        try:
            text = self.solve_calibration(shots)
        except Exception:
            log.exception("calibration")
            text = "Calibration failed because of an error. Nothing was saved"
        self.solving = False
        with self.guard:
            if not self.auto.mode:
                self.auto.text = text

    def solve_calibration(self, shots):
        m, f = self.m, self.m.data / "calibration_shots.npz"     # kept, so that a failure can be looked into
        np.savez(f, images=np.array([s[0] for s in shots]), depths=np.array([s[1] for s in shots[:NEAR]]), poses=np.array([s[2] for s in shots]),
                 near=NEAR, colour=self.r.colour, cfg=json.dumps(m.design))
        p = subprocess.run(["nice", "-n", "5", sys.executable, str(HERE / "selfcal.py"), str(f)], capture_output=True, text=True, timeout=240,
                           env={**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"})
        line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            raise RuntimeError(p.stderr[-1500:])
        r = json.loads(line[-1][7:])
        log.info("calibration: %s", {k: v for k, v in r.items() if k != "lens"})
        lens, mount = r.get("lens"), r.get("mount")
        if mount:
            mount["turn_scale"] = round(self.link.turn_scale * r["lens_report"]["turn_scale"], 3)
            mount["move_scale"] = round(self.link.move_scale * r["mount_report"]["grip"], 3)
        if lens:
            f = m.data / "camera_front.json"
            if f.exists():
                f.replace(f.with_suffix(".json.bak"))
            f.write_text(json.dumps(lens, indent=1))
        if lens:                     # set first: a new lens makes the map worker drop the old mount
            m.new_lens = np.array(lens["K"]), np.array(lens["dist"])
        if mount:
            m.save_mount(mount)
        t = time.monotonic()
        while (m.new_lens or m.new_mount) and time.monotonic() - t < 5:      # say "Calibrated" only once it is in use
            time.sleep(0.05)
        if not lens:
            return f"Calibration failed: {r['failed']}. Nothing was saved"
        if not mount:
            return f"The lens is measured, but not the distances. {r['failed']}. Then calibrate again"
        note = ""
        if self.auto.taught.pop("cube", None):       # it was measured with the old values
            self.store()
            note = ". Save the cube position again (Teach the cube picker, last step)"
        ratio = mount["depth_ratio"]
        if ratio is None or not 0.75 < ratio < 1.3:
            note += ". Obstacle distances are not reliable, so only the cube picker is unlocked"
        return (f"Calibrated: lens {r['lens_report']['fov']:.0f}° wide, camera {mount['height_m'] * 100:.1f} cm high, "
                f"cube {r['mount_report']['cube'][0] * 100:.0f} cm from the robot's centre{note}")

    def teach(self, what):
        """Remember the arm's present pose, or where the cube lies when it can be grasped."""
        with self.link.lock:
            c = self.link.control
            pose = dict(c.setpoint if c.armed else self.link.arm)
        if what == "cube":
            if self.r.cube is None or time.monotonic() - self.r.cube_t > 0.5:
                return f"The base camera does not see a {self.r.colour} cube on the floor."
            value = [round(v, 4) for v in self.r.cube]
        elif what in ("ready", "above", "grasp"):
            if len(pose) < 6:
                return "No arm readings yet."
            if what == "grasp" and pose["gripper"] < 15:
                return "Open the gripper around the cube first, then save the grasp pose."
            value = {j: round(v, 2) for j, v in pose.items()}
        else:
            return None
        self.auto.taught[what] = value
        self.store()
        return f"Saved: {what}"

    def store(self):
        self.file.write_text(json.dumps({**self.auto.taught, "colour": self.r.colour}, indent=1))


class App:
    def __init__(self, cfg, data, sim):
        self.cfg, self.link = cfg, Link(cfg)
        self.det = Detector(self.link, cfg["yolo"])
        self.ranger = Ranger(self.link, self.det, sim)
        self.map = Mapper(self.link, cfg["front_camera"], self.det, self.ranger, data)
        self.pilot = Pilot(self.link, self.ranger, self.map, data)
        self.map.cloud.busy = lambda: self.pilot.auto.mode is not None
        self.lens = Lens(self.link, self.map, data)
        self.rec = Recorder(self.link, self.pilot, data)
        self.owner, self.sharp, self.cache = None, {}, {}

    # ----- video -----
    def jpeg(self, cam, seq, img, overlay):
        key = (cam, overlay)
        if self.cache.get(key, (None,))[0] == seq:
            return self.cache[key][1]
        if overlay:
            img = img.copy()
            if cam == "front":
                for u, v in self.map.uv.astype(int):
                    cv2.circle(img, (int(u), int(v)), 2, (120, 230, 120), -1, cv2.LINE_AA)
                for colour, ((x0, y0, x1, y1), p) in self.ranger.cubes.items():
                    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 90, 255), 2)
                    cv2.putText(img, f"{colour} cube {100 * math.hypot(p[0], p[1]):.0f} cm", (x0, y0 - 6), 0, 0.5, (255, 90, 255), 1, cv2.LINE_AA)
            for d in self.det.found.get(cam, []):
                x0, y0, x1, y1 = d["box"]
                cv2.rectangle(img, (x0, y0), (x1, y1), (40, 170, 255), 2)
                text = f"{d['label']} {d['conf']:.0%}"
                (w, h), _ = cv2.getTextSize(text, 0, 0.5, 1)
                y = max(y0, h + 8)
                cv2.rectangle(img, (x0, y - h - 8), (x0 + w + 8, y), (40, 170, 255), -1)
                cv2.putText(img, text, (x0 + 4, y - 5), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        if seq % 8 == 0:
            self.sharp[cam] = round(float(cv2.Laplacian(cv2.cvtColor(self.link.frames.get(cam, img), 6), cv2.CV_64F).var()))
        data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self.cache[key] = (seq, data)
        return data

    async def video(self, req):
        cam = req.match_info["cam"]
        if cam not in CAMS:
            raise web.HTTPNotFound()
        res = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=f", "Cache-Control": "no-store"})
        await res.prepare(req)
        seq = -1
        try:
            while True:
                if self.link.new == seq or cam not in self.link.frames:
                    await asyncio.sleep(0.01)
                    if req.transport is None or req.transport.is_closing():
                        break
                    continue
                seq = self.link.new
                data = await asyncio.to_thread(self.jpeg, cam, seq, self.link.frames[cam], True)
                await res.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(data) + data + b"\r\n")
        except (ConnectionResetError, KeyError):
            pass
        return res

    async def still(self, req):
        """Current frame without overlays (used by calibrate_camera.py)."""
        cam = req.match_info["cam"]
        img = self.link.frames.get(cam)
        if img is None or not self.link.alive():
            raise web.HTTPServiceUnavailable(text="no picture from this camera")
        return web.Response(body=cv2.imencode(".png", img)[1].tobytes(), content_type="image/png")

    async def cloud(self, _):
        """Dense map: x, y, z in millimetres (int16) for all points, then red, green, blue (uint8) for all points."""
        return web.Response(body=self.map.cloud.data, content_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    # ----- commands and state -----
    def state(self, ws):
        l, now = self.link, time.monotonic()
        with l.lock:
            c = l.control
            s = {"type": "state", "connected": l.alive(), "hz": round(l.hz, 1) if l.alive() else 0,
                 "armed": c.armed, "mine": c.armed and self.owner is ws, "arm": l.arm, "target": c.target,
                 "vel": [round(v, 3) for v in l.vel], "cameras": [k for k in CAMS if k in l.frames]}
        s["yolo"] = {"on": self.det.on, "error": self.det.error, "ms": round(self.det.ms), "device": self.det.device,
                     "conf": self.det.conf, "found": self.det.found}
        s["slam"] = {**self.map.state, "on": self.map.on, "error": self.map.error, "ms": round(self.map.ms),
                     "calibrated": self.map.calibrated, "checked": self.map.checked, "depth_ok": self.map.depth_ok(),
                     "objects": [{"label": o["label"], "x": round(float(o["x"]), 2), "y": round(float(o["y"]), 2),
                                  "age": round(now - o["t"])} for o in self.map.objects if o["n"] >= 5]}
        d = self.map.cloud
        s["cloud"] = {"id": d.id, "n": d.n, "text": d.text if self.map.checked else "calibrate the camera first", "error": d.error}
        s["sharp"] = self.sharp
        r, a = self.ranger, self.pilot.auto
        path, scan = a.path, r.scan
        s["auto"] = {"mode": a.mode, "text": a.text, "goal": a.goal, "taught": sorted(a.taught), "colour": r.colour,
                     "path": [] if path is None else np.round(path[::3], 2).tolist(),
                     "ahead": round(scan.ahead(), 2) if scan is not None and now - scan.t < 1 else None,
                     "error": r.error or self.pilot.error, "floor": r.floor_ok, "ms": round(r.ms), "scale": round(r.scale, 2),
                     "cube": [round(v, 2) for v in r.cube] if r.cube and now - r.cube_t < 0.5 else None}
        s["auto"]["cubes"] = sorted(r.cubes)
        s["auto"].update(route=a.route, drive=a.drive, route_info=a.route_info if a.mode in ("goto", "explore") else "")
        s["lens"] = {"on": self.lens.on, "text": self.lens.text, "shots": len(self.lens.found), "done": self.lens.done}
        if l.sim:
            s.update(l.sim)
        return s

    async def command(self, ws, m):
        kind, now, c = m.get("type"), time.monotonic(), self.link.control
        take_over = False
        with self.link.lock:
            if kind == "stop":
                c.stop()
            elif kind == "enable":
                if c.armed and self.owner is not ws:
                    return "Another page is controlling the robot."
                if not self.link.alive():
                    return "The robot is not connected."
                if not c.enable(self.link.arm, now):
                    return "No arm readings yet."
                self.owner = ws
            elif kind == "drive" and self.owner is ws:
                v = (float(m["x"]), float(m["y"]), float(m["theta"]))
                if not c.auto:
                    c.set_drive(*v, now)
                else:
                    c.alive(now)
                    take_over = any(v)
            elif kind == "arm" and self.owner is ws:
                take_over = c.auto
                if not c.auto:
                    c.set_joint(m["joint"], m["value"])
        if take_over:      # touching the controls always wins over the autopilot
            await asyncio.to_thread(self.pilot.stop_mode, "You took over")
        if kind in ("auto", "teach", "colour") and c.armed and self.owner is not ws:
            return "Another page is controlling the robot."
        if kind == "auto":
            if m["mode"] is None:
                await asyncio.to_thread(self.pilot.stop_mode)
            elif m["mode"] in ("explore", "goto", "follow", "pick", "sample", "calibrate", "ros"):
                goal = (float(m["x"]), float(m["y"])) if m["mode"] == "goto" else None
                return await asyncio.to_thread(self.pilot.start_mode, m["mode"], goal)
        elif kind == "lens":
            if not m["on"]:
                self.lens.cancel()
            elif c.armed:
                return "Press STOP first: you will be close to the robot."
            else:
                self.lens.start_shots()
        elif kind == "distance" and not c.armed:
            return await asyncio.to_thread(self.map.distance_check, float(m["height"]), float(m["distance"]))
        elif kind == "teach":
            return await asyncio.to_thread(self.pilot.teach, m["what"])
        elif kind == "nav" and (not c.armed or self.owner is ws):
            with self.pilot.guard:
                self.pilot.set_nav(m.get("route"), m.get("drive"))
        elif kind == "colour" and m["value"] in COLOURS:
            self.ranger.colour, self.ranger.cube = m["value"], None
            self.pilot.store()
        elif kind == "yolo":
            self.det.on = bool(m.get("on", self.det.on))
            self.det.conf = max(0.05, min(0.95, float(m.get("conf", self.det.conf))))
        elif kind == "slam":
            self.map.on = bool(m["on"])
        elif kind == "slam_reset":
            self.map.reset_flag = True
        elif kind == "slam_save":
            return "Map saved to " + await asyncio.to_thread(self.map.save) + ".json and .ply"

    async def socket(self, req):
        ws = web.WebSocketResponse(heartbeat=5)
        await ws.prepare(req)

        async def push():
            sent = -1
            while not ws.closed:
                await ws.send_json(self.state(ws))
                if self.map.map and self.map.map_id != sent:
                    sent = self.map.map_id
                    await ws.send_json({"type": "map", **self.map.map})
                await asyncio.sleep(0.1)

        task = asyncio.create_task(push())
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    note = await self.command(ws, json.loads(msg.data))
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    note = f"Command ignored: {e}"
                if note:
                    await ws.send_json({"type": "note", "text": note})
        finally:
            task.cancel()
            if self.owner is ws:
                with self.link.lock:
                    self.link.control.stop()
                self.owner = None
        return ws


@web.middleware
async def local_only(req, handler):
    """This page moves a robot: refuse requests that other websites make through the browser."""
    port = req.app["port"]
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origin = req.headers.get("Origin")
    if req.host not in hosts or (origin and origin.removeprefix("http://") not in hosts):
        raise web.HTTPForbidden(text="Open this page at http://127.0.0.1:%d" % port)
    if req.path == "/ws" and not origin:
        raise web.HTTPForbidden(text="missing Origin")
    return await handler(req)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--robot", help="robot IP (default: config.json)")
    ap.add_argument("--port", type=int, help="web page port")
    ap.add_argument("--cmd", type=int), ap.add_argument("--obs", type=int)
    ap.add_argument("--data", type=Path, default=HERE, help="folder for calibration, taught poses and maps")
    ap.add_argument("--ros", type=int, help="local port for the ROS 2 bridge (0 = off)")
    ap.add_argument("--sim", action="store_true", help="take depth from the simulator")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    cfg = json.loads((HERE / "config.json").read_text())
    for k, v in (("robot_ip", a.robot), ("web_port", a.port), ("port_cmd", a.cmd), ("port_obs", a.obs)):
        if v:
            cfg[k] = v
    with socket.socket() as probe:   # a second copy would take data away from the first
        if probe.connect_ex(("127.0.0.1", cfg["web_port"])) == 0:
            raise SystemExit(f"The control page is already running at http://127.0.0.1:{cfg['web_port']}")
    if a.sim:                    # these were measured on the real camera
        dense.GAIN = dense.NEAR_GAIN = 1.0
    cv2.setNumThreads(4)
    app = App(cfg, a.data, a.sim)
    for t in (app.link, app.det, app.ranger, app.map, app.map.cloud, app.pilot, app.lens, app.rec):
        t.start()
    ros = a.ros if a.ros is not None else 0 if a.sim else cfg.get("ros_port", 5565)
    if ros:
        RosPort(app, ros).start()
    w = web.Application(middlewares=[local_only])
    w["port"] = cfg["web_port"]

    async def index(_):
        return web.FileResponse(HERE / "static/index.html", headers={"Cache-Control": "no-store"})

    w.add_routes([web.get("/", index), web.get("/ws", app.socket),
                  web.get("/video/{cam}", app.video), web.get("/still/{cam}.png", app.still), web.get("/cloud", app.cloud)])
    print(f"\n  Open http://127.0.0.1:{cfg['web_port']}   (robot {cfg['robot_ip']}, Ctrl+C to quit)\n", flush=True)
    web.run_app(w, host="127.0.0.1", port=cfg["web_port"], print=None, shutdown_timeout=1)


if __name__ == "__main__":
    main()
