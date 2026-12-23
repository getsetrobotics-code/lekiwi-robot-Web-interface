"""Training samples: records what the robot sees and does while it collects by itself (mode "sample").

Every good round becomes one episode of a LeRobot dataset with LeKiwi's own names and units (arm -100..100, m/s, deg/s).
Rounds that fail are thrown away. Convert by hand: samples.py RAW_FOLDER DATASET_FOLDER
"""
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from control import JOINTS
from worker import Worker

log = logging.getLogger("lekiwi")
FPS, LONGEST = 10, 150          # pictures per second, seconds per round
NAMES = [f"arm_{j}.pos" for j in JOINTS] + ["x.vel", "y.vel", "theta.vel"]
CAMS = ("front", "wrist")


class Recorder(Worker):
    def __init__(self, link, pilot, data):
        super().__init__(link)
        self.pilot, self.folder = pilot, data / "samples"
        self.take, self.run_dir, self.n = None, None, 0

    def work(self, frames, odom):
        a = self.pilot.auto
        active = a.mode == "sample"
        while a.events:
            e = a.events.pop(0)
            if e == "keep" and self.take:
                self.save()
            self.take = {"t0": time.monotonic(), "rows": []} if e == "begin" else None
        if active and self.take is not None:
            now = time.monotonic()
            if a.waiting:           # leave the pause out of the recording
                self.take["t0"] += now - self.take.get("last", now)
            else:
                self.add(frames)
            self.take["last"] = now
        elif not active:
            self.take = None
            if self.run_dir:
                d, n, self.run_dir, self.n = self.run_dir, self.n, None, 0
                threading.Thread(target=self.convert, args=(d, n), daemon=True).start()

    def add(self, frames):
        t, rows = time.monotonic() - self.take["t0"], self.take["rows"]
        if any(c not in frames for c in CAMS) or t > LONGEST:
            return
        due = int(t * FPS)
        if due < len(rows):
            return
        with self.link.lock:
            c = self.link.control
            state = [self.link.arm[j] for j in JOINTS] + list(self.link.vel)
            action = [c.setpoint[j] for j in JOINTS] + list(c.vel)
        pics = [cv2.imencode(".jpg", frames[c], [cv2.IMWRITE_JPEG_QUALITY, 92])[1] for c in CAMS]
        while len(rows) <= due:         # a missed picture is filled with the next one, so that time stays even
            rows.append((state, action, *pics))

    def save(self):
        rows = self.take["rows"]
        if len(rows) < 5 * FPS:
            return
        if self.run_dir is None:
            self.run_dir = self.folder / ("raw_" + time.strftime("%Y%m%d_%H%M%S"))
            self.run_dir.mkdir(parents=True)
        pics = np.empty((len(rows), 2), object)
        for i, r in enumerate(rows):
            pics[i, 0], pics[i, 1] = r[2].tobytes(), r[3].tobytes()
        np.savez(self.run_dir / f"episode_{self.n:03d}.npz", state=np.array([r[0] for r in rows], np.float32),
                 action=np.array([r[1] for r in rows], np.float32), pics=pics,
                 task=f"pick up the {self.pilot.r.colour} cube, drive a little and put it down")
        self.n += 1

    def convert(self, raw, n):
        out = raw.with_name(raw.name.replace("raw_", "lekiwi_"))
        self.say(f"Saving {n} rounds as a dataset")
        p = subprocess.run(["nice", "-n", "10", sys.executable, __file__, str(raw), str(out)], capture_output=True, text=True,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1"})
        if p.returncode:
            log.error("dataset: %s", p.stderr[-1500:])
            self.say(f"{n} rounds recorded, but making the dataset failed. The recordings are in {raw}")
        else:
            log.info("dataset: %s", p.stdout.strip().splitlines()[-1])
            self.say(f"Sample ready: {n} rounds in {out}")

    def say(self, text):
        with self.pilot.guard:
            if not self.pilot.auto.mode:
                self.pilot.auto.text = text


def convert(raw, out):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    files = sorted(Path(raw).glob("episode_*.npz"))
    vec = {"dtype": "float32", "shape": (9,), "names": NAMES}
    cam = lambda h, w: {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    ds, total = None, 0
    for f in files:
        d = np.load(f, allow_pickle=True)       # written by Recorder above
        pic = lambda b: cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2RGB)
        if ds is None:
            shapes = [pic(b).shape[:2] for b in d["pics"][0]]
            ds = LeRobotDataset.create(repo_id=f"local/{Path(out).name}", fps=FPS, root=out, robot_type="lekiwi", use_videos=True, vcodec="h264", streaming_encoding=True, encoder_threads=2, encoder_queue_maxsize=200,
                                       features={"observation.state": vec, "action": vec,
                                                 **{f"observation.images.{c}": cam(*s) for c, s in zip(CAMS, shapes)}})
        for s, a, p in zip(d["state"], d["action"], d["pics"]):
            ds.add_frame({"observation.state": s, "action": a, "task": str(d["task"]),
                          **{f"observation.images.{c}": pic(b) for c, b in zip(CAMS, p)}})
        ds.save_episode()
        total += len(d["state"])
    ds.finalize()
    check = LeRobotDataset(f"local/{Path(out).name}", root=out, video_backend="pyav")
    assert check.num_episodes == len(files) and check.num_frames == total and check[total - 1]["action"].shape == (9,)
    for f in files:             # the dataset is complete and readable, so the raw files are no longer needed
        f.unlink()
    Path(raw).rmdir()
    print(json.dumps({"episodes": len(files), "frames": total, "seconds": total / FPS, "folder": str(out)}))


if __name__ == "__main__":
    convert(*sys.argv[1:3])
