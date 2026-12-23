"""Convert data/auto/episode_*.npz to a LeRobotDataset (for SmolVLA / pi0 / ACT training).

Run it in a SEPARATE python env that has `lerobot` installed (NOT Isaac's python):
    pip install lerobot
    python convert_to_lerobot.py --src ~/lekiwi_isaac/data/auto --repo-id local/lekiwi_pickplace

LeRobot's dataset API changes between releases; if add_frame/create complain, check the signature of
LeRobotDataset.create / add_frame in your installed version (this was written against the v2-style API).
"""
import argparse
import glob
import json
import os

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.expanduser("~/lekiwi_isaac/data/auto"))
ap.add_argument("--repo-id", default="local/lekiwi_pickplace")
ap.add_argument("--root", default=None)
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.src, "episode_*.npz")))
assert files, f"no episodes in {a.src}"
first = np.load(files[0])
H, W, _ = first["front"].shape[1:]
fps = int(first["fps"])
names = ["arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos", "arm_wrist_flex.pos",
         "arm_wrist_roll.pos", "arm_gripper.pos", "x.vel", "y.vel", "theta.vel"]
features = {
    "observation.state": {"dtype": "float32", "shape": (9,), "names": names},
    "action": {"dtype": "float32", "shape": (9,), "names": names},
    "observation.images.front": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
}
ds = LeRobotDataset.create(repo_id=a.repo_id, fps=fps, features=features, root=a.root,
                           robot_type="lekiwi_sim", use_videos=True)
for f in files:
    d = np.load(f)
    task = str(d["task"])
    for i in range(len(d["t"])):
        ds.add_frame({"observation.state": d["state"][i], "action": d["action"][i],
                      "observation.images.front": d["front"][i], "observation.images.wrist": d["wrist"][i],
                      "task": task})
    ds.save_episode()
    print("converted", os.path.basename(f), len(d["t"]), "frames")
print("done ->", ds.root)
