"""Collecting a sample with the simulated robot, through the page's own commands. usage: sample_test.py OUTDIR"""
import asyncio, json, math, os, pathlib, shutil, subprocess, sys, time
import aiohttp
sys.stdout.reconfigure(line_buffering=True)
ROOT = pathlib.Path(__file__).parents[1]; OUT = pathlib.Path(sys.argv[1]) / "sample"; shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True)
(OUT / "camera_mount.json").write_text('{"height_m": 0.15, "pitch_deg": 0.0}')
arm = {"shoulder_pan": 0, "elbow_flex": 20, "wrist_flex": 30, "wrist_roll": 0, "gripper": 60}
(OUT / "cube.json").write_text(json.dumps({"ready": arm | {"shoulder_lift": -60}, "above": arm | {"shoulder_lift": 20}, "grasp": arm | {"shoulder_lift": 40}, "cube": [0.44, 0.0], "colour": "red"}))
P = [subprocess.Popen([sys.executable, str(ROOT / "tests/sim.py"), "--cmd", "6695", "--obs", "6696", "--cube", "0.75", "0.05", "--forward", "0.12"], stdout=open(OUT / "sim.log", "w"), stderr=subprocess.STDOUT),
     subprocess.Popen([sys.executable, str(ROOT / "server.py"), "--sim", "--robot", "127.0.0.1", "--cmd", "6695", "--obs", "6696", "--port", "8195", "--data", str(OUT)], stdout=open(OUT / "server.log", "w"), stderr=subprocess.STDOUT)]


async def main():
    u = "http://127.0.0.1:8195"
    async with aiohttp.ClientSession() as h:
        for _ in range(100):
            try: ws = await h.ws_connect(u + "/ws", headers={"Origin": u}, max_msg_size=0); break
            except aiohttp.ClientError: await asyncio.sleep(.3)
        t0, sent, last, lo, hi = 0, False, "", 9, -9
        while True:
            m = (await ws.receive()).json(); await ws.send_json({"type": "drive", "x": 0, "y": 0, "theta": 0})
            if m["type"] == "note": raise SystemExit("refused: " + m["text"])
            if m["type"] != "state": continue
            s = m; a = s["auto"]
            if not (s["connected"] and a["ahead"] and a["cube"]) and not sent: continue
            if not s["armed"] and not sent: await ws.send_json({"type": "enable"}); await asyncio.sleep(.2); continue
            if not sent: await ws.send_json({"type": "auto", "mode": "sample"}); sent = True; t0 = time.time(); continue
            lo, hi = min(lo, s["truth"][0]), max(hi, s["truth"][0])
            if a["text"] != last: last = a["text"]; print(f"  {time.time()-t0:4.0f}s {last} | at {[round(v,2) for v in s['truth']]} holding {s['held']}")
            if last.startswith("Sample ready") or "failed" in last or "Stopped" in last: break
        assert last.startswith("Sample ready: 3"), last
        assert s["near"] > .17 and lo > -.35, (s["near"], lo)
        print(f"moved between x {lo:.2f} and {hi:.2f} m")
try:
    asyncio.run(asyncio.wait_for(main(), 270))
finally:
    for p in P: p.terminate()
os.environ["HF_HUB_OFFLINE"] = "1"
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
d = next((OUT / "samples").glob("lekiwi_*")); ds = LeRobotDataset("local/x", root=d, video_backend="pyav"); assert not list((OUT / "samples").glob("raw_*"))
A = np.array([ds[i]["action"].numpy() for i in range(0, len(ds), 5)])
import cv2; ix = np.flatnonzero(np.array(ds.hf_dataset["episode_index"]) == 1); t = [(ds[int(k)]["observation.images.front"].permute(1, 2, 0).numpy()[..., ::-1] * 255).astype(np.uint8) for k in np.linspace(ix[0], ix[-1], 6)]
cv2.imwrite(str(OUT / "check.jpg"), np.vstack([np.hstack(t[:3]), np.hstack(t[3:])]))
print(ds.num_episodes, "episodes", len(ds), "frames", ds[0]["task"], "| front", tuple(ds[0]["observation.images.front"].shape), "| wrist", tuple(ds[0]["observation.images.wrist"].shape))
assert ds.num_episodes == 3 and A[:, 6].max() > .03 and A[:, 6].min() < -.03 and np.ptp(A[:, 1]) > 80 and np.ptp(A[:, 5]) > 40; print("sample PASSED")
