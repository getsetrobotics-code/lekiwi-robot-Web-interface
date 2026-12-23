"""Measure the base camera's lens with a printed chessboard. Run while server.py is running.

Move the board (or the robot) between shots: near, far, tilted, and into every corner.
"""
import argparse, json, pathlib, time, urllib.request
import cv2, numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
ap.add_argument("--shots", type=int, default=20)
ap.add_argument("--url", default="http://127.0.0.1:8000/still/front.png")
a = ap.parse_args()
obj = np.zeros((a.cols * a.rows, 3), np.float32)
obj[:, :2] = np.mgrid[:a.cols, :a.rows].T.reshape(-1, 2)
found, last, size = [], None, None
print(f"Looking for a board with {a.cols}x{a.rows} inner corners. Ctrl+C to quit.")
while len(found) < a.shots:
    img = cv2.imdecode(np.frombuffer(urllib.request.urlopen(a.url, timeout=5).read(), np.uint8), 0)
    size = img.shape[::-1]
    ok, c = cv2.findChessboardCornersSB(img, (a.cols, a.rows))
    if ok and (last is None or np.abs(c - last).mean() > 25):
        found.append(c); last = c
        print(f"shot {len(found)}/{a.shots}, now move the board", flush=True)
    time.sleep(0.3)
rms, K, dist, _, _ = cv2.calibrateCamera([obj] * len(found), found, size, None, None)
print(f"error {rms:.2f} px, horizontal view {np.degrees(2 * np.arctan(size[0] / 2 / K[0, 0])):.0f} degrees")
if rms > 1.0:
    raise SystemExit("Not saved: the error should be below 1 px. Focus the lens, keep the board flat, and try again.")
out = pathlib.Path(__file__).with_name("camera_front.json")
if out.exists():
    out.replace(out.with_suffix(".json.bak"))
out.write_text(json.dumps({"K": K.tolist(), "dist": dist.ravel().tolist(), "size": size, "rms": rms}, indent=1))
print("saved", out, "- restart run.sh to use it")
