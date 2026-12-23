"""Measures the base camera's lens while the laptop shows a chessboard on its screen."""
import json
import math
import time

import cv2
import numpy as np

from worker import Worker

COLS, ROWS = 9, 6                      # inner corners of the board drawn by the page
MIN_SHOTS, MAX_SHOTS = 15, 45
OBJ = np.zeros((COLS * ROWS, 3), np.float32)
OBJ[:, :2] = np.mgrid[:COLS, :ROWS].T.reshape(-1, 2)


def find_board(gray):
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    if not cv2.checkChessboard(small, (COLS, ROWS)) and not cv2.checkChessboard(gray, (COLS, ROWS)):
        return None
    ok, c = cv2.findChessboardCornersSB(gray, (COLS, ROWS), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return c.reshape(-1, 2) if ok else None


def shape(c):
    """Centre, size and slant of a view; two views are only worth keeping if these differ."""
    q = c.reshape(ROWS, COLS, 2)
    top, bottom = np.linalg.norm(q[0, -1] - q[0, 0]), np.linalg.norm(q[-1, -1] - q[-1, 0])
    left, right = np.linalg.norm(q[-1, 0] - q[0, 0]), np.linalg.norm(q[-1, -1] - q[0, -1])
    return np.array([*(c.mean(0) / 60), (top + bottom) / 90, 12 * math.log(top / bottom), 12 * math.log(left / right)])


def calibrate(found, size):
    """(rms px, K, distortion, relative uncertainty of the focal length, share of the picture covered)."""
    rms, K, dist, _, _, sd, _, _ = cv2.calibrateCameraExtended(
        [OBJ] * len(found), [c.astype(np.float32)[:, None] for c in found], size, None, None, flags=cv2.CALIB_FIX_K3)
    hull = cv2.contourArea(cv2.convexHull(np.concatenate(found).astype(np.float32))) / (size[0] * size[1])
    return rms, K, dist.ravel(), float(sd[0, 0] / K[0, 0]), hull


class Lens(Worker):
    def __init__(self, link, mapper, data):
        super().__init__(link)
        self.on, self.mapper, self.file = False, mapper, data / "camera_front.json"
        self.found, self.last, self.text, self.done, self.still = [], [], "", False, None

    def start_shots(self):
        self.found, self.last, self.done, self.still = [], [], False, None
        self.text, self.on = "Looking for the board", True

    def cancel(self):
        self.on = False

    def work(self, frames, odom):
        if "front" not in frames:
            self.text = "No picture from the base camera"
            return
        gray = cv2.cvtColor(frames["front"], cv2.COLOR_BGR2GRAY)
        c = find_board(gray)
        n = len(self.found)
        if c is None:
            self.still, self.text = None, f"{n} pictures. The camera does not see the whole board"
            return
        moving, self.still = self.still is None or np.abs(c - self.still).max() > 2.0, c
        s = shape(c)
        if moving:                       # a moving board is blurred
            self.text = f"{n} pictures. Hold still"
            return
        if any(np.linalg.norm(s - o) < 1.0 for o in self.last):
            self.text = f"{n} pictures. Move or tilt the screen"
            return
        self.found.append(c)
        self.last.append(s)
        n += 1
        self.text = f"{n} pictures. Move or tilt the screen"
        if n < MIN_SHOTS:
            return
        rms, K, dist, sd, cover = calibrate(self.found, gray.shape[::-1])
        if rms < 0.8 and sd < 0.005 and cover > 0.55:
            self.save(rms, K, dist, gray.shape[::-1])
        elif n >= MAX_SHOTS:
            self.on, self.done = False, True
            self.text = f"Not saved: error {rms:.1f} px, {cover:.0%} of the picture covered. Try again with less glare and more tilt."
        elif cover <= 0.55:
            self.text = f"{n} pictures. Now into the corners of the camera's view"
        else:
            self.text = f"{n} pictures. Tilt the screen more"

    def save(self, rms, K, dist, size):
        if self.file.exists():
            self.file.replace(self.file.with_suffix(".json.bak"))
        self.file.write_text(json.dumps({"K": K.tolist(), "dist": dist.tolist(), "size": size, "rms": rms}, indent=1))
        self.mapper.new_lens = (K, dist)
        self.on, self.done = False, True
        self.text = f"Lens measured from {len(self.found)} pictures: {2 * math.degrees(math.atan(size[0] / 2 / K[0, 0])):.0f}° wide, error {rms:.2f} px. Now do the distance check."
