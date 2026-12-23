"""Automatic camera calibration, without any tools.

1. Lens, from one full turn on the spot: the robot turns until the camera sees the first view again,
   so the turn is exactly 360 degrees whatever the wheels say, and that fixes the focal length.
2. Tilt and distances, from a cube on the floor and a few short moves. The cube's foot and size say how
   the floor looks; the camera's designed height gives the scale. Wheels slip, so they only have to agree roughly.
"""
import json
import math
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares

from perception import FloorFit, blobs
from vslam import camera_mount, rot_z


class Failed(Exception):
    pass


# ----- lens -----
def features(gray, n=1500):
    sift = cv2.SIFT_create(n, contrastThreshold=0.012)
    return sift.detectAndCompute(cv2.createCLAHE(2.0, (8, 8)).apply(gray), None)


def _pairs(a, b, ratio=0.72):
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return []
    return [(m[0].queryIdx, ka[m[0].queryIdx].pt, kb[m[0].trainIdx].pt)
            for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < ratio * m[1].distance]


def same_view(first, now):
    """(number of points that agree, how far the first view has shifted sideways in this one)."""
    m = _pairs(first, now)
    if len(m) < 8:
        return 0, 0.0
    d = np.array([(b[0] - a[0], b[1] - a[1]) for _, a, b in m])
    # what sits still in every picture is part of the robot, unless a good share of the room agrees too
    n = [((np.abs(d[:, 0] - x) < 25) & (np.abs(d[:, 1] - y) < 15)).sum() for x, y in d]
    k = int(np.argmax(n))
    ok = (np.abs(d[:, 0] - d[k, 0]) < 25) & (np.abs(d[:, 1] - d[k, 1]) < 15)
    return int(n[k]), float(np.median(d[ok, 0]))


def moving(first, second):
    """The first view's features without those on the robot itself, which stay put when it turns."""
    k, d = first
    still = [q for q, a, b in _pairs(first, second, 0.85) if math.hypot(a[0] - b[0], a[1] - b[1]) < 6]
    keep = np.setdiff1d(np.arange(len(k)), still)
    return [k[i] for i in keep], d[keep] if len(keep) else None


def closes(first, now, width):
    """True once the robot faces its first direction again (it turns left)."""
    n, dx = same_view(first, now)
    return n >= 25 and dx > -0.12 * width


def _tracks(F, yaws, per_view=110):
    """Features of each picture found again in at least two pictures that look nearly the same way."""
    n = len(F)
    ref, nb, uv0, uv1, tid, count = [], [], [], [], [], 0
    for i in range(n):
        got = {}
        turn = (yaws - yaws[i] + math.pi) % (2 * math.pi) - math.pi
        for j in np.flatnonzero((np.abs(turn) > 0.08) & (np.abs(turn) < 0.65)):
            for q, a, b in _pairs(F[i], F[j]):
                if (b[0] - a[0]) * turn[j] > 0 and abs(b[0] - a[0]) > 15 and abs(b[1] - a[1]) < 90:     # robot parts stay put
                    got.setdefault(q, (a, []))[1].append((j, b))
        good = sorted((q for q, v in got.items() if len(v[1]) >= 2), key=lambda q: -len(got[q][1]))[:per_view]
        for q in good:
            for j, b in got[q][1]:
                ref.append(i); nb.append(j); uv0.append(got[q][0]); uv1.append(b); tid.append(count)
            count += 1
    return np.array(ref), np.array(nb), np.array(uv0, float).reshape(-1, 2), np.array(uv1, float).reshape(-1, 2), np.array(tid), count


def solve_lens(views, yaws, size, forward, f0, closed=True):
    """views: grey pictures around a full turn; yaws: wheel angle at each. Returns (K, dist, report)."""
    n, (w, h) = len(views), size
    F = [features(v, 2500) for v in views]
    yaws = np.asarray(yaws, float) - yaws[0]
    wheels = yaws[-1]
    if closed:                  # the turn is over where the first view comes back
        first = moving(F[0], F[1])
        late = [(*same_view(first, F[j]), j) for j in range(n) if yaws[j] > 3.5]
        m, dx, j = max(late, default=(0, 0, 0))
        if m < 25:
            raise Failed("The robot did not see its first view again, so the turn was not complete")
        yaws = yaws * ((2 * math.pi + dx / f0) / yaws[j])
    ref, nb, u0, u1, tid, T = _tracks(F, yaws)
    if T < 150 or len(np.unique(ref)) < 0.7 * n:
        raise Failed("There is too little detail around the robot. Turn on more light")
    tc = np.array([forward, 0, 0])
    N = 7

    def resid(g, rho, da=(0, 0, 0), db=(0, 0, 0)):
        # g: log focal, k1, k2, cx, cy, pitch, roll, then angle, x, y of pictures 1..n-1 (the robot drifts while turning)
        f, k1, k2 = math.exp(g[0]), g[1], g[2]
        c = np.array([w / 2 + g[3], h / 2 + g[4]])
        R = camera_mount({"pitch_deg": g[5], "roll_deg": g[6], "forward_m": 0, "left_m": 0, "height_m": 0})[0]
        q = np.vstack([np.zeros(3), g[N:].reshape(-1, 3)])
        A, B = q[ref] + da, q[nb] + db
        d = (u0 - c) / f
        x = d.copy()
        for _ in range(6):
            r2 = (x**2).sum(1, keepdims=True)
            x = d / np.clip(1 + k1 * r2 + k2 * r2**2, 0.3, 3)
        s = rho[tid]
        P = np.c_[x, np.ones(len(x))] @ R.T + s[:, None] * tc
        co, si = np.cos(A[:, 0]), np.sin(A[:, 0])
        X, Y = co * P[:, 0] - si * P[:, 1] + s * (A[:, 1] - B[:, 1]), si * P[:, 0] + co * P[:, 1] + s * (A[:, 2] - B[:, 2])
        co, si = np.cos(B[:, 0]), np.sin(B[:, 0])
        Q = (np.c_[co * X + si * Y, -si * X + co * Y, P[:, 2]] - s[:, None] * tc) @ R
        y = Q[:, :2] / np.maximum(Q[:, 2:], 0.05)
        r2 = np.minimum((y**2).sum(1, keepdims=True), 2.0)
        return y * (1 + k1 * r2 + k2 * r2**2) * f + c - u1

    sd = np.r_[0.3, 0.25, 0.15, 6, 6, 15, 4, np.tile([0.35, 0.03, 0.03], n - 1)]        # what is known beforehand
    rows = np.arange(2 * len(ref)).reshape(-1, 2)
    best = None
    for start in (0.85, 1.0, 1.2):
        g0 = np.r_[math.log(f0 * start), np.zeros(6), np.c_[yaws[1:], np.zeros((n - 1, 2))].ravel()]
        g, rho, lam, last = g0.copy(), np.full(T, 0.6), 1e-3, np.inf
        for it in range(45):
            width = 8.0 if it < 12 else 3.0 if it < 22 else 1.0
            r = resid(g, rho)
            W = np.repeat(1 / (1 + (np.linalg.norm(r, axis=1) / width)**2), 2)       # outliers fade away
            J = np.zeros((r.size, len(g)))
            for k in range(N):
                step = 1e-5 if k < 3 else 1e-3
                q = g.copy(); q[k] += step
                J[:, k] = ((resid(q, rho) - r) / step).ravel()
            for k in range(3):          # a picture's own pose only moves its own points
                e = np.eye(3)[k] * 1e-5
                for idx, D in ((ref, resid(g, rho, da=e) - r), (nb, resid(g, rho, db=e) - r)):
                    ok = idx > 0
                    np.add.at(J, (rows[ok].ravel(), np.repeat(N + 3 * (idx[ok] - 1) + k, 2)), (D[ok] / 1e-5).ravel())
            Jr = ((resid(g, rho + 1e-4) - r) / 1e-4).ravel()
            t2, rr = np.repeat(tid, 2), r.ravel()
            C = np.bincount(t2, W * Jr * Jr, T) + 1 / 0.8**2
            br = np.bincount(t2, W * Jr * rr, T) + (rho - 0.6) / 0.8**2
            WJ = J * W[:, None]
            B = np.zeros((T, len(g)))
            np.add.at(B, t2, WJ * Jr[:, None])
            S = WJ.T @ J + np.diag(1 / sd**2) - (B.T / C) @ B
            bg = WJ.T @ rr + (g - g0) / sd**2
            dg = -np.linalg.solve(S + lam * np.diag(np.diag(S)), bg - B.T @ (br / C))
            g2, rho2 = g + dg, np.clip(rho - (br + B @ dg) / C, 0, 8)
            cost = lambda gg, rh: (width**2 * np.log1p((np.linalg.norm(resid(gg, rh), axis=1) / width)**2)).sum() + (((gg - g0) / sd)**2).sum() + (((rh - 0.6) / 0.8)**2).sum()
            c0, c1 = cost(g, rho), cost(g2, rho2)
            if c1 < c0:
                g, rho, lam = g2, rho2, max(lam / 5, 1e-7)
                if it > 26 and c0 - c1 < 1e-5 * c0:
                    break
            else:
                lam *= 8
        c = cost(g, rho)
        if best is None or c < best[0]:
            best = c, g, rho, S
    _, g, rho, S = best
    e = np.linalg.norm(resid(g, rho), axis=1)
    ok = e < 2.5
    err = float(np.sqrt((e[ok]**2).mean() / 2)) if ok.any() else 99.0
    spread = math.sqrt(np.linalg.inv(S)[0, 0]) * max(err, 0.5)
    f, q = math.exp(g[0]), g[N:].reshape(-1, 3)
    report = {"fov": round(2 * math.degrees(math.atan(w / 2 / f)), 1), "fit": round(float(ok.mean()), 2), "error_px": round(err, 2),
              "uncertainty": round(spread, 4), "tracks": T, "turned": round(math.degrees(q[-1, 0]), 1), "turn_scale": round(float(q[-1, 0] / wheels), 3), "drift_cm": round(float(np.abs(q[:, 1:]).max()) * 100, 1),
              "k": [round(float(v), 3) for v in g[1:3]], "pitch": round(float(g[5]), 2), "roll": round(float(g[6]), 2)}
    if ok.mean() < 0.55 or err > 1.2 or spread > 0.012 or not 250 < f * 640 / w < 1100:
        raise Failed(f"The pictures of the turn do not fit together well enough ({ok.mean():.0%}). Keep people out of the camera's view while it turns")
    return np.array([[f, 0, w / 2 + g[3]], [0, f, h / 2 + g[4]], [0, 0, 1.0]]), np.array([g[1], g[2], 0, 0, 0.0]), report


# ----- height and tilt -----
PAIRS = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (3, 5), (5, 6)]      # pictures from different places


def _background(images, K, dist):
    """Matching points of the room for each pair, as rays."""
    sift, out = cv2.SIFT_create(2000, contrastThreshold=0.015), []
    F = [sift.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), None) for i in images]
    for i, j in PAIRS:
        (ka, da), (kb, db) = F[i], F[j]
        if da is None or db is None or len(ka) < 8 or len(kb) < 8:
            continue
        m = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.7 * x[1].distance]
        if not m:
            continue
        p, q = np.array([ka[x.queryIdx].pt for x in m]), np.array([kb[x.trainIdx].pt for x in m])
        d = np.linalg.norm(p - q, axis=1)
        keep = np.flatnonzero((d > 1.5) & (d < 250))        # parts of the robot itself do not move in the picture
        if len(keep) < 15:
            continue
        keep = keep[np.linspace(0, len(keep) - 1, min(150, len(keep))).astype(int)]
        ray = lambda x: np.c_[cv2.undistortPoints(x[:, None], K, dist)[:, 0], np.ones(len(x))]
        out.append((i, j, ray(p[keep]), ray(q[keep])))
    return out


def solve_mount(images, poses, K, dist, mount, colours, tilt, roll=0.0):
    """images with wheel poses (relative moves in metres). tilt: from the full turn.
    mount["height_m"]: the designed height, which gives the scale. Returns (mount values, report)."""
    K, dist = np.asarray(K, float), np.asarray(dist, float)
    base, rel0 = poses[0], []
    for p in poses:      # robot pose in the frame of the first picture
        c, s = math.cos(base[2]), math.sin(base[2])
        d = np.subtract(p, base)
        rel0.append((c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]))
    rel0 = np.array(rel0)
    n, f = len(rel0), K[0, 0]
    room = _background(images, K, dist)

    def project(R, t, rel, x, y):
        dx, dy, co, si = x - rel[:, 0], y - rel[:, 1], np.cos(rel[:, 2]), np.sin(rel[:, 2])
        P = (np.c_[co * dx + si * dy, -si * dx + co * dy, np.zeros(len(rel))] - t) @ R
        z = np.maximum(P[:, 2], 0.03)
        return K[0, 0] * P[:, 0] / z + K[0, 2], K[1, 1] * P[:, 1] / z + K[1, 2], z

    def cam(H, pitch, yaw):
        return camera_mount({**mount, "height_m": H, "pitch_deg": pitch, "yaw_deg": yaw, "roll_deg": roll})

    # which coloured patch is the cube: it must move and grow the way something on the floor does
    guesses = []
    for colour in colours:
        feet = []            # per picture: (middle, lowest row, width) of every candidate, without lens distortion
        for img in images:
            b = np.array(blobs(img, colour)[:12], float).reshape(-1, 4)
            if len(b):
                m = cv2.undistortPoints(np.c_[(b[:, 0] + b[:, 2] - 1) / 2, b[:, 3] - 0.5][:, None], K, dist, P=K)[:, 0]
                b = np.c_[m, b[:, 2] - b[:, 0], b]
            feet.append(b.reshape(-1, 7))
        for u, v, wide in feet[0][:, :3]:
            top = None
            for H in mount["height_m"] * np.array([0.6, 0.8, 1.0, 1.25, 1.6]):       # stands for wheels that read too much or too little
                for pitch in (tilt - 0.7, tilt, tilt + 0.7):
                    R, t = cam(H, pitch, 0)
                    d = R @ np.array([(u - K[0, 2]) / f, (v - K[1, 2]) / K[1, 1], 1.0])
                    if d[2] > -0.02:
                        continue
                    x, y = t[:2] + d[:2] * H / -d[2]
                    if not 0.15 < x < 1.6:
                        continue
                    qu, qv, z = project(R, t, rel0, x, y)
                    pick, miss = [], 0.0
                    for i, c in enumerate(feet):
                        if not len(c):
                            pick.append(None); miss += 90; continue
                        e = np.hypot(c[:, 0] - qu[i], 1.5 * (c[:, 1] - qv[i])) + 40 * np.abs(np.log(c[:, 2] / wide * z[i] / z[0]))
                        k = int(e.argmin())
                        pick.append(c[k] if e[k] < 90 else None)
                        miss += min(e[k], 90.0)
                    if top is None or miss < top[0]:
                        top = miss, colour, pick, (H, pitch, 0.0, x, y)
            if top and sum(p is not None for p in top[2]) >= max(5, n - 1):
                guesses.append(top)
    if not guesses:
        raise Failed("The cube was not visible all the time. Put it on the floor about 50 cm in front of the camera, in the middle of the picture")

    unit = np.array([0.025, 0.025, math.radians(2.5)])      # wheels slip between pictures
    k = 3 * (n - 1)
    low, high = np.r_[0.02, -40, -20, 0.1, -1, 0.4, -np.full(k, 9.0)], np.r_[0.6, 50, 20, 2.0, 1, 2.5, np.full(k, 9.0)]
    grip = lambda q: np.array([q, q, 1.0])          # share of the wheels' distance that was really driven
    best = None
    for _, colour, pick, p0 in sorted(guesses, key=lambda g: g[0])[:4]:
        seen = np.array([p is not None for p in pick])
        uv = np.array([p if p is not None else (0, 0, 1, 0, 0, 0, 0) for p in pick], float)

        def cost(p):
            rel = rel0 * grip(p[5]) + np.vstack([np.zeros(3), p[6:].reshape(-1, 3) * unit])
            R, t = cam(*p[:3])
            _, qv, z = project(R, t, rel, p[3], p[4])
            size = np.median((uv[:, 2] * z)[seen]) / f
            qu, _, zm = project(R, t, rel, p[3] + size / 2, p[4])       # the middle of the patch is the middle of the cube
            grow = np.log(uv[:, 2] * zm)[seen]
            out = [(qu - uv[:, 0])[seen] / 2.0, (qv - uv[:, 1])[seen], (grow - grow.mean()) / 0.06,
                   [p[2] / 2, (p[1] - tilt) / 0.3, math.log(p[0] / mount["height_m"]) / 0.07, math.log(p[5]) / 0.15], p[6:]]
            for i, j, A, B in room:
                Ri, Rj = rot_z(rel[i, 2]) @ R, rot_z(rel[j, 2]) @ R
                ci, cj = np.r_[rel[i, :2], 0] + rot_z(rel[i, 2]) @ t, np.r_[rel[j, :2], 0] + rot_z(rel[j, 2]) @ t
                tr = Rj.T @ (ci - cj)
                tr = tr / (np.linalg.norm(tr) + 1e-9)
                E = np.array([[0, -tr[2], tr[1]], [tr[2], 0, -tr[0]], [-tr[1], tr[0], 0]]) @ Rj.T @ Ri
                a, b = A @ E.T, B @ E
                e = f * np.einsum("ij,ij->i", B, a) / np.sqrt(a[:, 0]**2 + a[:, 1]**2 + b[:, 0]**2 + b[:, 1]**2 + 1e-12)
                out.append(e / np.sqrt(1 + (e / 2)**2) * math.sqrt(15 / len(e)))      # wrong matches count little
            return np.concatenate([np.ravel(o) for o in out])

        r = least_squares(cost, np.r_[p0, 1.0, np.zeros(k)], bounds=(low, high), x_scale=np.r_[0.02, 1, 2, 0.05, 0.05, 0.1, np.ones(k)], max_nfev=40)
        H, pitch, yaw, x, y = r.x[:5]
        slip = np.vstack([np.zeros(3), r.x[6:].reshape(-1, 3)])
        sd = np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac)))
        # proof: seen from every place, the cube must stand on the same spot
        rel, (R, t), spots = rel0 * grip(r.x[5]) + slip * unit, cam(H, pitch, yaw), []
        for (px, py, a), (u, v) in zip(rel[seen], uv[seen, :2]):
            d = R @ np.array([(u - K[0, 2]) / f, (v - K[1, 2]) / K[1, 1], 1.0])
            q = t[:2] + d[:2] * H / max(-d[2], 1e-3)
            spots.append((px + math.cos(a) * q[0] - math.sin(a) * q[1], py + math.sin(a) * q[0] + math.cos(a) * q[1]))
        off = float(np.linalg.norm(np.array(spots) - np.median(spots, 0), axis=1).max())
        worst = float(np.abs(slip).max())
        size = float(np.median([uv[i, 2] * math.hypot(q[0] - rel[i, 0] - t[0], q[1] - rel[i, 1]) / f for i, q in zip(np.flatnonzero(seen), spots)]))
        proven = off <= 0.035 and worst <= 3 and 0.65 < r.x[5] < 1.5 and 0.012 < size < 0.10
        if best is None or (not proven, r.cost) < best[0]:
            report = {"colour": colour, "seen": int(seen.sum()), "off_cm": round(off * 100, 1), "height_sd": round(float(sd[0] / H), 3),
                      "slip": round(worst, 1), "grip": round(float(r.x[5]), 2), "room": len(room), "size_cm": round(size * 100, 1), "cube": [round(float(x), 2), round(float(y), 2)]}
            best = (not proven, r.cost), report, (H, pitch, yaw, sd[0] / H, off), uv

    (bad, _), report, (H, pitch, yaw, sd, off), uv = best
    if bad:
        raise Failed(f"The cube and the wheels do not agree ({off * 100:.0f} cm apart). Did a wheel slip, was the cube touched, or does W not drive towards what the camera sees?")
    if sd > 0.08 or abs(yaw) > 15:
        raise Failed("The camera's height could not be measured well enough. Turn on more light")
    return {"height_m": round(float(H), 4), "pitch_deg": round(float(pitch), 2), "yaw_deg": round(float(yaw), 2), "roll_deg": round(float(roll), 2)}, {**report, "found": uv}


# ----- obstacle distances -----
def check_depth(images, depths, found, K, mount):
    """Median ratio of the depth picture's distance to the cube's true one, or None if it cannot be told.
    found: per picture the cube's foot (u, v), width and box from solve_mount."""
    R, t = camera_mount(mount)
    ratios = []
    for img, d, (u, v, wide, x0, y0, x1, y1) in zip(images, depths, found):
        h, w = d.shape
        k4 = np.array(K, float)
        k4[0] *= w / img.shape[1]
        k4[1] *= h / img.shape[0]
        fit = FloorFit()
        ray = R @ np.array([(u - K[0][2]) / K[0][0], (v - K[1][2]) / K[1][1], 1.0])
        if x1 <= x0 or ray[2] > -0.01 or not fit.update(d, k4, R, t, 0.0):
            continue
        sx, sy = w / img.shape[1], h / img.shape[0]
        patch = fit.apply(d)[int((0.7 * y0 + 0.3 * y1) * sy):int((0.3 * y0 + 0.7 * y1) * sy) + 1,
                             int((0.7 * x0 + 0.3 * x1) * sx):int((0.3 * x0 + 0.7 * x1) * sx) + 1]
        ratios.append(float(np.median(patch) / (t[2] / -ray[2])))       # distance along the camera's axis
    return round(float(np.median(ratios)), 2) if len(ratios) >= 4 else None


def main(path):
    """Runs in its own process, so that the long calculation never delays the STOP button."""
    z = np.load(path)
    images, poses, cfg = list(z["images"]), z["poses"], json.loads(str(z["cfg"]))
    n, colour = int(z["near"]), str(z["colour"])
    size = images[0].shape[1::-1]
    out = {}
    try:
        ring = slice(n - 1, None)      # from the last picture before the turn until the first view is back
        K, dist, out["lens_report"] = solve_lens([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in images[ring]],
                                                 np.unwrap(poses[ring, 2]), size, cfg["forward_m"], size[0] / 2 / math.tan(math.radians(35)))
        out["lens"] = {"K": K.tolist(), "dist": dist.tolist(), "size": size, "rms": out["lens_report"]["error_px"]}
        mount, rep = solve_mount(images[:n], poses[:n], K, dist, cfg, [colour], out["lens_report"]["pitch"], out["lens_report"]["roll"])
        found = rep.pop("found")
        out["mount"], out["mount_report"] = mount, rep
        mount["depth_ratio"] = check_depth(images[:n], z["depths"], found, K, {**cfg, **mount})
    except Failed as e:
        out["failed"] = str(e)
    print("RESULT " + json.dumps(out, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
