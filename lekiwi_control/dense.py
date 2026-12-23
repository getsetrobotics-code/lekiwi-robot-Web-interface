"""Dense coloured 3D map: depth pictures fused into one surface (TSDF, as in KinectFusion).

Depth Anything 3 Metric gives each keyframe a depth picture in metres. This camera sits only 7 cm above the floor, a view
the network misjudges in a regular way (near things too far, far things too near), so its depth goes through a curve that
is read off the floor, whose true distance is known. Then the views are adjusted until they agree where they overlap, and
fused. Every view hangs on a SLAM keyframe, so the surface follows when the SLAM corrects its poses. Each view also
clears the space it can see through, which removes smears behind objects and people who walked away.
"""
import json
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

W, H = 320, 240                  # size of the stored depth and colour pictures
NW, NH = 504, 378                # size the network sees
FAR, VOXEL, TOP = 2.5, 0.025, 1.6
GROUP = 4                        # keyframes per network run
GAIN, NEAR_GAIN = 1.31, 1.12     # measured on the real robot: a standing person at 2 to 4 m, the cube at 0.3 to 0.6 m
HERE = Path(__file__).parent
log = logging.getLogger("lekiwi")


class Net:
    """Depth Anything 3 Metric Large (Apache 2.0), from da3/."""

    def __init__(self, folder=HERE / "da3"):
        import torch
        for p in (folder / "repo/src", folder / "deps"):
            if str(p) not in sys.path:
                sys.path.append(str(p))
        from depth_anything_3.cfg import create_object
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        self.t = torch
        net = create_object(OmegaConf.create(json.loads((folder / "METRIC/config.json").read_text())["config"]))
        net.load_state_dict({k.removeprefix("model."): v for k, v in load_file(folder / "METRIC/model.safetensors").items()})
        net.backbone.to(torch.bfloat16)
        self.net = net.cuda().eval()

    def __call__(self, pic, K):
        """pic: NW x NH BGR without lens distortion, K for 640 x 480. Depth in the network's own metres, W x H."""
        t = self.t
        x = ((cv2.cvtColor(pic, cv2.COLOR_BGR2RGB) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)
        with t.inference_mode(), t.autocast("cuda", t.bfloat16):
            d = self.net(t.from_numpy(x).float().cuda()[None, None]).depth[0, 0].float().cpu().numpy()
        k = small_K(K, NW, NH)
        return cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST) * (k[0, 0] + k[1, 1]) / 600


def small_K(K, w=W, h=H):
    k = np.array(K, float)
    k[0] *= w / 640
    k[1] *= h / 480
    return k


def rays(K):
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).astype(np.float32)


def world(pose, R_bc, t_bc):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return Rz @ R_bc, Rz @ t_bc + [pose[0], pose[1], 0]


def floor_at(cam, q):
    """Depth at which each ray meets the floor (very far above the horizon)."""
    R, c = cam
    dz = q @ R[2]
    return np.where(dz < -0.02, -c[2] / np.minimum(dz, -0.02), 1e3).astype(np.float32)


EDGES = np.geomspace(0.13, 1.3, 11)


def floor_curve(d, cam, q):
    """log network depth -> log true depth, read off the visible floor. None when too little of it is in view."""
    f, X, Y = floor_at(cam, q), [], []
    for lo, hi in zip(EDGES, EDGES[1:]):
        m = (f > lo) & (f < hi) & (d > 0)
        if m.sum() < 150:
            continue
        h, b = np.histogram(np.log(d[m]), 60)
        h = np.convolve(h, np.ones(5), "same")
        k = np.flatnonzero(h > 0.5 * h.max())[-1]          # things on the floor are nearer than it: take the furthest peak
        X.append(b[k] + (b[1] - b[0]) / 2)
        Y.append(math.log(math.sqrt(lo * hi)))
    if len(X) < 5 or X[-1] - X[0] < 0.3:
        return None
    return np.maximum.accumulate(np.array(X)) + 1e-3 * np.arange(len(X)), np.array(Y)


USUAL = np.log([0.42, 0.55, 0.75, 0.97, 1.18]), np.log([0.15, 0.25, 0.42, 0.68, 1.05])      # typical curve of the real robot


def correct(d, curve):
    X, Y = curve
    x = np.log(np.maximum(d, 1e-3))
    s = np.clip((Y[-1] - Y[0]) / (X[-1] - X[0]), 2, 3)
    y = np.where(x > X[-1], Y[-1] + s * (x - X[-1]), np.where(x < X[0], Y[0] + s * (x - X[0]), np.interp(x, X, Y)))
    return np.minimum(np.exp(y) * NEAR_GAIN, GAIN * d).astype(np.float32)


def clean(depth, skip=None):
    """Zero where the depth should not be trusted."""
    d = depth.astype(np.float32).copy()
    inv = 1 / np.maximum(d, 0.05)                            # flat surfaces are straight lines in 1 / depth, also the floor
    bend = [np.abs(np.roll(inv, 2, a) + np.roll(inv, -2, a) - 2 * inv) for a in (0, 1)]
    rim = np.maximum(*bend) > 0.10 * inv                     # between an object and what is behind it
    rim[:2], rim[-2:], rim[:, :2], rim[:, -2:] = True, True, True, True
    near = (d < 0.28)                                        # the robot's own gripper and cables
    near[H * 2 // 3:] &= d[H * 2 // 3:] < 0.12
    near = cv2.dilate(near.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    d[rim | near | (d > FAR + 0.5)] = 0
    if skip is not None:
        d[skip] = 0
    return d


def agree(depths, cams, K, marks=None, neighbours=6):
    """(a, b) per view for 1/depth' = a/depth + b, so that overlapping views agree and the floor stays at height zero.
    marks: per view (pixel, depth) of landmarks the SLAM measured from several places; they hold the far parts in place.
    Also the typical disagreement before and after."""
    n, qf = len(depths), rays(K)
    q = qf[::6, ::6].reshape(-1, 3)
    pairs, known = [], []
    look, at = np.array([c[0][:, 2] for c in cams]), np.array([c[1] for c in cams])
    for i in range(n):
        d = depths[i][::6, ::6].reshape(-1)
        f = floor_at(cams[i], q)
        m = (d > 0) & (f < 2.0) & (np.abs(np.log(np.maximum(d, 1e-3) / f)) < 0.12)
        if m.sum() > 30:
            k = np.flatnonzero(m)[::max(1, m.sum() // 150)]
            known.append((i, d[k], f[k], 0.03, 1 / 15))
        if marks is not None and len(marks[i][0]) >= 5:
            uv, z = marks[i]
            u, v = np.clip(uv.T.astype(int), 0, [[W - 1], [H - 1]])
            e = depths[i][v, u]
            ok = (e > 0) & (np.abs(np.log(np.maximum(e, 1e-3) / z)) < 0.5)
            if ok.sum() >= 5:
                known.append((i, e[ok], z[ok], 0.05, min(1.0, 40 / ok.sum()) / 4))
        gap = np.linalg.norm(at - at[i], axis=1) + 1.2 * np.arccos(np.clip(look @ look[i], -1, 1))
        m = d > 0
        X = (q[m] * d[m, None]) @ cams[i][0].T + cams[i][1]
        for j in np.argsort(gap)[1:neighbours + 1]:
            if gap[j] > 1.6:
                continue
            Y = (X - cams[j][1]) @ cams[j][0]
            z = np.maximum(Y[:, 2], 1e-3)
            u, v = (K[0, 0] * Y[:, 0] / z + K[0, 2]).astype(int), (K[1, 1] * Y[:, 1] / z + K[1, 2]).astype(int)
            ok = (z > 0.2) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            e = np.zeros(len(z), np.float32)
            e[ok] = depths[j][v[ok], u[ok]]
            ok &= (e > 0) & (np.abs(np.log(np.maximum(e, 1e-3) / z)) < 0.5)
            if ok.sum() > 40:
                k = np.flatnonzero(ok)[::max(1, ok.sum() // 150)]
                pairs.append((i, int(j), d[m][k], z[k], e[k]))
    ab = np.tile([1.0, 0.0], (n, 1))
    if not pairs:
        return ab, 0.0, 0.0

    def off(ab):
        return float(np.median(np.abs(np.concatenate(
            [np.log((ab[i, 0] / d + ab[i, 1]) * d / z) - np.log(ab[j, 0] / e + ab[j, 1]) for i, j, d, z, e in pairs]))))
    before = off(ab)
    for _ in range(8):
        A, g = np.diag(np.tile([1 / 0.05**2, 1 / 0.03**2], n)), ((ab - [1, 0]) / [0.05**2, 0.03**2]).ravel()
        for i, j, d, z, e in pairs:
            pi, pj = ab[i, 0] / d + ab[i, 1], ab[j, 0] / e + ab[j, 1]
            r = np.log(pi * d / z) - np.log(pj)
            w = 1 / (1 + (r / 0.05) ** 2) / 0.05**2 / 15
            J = np.stack([1 / d / pi, 1 / pi, -1 / e / pj, -1 / pj], 1)
            ix = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
            A[np.ix_(ix, ix)] += (J * w[:, None]).T @ J
            g[ix] += (J * w[:, None]).T @ r
        for i, d, f, sig, much in known:
            p = ab[i, 0] / d + ab[i, 1]
            r = np.log(p * f)
            w = much / (1 + (r / sig) ** 2) / sig**2
            J = np.stack([1 / d / p, 1 / p], 1)
            A[2 * i:2 * i + 2, 2 * i:2 * i + 2] += (J * w[:, None]).T @ J
            g[2 * i:2 * i + 2] += (J * w[:, None]).T @ r
        step = np.clip(np.linalg.solve(A, -g).reshape(n, 2), -0.2, 0.2)
        ab = np.clip(ab + step, [0.7, -0.15], [1.4, 0.15])
        if np.abs(step).max() < 1e-4:
            break
    return ab, before, off(ab)


def fuse(depths, pics, cams, ab, K, torch, dev="cuda", voxel=VOXEL):
    """Signed distance, weight and colour per voxel, the corner of the grid, and the voxel size used."""
    t = torch
    at = np.array([c[1] for c in cams])
    lo, hi = np.r_[at[:, :2].min(0) - FAR, -0.10], np.r_[at[:, :2].max(0) + FAR, TOP]
    while np.prod((hi - lo) / voxel) > 12e6:         # keeps graphics memory below about 300 MB
        voxel *= 1.15
    N = [int(v) for v in np.ceil((hi - lo) / voxel)]
    D, Wt = t.zeros(N, device=dev).view(-1), t.zeros(N, device=dev).view(-1)
    C, Cw, q = t.zeros((len(D), 3), device=dev), t.zeros_like(D), rays(K)
    g = [t.arange(N[a], device=dev, dtype=t.float32) * voxel + float(lo[a]) + voxel / 2 for a in range(3)]
    for d, pic, cam, (a, b) in zip(depths, pics, cams, ab):
        R, c = cam
        d = np.where(d > 0, 1 / np.maximum(a / np.maximum(d, 1e-3) + b, 0.2), 0).astype(np.float32)
        d[d > FAR] = 0                                # further away it is not exact enough: wait until the robot comes nearer
        d = np.minimum(d, floor_at(cam, q))          # nothing is below the floor: reflections in it are floor
        s = [slice(*(int(np.clip((c[k] + e * FAR - lo[k]) / voxel, 0, N[k])) for e in (-1, 1))) for k in (0, 1)]
        X, Y, Z = t.meshgrid(g[0][s[0]] - float(c[0]), g[1][s[1]] - float(c[1]), g[2] - float(c[2]), indexing="ij")
        z = X * float(R[0, 2]) + Y * float(R[1, 2]) + Z * float(R[2, 2])
        i = (z > 0.2).nonzero(as_tuple=True)
        X, Y, Z, z = X[i], Y[i], Z[i], z[i]
        u = ((X * float(R[0, 0]) + Y * float(R[1, 0]) + Z * float(R[2, 0])) / z * float(K[0, 0]) + float(K[0, 2])).long()
        v = ((X * float(R[0, 1]) + Y * float(R[1, 1]) + Z * float(R[2, 1])) / z * float(K[1, 1]) + float(K[1, 2])).long()
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        flat = (((i[0] + s[0].start) * N[1] + i[1] + s[1].start) * N[2] + i[2])[ok]
        u, v, z = u[ok], v[ok], z[ok]
        e = t.as_tensor(d, device=dev)[v, u]
        sd = (e - z) / (0.04 + 0.025 * e)
        ok = (e > 0) & (sd > -1)
        sd, e, flat, u, v = sd[ok].clamp(max=1), e[ok], flat[ok], u[ok], v[ok]
        w = 1 / (0.3 + e) ** 3                       # near depth is far more exact
        old = Wt[flat]
        D[flat] = (D[flat] * old + sd * w) / (old + w)
        cw, had = (w * (sd.abs() < 1))[:, None], Cw[flat][:, None]
        col = t.as_tensor(pic[..., ::-1].copy(), device=dev)[v, u].float()
        C[flat] = (C[flat] * had + col * cw) / (had + cw).clamp(min=1e-9)
        Cw[flat] = (had + cw)[:, 0]
        Wt[flat] = old + w
    return D.view(N), t.where(Cw > 0, Wt, 0 * Wt).view(N), C.view(*N, 3), lo, voxel     # surface only where some view really saw it


def surface(D, Wt, C, lo, voxel, torch, min_weight=0.1):
    """Points where the signed distance changes sign: exact to a fraction of a voxel."""
    t, P, Q = torch, [], []
    for ax in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        i = ((D[a] * D[b] < 0) & (t.minimum(Wt[a], Wt[b]) > min_weight) & (D[a].abs() < 0.9) & (D[b].abs() < 0.9)).nonzero()
        f, g = D[a][i[:, 0], i[:, 1], i[:, 2]], D[b][i[:, 0], i[:, 1], i[:, 2]]
        p = i.float() + 0.5
        p[:, ax] += f / (f - g)
        P.append(p * voxel + t.as_tensor(lo, dtype=t.float32, device=D.device))
        Q.append(C[i[:, 0], i[:, 1], i[:, 2]])
    P, Q = t.cat(P).cpu().numpy(), t.cat(Q).cpu().numpy()
    return P, np.clip(Q, 0, 255).astype(np.uint8)


def tidy(P, Q, voxel, floor=0.03, near=9):
    """Flat floor, one point per voxel, no lonely specks."""
    if not len(P):
        return P, Q
    from scipy.spatial import cKDTree
    P = P.copy()
    P[P[:, 2] < floor, 2] = 0
    k = np.round(P / voxel).astype(np.int64)
    i = np.unique(k @ [1, 100003, 100003 * 10007], return_index=True)[1]
    P, Q = P[i], Q[i]
    ok = cKDTree(P).query_ball_point(P, 2.5 * voxel, return_length=True) >= near
    return P[ok], Q[ok]


def landmarks(slam, k, at):
    """What the SLAM measured in keyframe k by seeing it from several places: (pixel in W x H, depth)."""
    i = np.flatnonzero(k.pts >= 0)
    p = k.pts[i]
    first = at[slam.ref[p]]          # where the landmark was seen first
    ok = slam.alive[p] & (slam.seen[p] >= 3) & (~slam.from_depth[p] | (np.hypot(*(first - k.pose[:2]).T) > 0.12))
    z = slam.project(k.pose, slam.P[p[ok]])[1]
    return k.uv[i[ok]][z > 0.2] * [W / 640, H / 480], z[z > 0.2]


def view_depth(net, pic, cam, K, skip=None, last=None):
    """Finished depth picture (metres, 0 = unknown) of one keyframe, and the curve used. last: curve of the view before."""
    q, d = rays(small_K(K)), net(pic, K)
    own = floor_curve(d, cam, q)
    curve = own or last or USUAL
    e, f = correct(d, curve), floor_at(cam, q)
    floor = (f < FAR) & (e > 0.8 * f)                       # on or "below" the floor: this distance is known exactly
    e[floor] = f[floor]
    return clean(e, skip), curve


def floor_layer(depths, pics, cams, ab, K, lo, shape, voxel, reach=2.2):
    """The floor, as points at height zero. The fusion cannot find it: this camera is so low that it sees the floor edge-on."""
    x, y = (lo[a] + voxel * (np.arange(shape[a]) + 0.5) for a in (0, 1))
    votes, seen, col = np.zeros(shape[:2], np.float32), np.zeros(shape[:2], np.float32), np.zeros((*shape[:2], 3), np.float32)
    for d, pic, (R, c), (a, b) in zip(depths, pics, cams, ab):
        s = tuple(slice(*(int(np.clip((c[k] + e * reach - lo[k]) / voxel, 0, shape[k])) for e in (-1, 1))) for k in (0, 1))
        X, Y = np.meshgrid(x[s[0]] - c[0], y[s[1]] - c[1], indexing="ij")
        P = np.stack([X, Y, np.full_like(X, -c[2])], -1) @ R
        z = np.maximum(P[..., 2], 1e-3)
        u, v = K[0, 0] * P[..., 0] / z + K[0, 2], K[1, 1] * P[..., 1] / z + K[1, 2]
        ok = (P[..., 2] > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (np.hypot(X, Y) < reach)
        i = np.nonzero(ok)
        u, v, z = u[i].astype(int), v[i].astype(int), z[i]
        e = d[v, u]
        m = e > 0
        e = 1 / np.maximum(a / np.maximum(e, 1e-3) + b, 0.2)
        on = m & (e > 0.92 * z)                       # nothing stands in front of this piece of floor
        i, w = (s[0].start + i[0], s[1].start + i[1]), 1 / (0.3 + z) ** 2
        seen[i] += w * m
        votes[i] += w * on
        col[i] += (w * on)[:, None] * pic[v, u, ::-1]
    i = np.nonzero((votes > 0.3) & (votes > 0.6 * seen))
    return np.stack([x[i[0]], y[i[1]], np.zeros(len(i[0]))], 1).astype(np.float32), np.clip(col[i] / votes[i][:, None], 0, 255).astype(np.uint8)


def build(depths, pics, cams, K, torch, marks=None, dev="cuda"):
    """All views -> points (n, 3), RGB colours (n, 3), numbers about the result."""
    ab, before, after = agree(depths, cams, K, marks)
    D, Wt, C, lo, voxel = fuse(depths, pics, cams, ab, K, torch, dev)
    P, Q = surface(D, Wt, C, lo, voxel, torch)
    ok = P[:, 2] > 0.03
    F, G = floor_layer(depths, pics, cams, ab, K, lo, D.shape, voxel)
    P, Q = tidy(np.vstack([P[ok], F]), np.vstack([Q[ok], G]), voxel)
    return P, Q, {"before": before, "after": after, "voxel": voxel}


class Cloud(threading.Thread):
    """Builds the dense map in the background from the pictures the SLAM keeps."""
    NEED = 1.3e9             # free graphics memory needed to start
    MOST = 240               # views kept

    def __init__(self):
        super().__init__(daemon=True)
        self.lock, self.on, self.busy = threading.Lock(), True, lambda: False      # busy: the robot is driving itself
        self.text, self.error, self.id, self.n, self.data, self.P, self.Q = "starting", None, 0, 0, b"", None, None
        self.net, self.ms = None, 0.0
        self.reset()

    def reset(self):
        with self.lock:
            self.run_id = getattr(self, "run_id", 0) + 1
            self.new, self.views, self.job, self.want, self.t_new = [], [], None, False, 0.0
            if self.n:
                self.n, self.data, self.P, self.Q, self.id = 0, b"", None, None, self.id + 1

    # called by the SLAM's thread
    def add(self, k, img, K, dist, people):
        """Keep the picture of keyframe k."""
        pic = cv2.resize(cv2.undistort(img, K, dist), (NW, NH), interpolation=cv2.INTER_AREA)
        skip = None
        if people:
            skip = np.zeros((H, W), bool)
            for x0, y0, x1, y1 in people:
                skip[max(0, int(y0 * H / 480) - 6):int(y1 * H / 480) + 7, max(0, int(x0 * W / 640) - 8):int(x1 * W / 640) + 9] = True
        with self.lock:
            self.new.append({"k": k, "pic": pic, "skip": skip})
            self.t_new = time.monotonic()

    def feed(self, slam):
        """Hand over the present keyframe positions and landmarks when the builder asked for them."""
        if not self.want:
            return
        at = np.array([k.pose[:2] for k in slam.kfs])
        with self.lock:
            ks = [v["k"] for v in self.views + self.new]
            self.job = {"cams": {k: world(slam.kfs[k].pose, slam.R_bc, slam.t_bc) for k in ks},
                        "marks": {k: landmarks(slam, slam.kfs[k], at) for k in ks}, "K": slam.K.copy()}
            self.want = False

    # the builder
    def ask(self, run):
        """Fresh positions from the SLAM, or None if it was reset or switched off meanwhile."""
        self.job, self.want, t = None, True, time.monotonic()
        while self.job is None and time.monotonic() - t < 3 and run == self.run_id:
            time.sleep(0.02)
        return self.job if run == self.run_id else None

    def run(self):
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 12)      # this thread only: driving comes first
        rest = 0.2
        while True:
            time.sleep(rest)
            rest = 0.2
            with self.lock:
                n, wait, run = len(self.new), time.monotonic() - self.t_new, self.run_id
                ready = self.on and (n >= GROUP or (n and (wait > 4 or not self.views)))      # the first picture at once, so that there is something to see
            if not ready:
                continue
            t = time.monotonic()
            try:
                self.step(run)
                self.error = None
                rest = min(8.0, (6 if self.busy() else 2) * (time.monotonic() - t))     # leave most of the time to obstacle detection
            except Exception as e:
                log.exception("dense map")
                self.error = "not enough free graphics memory" if "out of memory" in str(e) else str(e)[:120]
                time.sleep(5)
            finally:
                if self.net:
                    self.net.t.cuda.empty_cache()

    def step(self, run):
        if self.net is None:
            import torch
            if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < self.NEED:
                raise RuntimeError("out of memory")
            self.text = "loading the depth model"
            self.net = Net()
        job = self.ask(run)
        if job is None:
            return
        t0, was = time.monotonic(), self.text
        with self.lock:
            new, last = self.new[:GROUP], self.views[-1]["curve"] if self.views else None
        new = [v for v in new if v["k"] in job["cams"]]
        if not new:
            return
        self.text = "building"
        for v in new:
            v["depth"], v["curve"] = view_depth(self.net, v["pic"], job["cams"][v["k"]], job["K"], v["skip"], last)
            last = v["curve"]
        with self.lock:
            if run != self.run_id:
                return
            self.new = [v for v in self.new if not any(v is w for w in new)]
            for v in new:
                v["small"] = cv2.resize(v.pop("pic"), (W, H), interpolation=cv2.INTER_AREA)
                self.views.append(v)
            self.thin(job["cams"])
            views, more = list(self.views), len(self.new) >= GROUP
        self.ms, self.text = (time.monotonic() - t0) * 1e3, was
        if not views or (more and self.n):       # catch up first, then draw
            return
        P, Q, info = build([v["depth"] for v in views], [v["small"] for v in views], [job["cams"][v["k"]] for v in views],
                           small_K(job["K"]), self.net.t, [job["marks"][v["k"]] for v in views])
        with self.lock:
            if run != self.run_id:
                return
            self.P, self.Q, self.n = P, Q, len(P)
            self.data = np.round(P * 1000).clip(-32767, 32767).astype("<i2").tobytes() + Q.tobytes()
            self.id += 1
            self.text = (f"{len(P)} points from {len(views)} views, which agree to {info['after'] * 100:.0f}%" if len(views) > 4 else
                         f"{len(P)} points from the first {len(views)} view{'s' * (len(views) > 1)}. Turn or drive the robot to see more")

    def thin(self, cams):
        """Drop older views that a newer one from the same place replaces, and the oldest beyond the limit."""
        keep = []
        for v in reversed(self.views):
            R, c = cams[v["k"]]
            if any(np.linalg.norm(cams[w["k"]][1] - c) < 0.06 and cams[w["k"]][0][:, 2] @ R[:, 2] > 0.99 for w in keep):
                continue
            keep.append(v)
        self.views = keep[:self.MOST][::-1]

    def ply(self):
        """The map as a binary PLY file, coloured, for MeshLab, CloudCompare or Blender."""
        with self.lock:
            P, Q = self.P, self.Q
        if P is None or not len(P):
            return None
        a = np.empty(len(P), [("p", "<f4", 3), ("c", "u1", 3)])
        a["p"], a["c"] = P, Q
        return (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n" + "".join(f"property float {c}\n" for c in "xyz")
                + "".join(f"property uchar {c}\n" for c in ("red", "green", "blue")) + "end_header\n").encode() + a.tobytes()
