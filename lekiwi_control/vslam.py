"""Planar visual SLAM for LeKiwi: one camera plus wheel odometry.

The robot moves on a flat floor, so a pose is (x, y, yaw). Wheel odometry predicts the
motion and gives metric scale; ORB landmarks correct it. Keyframes are refined with a
windowed bundle adjustment, and revisited places close loops through a pose graph.
World/base axes: x forward, y left, z up. Camera axes: x right, y down, z forward.
"""
import math

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def between(a, b):
    """Pose of b seen from a."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def camera_mount(cfg):
    """Rotation and position of the camera in the robot base frame."""
    p, y, r = (math.radians(cfg.get(k, 0.0)) for k in ("pitch_deg", "yaw_deg", "roll_deg"))
    r0 = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])
    ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return rot_z(y) @ ry @ rx @ r0, np.array([cfg["forward_m"], cfg["left_m"], cfg["height_m"]], float)


def edge_sigma(rel, pos=0.003, yaw=0.01, k=0.05):
    d = math.hypot(rel[0], rel[1])
    return np.array([pos + k * d + 0.02 * abs(rel[2])] * 2 + [yaw + k * abs(rel[2]) + 0.02 * d])


class Keyframe:
    def __init__(self, pose, odom, uv, octave, desc, pts):
        self.pose, self.odom = pose.copy(), odom.copy()
        self.uv, self.octave, self.desc, self.pts = uv, octave, desc, pts
        self.z = np.full(len(uv), np.nan)   # uncorrected depth of each feature


class PlanarSlam:
    def __init__(self, K, dist, mount):
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float)
        self.R_bc, self.t_bc = camera_mount(mount)
        self.tilt_kfs, self.R_cfg, self.tilt_range = 0, self.R_bc.copy(), 15.0
        self.orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.bfx = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        self.scale_range = 0.5, 2.0
        self.depth_scale, self.ratios = 1.0, []   # corrects the depth pictures, learned from the wheels
        self.reset()

    def set_mount(self, mount, tilt_range):
        self.R_bc, self.t_bc = camera_mount(mount)
        self.tilt_kfs, self.R_cfg, self.tilt_range = 0, self.R_bc.copy(), tilt_range

    def reset(self):
        self.pose = np.zeros(3)
        self.last_odom = None
        self.kfs, self.loops = [], []
        self.P = np.zeros((0, 3))
        self.D = np.zeros((0, 32), np.uint8)
        self.ref = np.zeros(0, int)
        self.seen = np.zeros(0, int)
        self.visible = np.zeros(0, int)
        self.alive = np.zeros(0, bool)
        self.from_depth = np.zeros(0, bool)
        self.status, self.inliers, self.n_features = "starting", 0, 0
        self.travelled = 0.0
        self.draw_uv, self.draw_pts = np.zeros((0, 2)), np.zeros((0, 3))
        self.path = [self.pose.copy()]
        self.blind, self.dirs, self.proposal = 0.0, [], None

    # ---------- geometry ----------
    def project(self, pose, P):
        """Pixels, depth, and points in base and camera frames."""
        Pb = (P - [pose[0], pose[1], 0]) @ rot_z(pose[2])
        Pc = (Pb - self.t_bc) @ self.R_bc
        z = np.where(np.abs(Pc[:, 2]) < 1e-6, 1e-6, Pc[:, 2])
        uv = np.stack([self.K[0, 0] * Pc[:, 0] / z + self.K[0, 2],
                       self.K[1, 1] * Pc[:, 1] / z + self.K[1, 2]], 1)
        return uv, Pc[:, 2], Pb, Pc

    def jacobians(self, pose, Pb, Pc):
        """d(uv)/d(pose) (N,2,3) and d(uv)/d(point) (N,2,3)."""
        fx, fy = self.K[0, 0], self.K[1, 1]
        X, Y, Z = Pc.T
        Jc = np.zeros((len(Pc), 2, 3))
        Jc[:, 0, 0], Jc[:, 0, 2] = fx / Z, -fx * X / Z**2
        Jc[:, 1, 1], Jc[:, 1, 2] = fy / Z, -fy * Y / Z**2
        Jb = Jc @ self.R_bc.T
        Jl = Jb @ rot_z(pose[2]).T
        Jp = np.zeros((len(Pc), 2, 3))
        Jp[:, :, :2] = -Jl[:, :, :2]
        Jp[:, :, 2] = Jb[:, :, 0] * Pb[:, 1, None] - Jb[:, :, 1] * Pb[:, 0, None]
        return Jp, Jl

    def world_to_cam(self, pose):
        R = self.R_bc.T @ rot_z(pose[2]).T
        t = -R @ np.array([pose[0], pose[1], 0]) - self.R_bc.T @ self.t_bc
        return R, t

    def optimise_pose(self, pose, P, uv, sigma, prior=None, iters=8):
        """Robust Gauss-Newton on (x, y, yaw). prior = (pose, sigmas)."""
        x = pose.copy()
        for it in range(iters):
            q, z, Pb, Pc = self.project(x, P)
            r = (q - uv) / sigma[:, None]
            e = np.linalg.norm(r, axis=1)
            w = np.where(z > 0.05, 1 / (1 + (e / (4.0 if it < 3 else 2.0)) ** 2), 0)
            Jp, _ = self.jacobians(x, Pb, Pc)
            Jp = Jp / sigma[:, None, None]
            Jp[z <= 0.05] = 0
            H = np.einsum("nai,n,naj->ij", Jp, w, Jp) + 1e-6 * np.eye(3)
            g = np.einsum("nai,n,na->i", Jp, w, np.where(z[:, None] > 0.05, r, 0))
            if prior is not None:
                d = x - prior[0]
                d[2] = wrap(d[2])
                H += np.diag(1 / prior[1] ** 2)
                g += d / prior[1] ** 2
            dx = np.linalg.solve(H, -g)
            x += dx
            x[2] = wrap(x[2])
            if np.abs(dx).max() < 1e-5:
                break
        q, z, _, _ = self.project(x, P)
        return x, (np.linalg.norm((q - uv) / sigma[:, None], axis=1) < 3.0) & (z > 0.05)

    # ---------- features ----------
    def features(self, gray):
        gray = self.clahe.apply(gray)
        kps = sorted(self.orb.detect(gray, None), key=lambda k: -k.response)
        h, w = gray.shape
        cells, keep = {}, []
        for k in kps:  # spread features over the image
            c = (int(k.pt[0] * 8 / w), int(k.pt[1] * 6 / h))
            if cells.get(c, 0) < 24:
                cells[c] = cells.get(c, 0) + 1
                keep.append(k)
        kps, desc = self.orb.compute(gray, keep) if keep else ((), None)
        if desc is None:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, int), np.zeros((0, 32), np.uint8)
        raw = np.array([k.pt for k in kps], np.float64)
        uv = cv2.undistortPoints(raw[:, None], self.K, self.dist, P=self.K)[:, 0]
        return raw, uv, np.array([k.octave for k in kps]), desc

    def local_points(self):
        if not self.kfs:
            return np.zeros(0, int)
        poses = np.array([k.pose for k in self.kfs])
        d = np.hypot(*(poses[:, :2] - self.pose[:2]).T) + 0.7 * np.abs(wrap(poses[:, 2] - self.pose[2]))
        ids = set(np.argsort(d)[:8]) | set(range(max(0, len(self.kfs) - 4), len(self.kfs)))
        idx = np.unique(np.concatenate([self.kfs[i].pts for i in ids]))
        idx = idx[idx >= 0]
        return idx[self.alive[idx]]

    def match_local(self, pose, idx, uv, desc, size, radius):
        q, z, _, _ = self.project(pose, self.P[idx])
        vis = (z > 0.1) & (q[:, 0] > 0) & (q[:, 0] < size[0]) & (q[:, 1] > 0) & (q[:, 1] < size[1])
        idx, q = idx[vis], q[vis]
        if len(idx) == 0 or len(uv) < 2:
            return idx, np.zeros(0, int), np.zeros(0, int)
        d2 = (q[:, None, 0] - uv[None, :, 0]) ** 2 + (q[:, None, 1] - uv[None, :, 1]) ** 2
        best = {}
        for m in self.bf.knnMatch(self.D[idx], desc, k=2, mask=(d2 < radius**2).astype(np.uint8)):
            if not m or m[0].distance > 60 or (len(m) > 1 and m[0].distance > 0.85 * m[1].distance):
                continue
            f = m[0].trainIdx
            if f not in best or m[0].distance < best[f][0]:
                best[f] = (m[0].distance, m[0].queryIdx)
        f = np.array(list(best), int)
        return idx, idx[np.array([best[i][1] for i in f], int)] if len(f) else f, f

    # ---------- main step ----------
    def process(self, gray, odom, depth_fn=None):
        """gray: front image. odom: integrated wheel pose (x, y, yaw) at that image.
        depth_fn: returns a rough metric depth picture of the same view, used for new landmarks."""
        odom = np.asarray(odom, float)
        if self.last_odom is None:
            self.last_odom = odom.copy()
        rel = between(self.last_odom, odom)
        self.last_odom = odom.copy()
        self.travelled += math.hypot(rel[0], rel[1])
        self.blind += math.hypot(rel[0], rel[1])
        pred = compose(self.pose, rel)
        raw, uv, octv, desc = self.features(gray)
        self.n_features = len(uv)
        sigma = 1.2 ** octv
        pts = np.full(len(uv), -1)
        self.inliers, self.draw_uv, self.draw_pts = 0, np.zeros((0, 2)), np.zeros((0, 3))
        idx = self.local_points()
        size = gray.shape[::-1]
        self.pose = pred
        for radius in (25, 70):
            vis, mp, mf = self.match_local(pred, idx, uv, desc, size, radius)
            if len(mf) < 12:
                continue
            x, ok = self.optimise_pose(pred, self.P[mp], uv[mf], sigma[mf],
                                       (pred, edge_sigma(rel, 0.004, 0.004, 0.15)))
            if ok.sum() >= 12 and ok.mean() > 0.4:
                self.pose, self.inliers = x, int(ok.sum())
                pts[mf[ok]] = mp[ok]
                self.visible[vis] += 1
                self.seen[mp[ok]] += 1
                self.draw_uv, self.draw_pts = raw[mf[ok]], self.P[mp[ok]]
                self.blind = 0.0
                break
        moved = between(self.kfs[-1].pose, self.pose) if self.kfs else None
        dist = math.hypot(moved[0], moved[1]) if self.kfs else 0
        weak = self.inliers < 60 and (dist > 0.04 or (moved is not None and abs(moved[2]) > 0.07))
        if not self.kfs or dist > 0.12 or abs(moved[2]) > 0.2 or weak:
            if self.n_features >= 30:
                self.add_keyframe(odom, uv, octv, desc, pts, raw, gray.shape, depth_fn)
        self.status = ("too few features" if self.n_features < 60 else
                       "tracking" if self.inliers >= 12 else
                       "starting" if len(self.kfs) < 3 else "wheel odometry only")
        if math.hypot(*(self.pose - self.path[-1])[:2]) > 0.02:
            self.path.append(self.pose.copy())
            if len(self.path) > 5000:
                self.path = self.path[::2]
        return self.pose

    # ---------- mapping ----------
    def add_keyframe(self, odom, uv, octv, desc, pts, raw, shape, depth_fn):
        self.kfs.append(Keyframe(self.pose, odom, uv, octv, desc, pts))
        n = len(self.kfs) - 1
        self.check_direction(n)
        self.close_loop(n)
        for j in range(n - 1, max(-1, n - 6), -1):
            self.triangulate(n, j)
        if depth_fn is not None:
            self.place_by_depth(n, raw, shape, depth_fn())
            for j in range(n - 1, max(-1, n - 7), -1):
                if self.learn_scale(j, n):
                    break
        if n >= 2:
            self.bundle_adjust(n)
        self.pose = self.kfs[n].pose.copy()
        old = self.alive & (self.ref < n - 4)
        self.alive[old & (self.seen < 3)] = False
        self.alive[old & (self.visible > 20) & (self.seen < 0.15 * self.visible)] = False
        for k in self.kfs[-6:]:
            has = k.pts >= 0
            k.pts[has] = np.where(self.alive[k.pts[has]], k.pts[has], -1)

    def place_by_depth(self, n, raw, shape, depth):
        """New landmarks from estimated depth: works even when the robot only turns."""
        if depth is None:
            return
        k = self.kfs[n]
        f = np.arange(len(k.pts))
        h, w = depth.shape
        c = np.clip((raw[f, 0] * w / shape[1]).astype(int), 1, w - 2)
        r = np.clip((raw[f, 1] * h / shape[0]).astype(int), 1, h - 2)
        around = np.stack([depth[r + i, c + j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        z = around[4]
        ok = (z > 0.3) & (z < 5) & (np.ptp(around, axis=0) < 0.12 * z)   # not on the edge of an object
        k.z[f[ok]] = z[ok]
        ok &= k.pts < 0
        f, z = f[ok], z[ok] * self.depth_scale
        if not len(f):
            return
        Pc = np.stack([(k.uv[f, 0] - self.K[0, 2]) / self.K[0, 0] * z, (k.uv[f, 1] - self.K[1, 2]) / self.K[1, 1] * z, z], 1)
        X = (Pc @ self.R_bc.T + self.t_bc) @ rot_z(k.pose[2]).T + [k.pose[0], k.pose[1], 0]
        k.pts[f] = self.new_points(X, k.desc[f], n, 1)

    def new_points(self, X, desc, ref, seen):
        n0, k = len(self.P), len(X)
        self.P, self.D = np.vstack([self.P, X]), np.vstack([self.D, desc])
        self.ref = np.r_[self.ref, np.full(k, ref)]
        self.seen, self.visible = np.r_[self.seen, np.full(k, seen)], np.r_[self.visible, np.full(k, seen)]
        self.alive = np.r_[self.alive, np.ones(k, bool)]
        self.from_depth = np.r_[self.from_depth, np.full(k, seen == 1)]
        return np.arange(n0, n0 + k)

    def learn_scale(self, a, b):
        """Triangulate with wheel motion only, and compare with the depth pictures."""
        A, B = self.kfs[a], self.kfs[b]
        rel = between(A.odom, B.odom)
        if math.hypot(rel[0], rel[1]) < 0.08 or abs(rel[2]) > 0.35:
            return False
        # position from the wheels, heading from the camera map, which is more exact
        rel[2] = between(A.pose, B.pose)[2]
        fa, fb = np.where(np.isfinite(A.z))[0], np.where(np.isfinite(B.z))[0]
        if len(fa) < 20 or len(fb) < 20:
            return False
        m = np.array([(x.queryIdx, x.trainIdx) for x in self.bfx.match(A.desc[fa], B.desc[fb]) if x.distance < 45])
        if len(m) < 20:
            return False
        ia, ib = fa[m[:, 0]], fb[m[:, 1]]
        Ta, Tb = np.c_[self.world_to_cam(np.zeros(3))], np.c_[self.world_to_cam(rel)]
        X = cv2.triangulatePoints(self.K @ Ta, self.K @ Tb, A.uv[ia].T, B.uv[ib].T)
        X = (X[:3] / np.where(np.abs(X[3]) < 1e-9, 1e-9, X[3])).T
        qa, za, _, Pa = self.project(np.zeros(3), X)
        qb, zb, _, _ = self.project(rel, X)
        ca, cb = -Ta[:, :3].T @ Ta[:, 3], -Tb[:, :3].T @ Tb[:, 3]
        va, vb = X - ca, X - cb
        cos = np.einsum("ij,ij->i", va, vb) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1) + 1e-12)
        ok = ((za > 0.2) & (za < 6) & (zb > 0.1) & (cos < math.cos(math.radians(1.5)))
              & (np.linalg.norm(qa - A.uv[ia], axis=1) < 2) & (np.linalg.norm(qb - B.uv[ib], axis=1) < 2))
        q = za[ok] / A.z[ia[ok]]
        if len(q) < 15 or np.median(np.abs(q - np.median(q))) > 0.2 * np.median(q):
            return False
        self.ratios = (self.ratios + [float(np.median(q))])[-40:]
        if len(self.ratios) >= 3:
            new = float(np.clip(np.median(self.ratios), *self.scale_range))
            if abs(new / self.depth_scale - 1) > 0.02:
                self.rescale(new / self.depth_scale)
                self.depth_scale = new
        return True

    def rescale(self, f):
        """Move landmarks nearer or further along their first line of sight."""
        cams = np.array([-R.T @ t for R, t in (self.world_to_cam(k.pose) for k in self.kfs)])
        by_depth = self.from_depth
        c = cams[self.ref[by_depth]]
        self.P[by_depth] = c + (self.P[by_depth] - c) * f

    def triangulate(self, a, b):
        A, B = self.kfs[a], self.kfs[b]
        fa, fb = np.where(A.pts < 0)[0], np.where(B.pts < 0)[0]
        Ra, ta = self.world_to_cam(A.pose)
        Rb, tb = self.world_to_cam(B.pose)
        ca, cb = -Ra.T @ ta, -Rb.T @ tb
        if np.hypot(*(A.pose - B.pose)[:2]) < 0.04 or len(fa) < 8 or len(fb) < 8:
            return
        m = [(x.queryIdx, x.trainIdx) for x in self.bfx.match(A.desc[fa], B.desc[fb]) if x.distance < 55]
        if not m:
            return
        m = np.array(m)
        ia, ib = fa[m[:, 0]], fb[m[:, 1]]
        ua, ub, sa, sb = A.uv[ia], B.uv[ib], 1.2 ** A.octave[ia], 1.2 ** B.octave[ib]
        X = cv2.triangulatePoints(self.K @ np.c_[Ra, ta], self.K @ np.c_[Rb, tb], ua.T, ub.T)
        X = (X[:3] / np.where(np.abs(X[3]) < 1e-9, 1e-9, X[3])).T
        qa, za, _, _ = self.project(A.pose, X)
        qb, zb, _, _ = self.project(B.pose, X)
        va, vb = X - ca, X - cb
        cos = np.einsum("ij,ij->i", va, vb) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1) + 1e-12)
        ok = ((za > 0.1) & (zb > 0.1) & (za < 12) & (cos < math.cos(math.radians(1.2)))
              & (np.linalg.norm(qa - ua, axis=1) < 2 * sa) & (np.linalg.norm(qb - ub, axis=1) < 2 * sb))
        if ok.any():
            A.pts[ia[ok]] = B.pts[ib[ok]] = self.new_points(X[ok], A.desc[ia[ok]], a, 2)

    def bundle_adjust(self, n, window=8, iters=5):
        free = list(range(max(1, n - window + 1), n + 1))
        in_win = np.zeros(len(self.P), bool)
        for i in free:
            p = self.kfs[i].pts
            in_win[p[p >= 0]] = True
        in_win &= self.alive
        fixed = [i for i in range(max(0, free[0] - 12), free[0])]
        near = [i for i in range(0, max(0, free[0] - 12))
                if np.hypot(*(self.kfs[i].pose - self.kfs[n].pose)[:2]) < 1.0][-10:]
        ko, po, uo, so = [], [], [], []
        order = free + fixed + near
        for a, i in enumerate(order):
            k = self.kfs[i]
            f = np.where(k.pts >= 0)[0]
            f = f[in_win[k.pts[f]]]
            ko.append(np.full(len(f), a)); po.append(k.pts[f]); uo.append(k.uv[f]); so.append(1.2 ** k.octave[f])
        ko, po, uo, so = map(np.concatenate, (ko, po, uo, so))
        if len(ko) < 30:
            return
        ids, pi = np.unique(po, return_inverse=True)
        good = np.bincount(pi) >= 2
        sel = good[pi]
        ko, po, uo, so = ko[sel], po[sel], uo[sel], so[sel]
        ids, pi = np.unique(po, return_inverse=True)
        if len(ids) < 10:
            return
        poses = np.array([self.kfs[i].pose for i in order])
        X, F, lam = self.P[ids].copy(), len(free), 1e-3
        # landmarks resist moving, so views without real motion cannot distort the map
        far = np.hypot(*(X[:, :2] - self.kfs[n].pose[:2]).T)
        xy = np.array([self.kfs[i].pose[:2] for i in free])
        spread = float(np.hypot(*np.ptp(xy, axis=0)))
        X0, stiff = X.copy(), 1 / ((0.1 + 3 * spread) * np.maximum(far, 0.3)) ** 2

        def residuals(poses, X):
            r, Jp, Jl, z = np.zeros((len(ko), 2)), np.zeros((len(ko), 2, 3)), np.zeros((len(ko), 2, 3)), np.zeros(len(ko))
            for a in range(len(order)):
                s = np.where(ko == a)[0]
                if len(s):
                    q, z[s], Pb, Pc = self.project(poses[a], X[pi[s]])
                    r[s] = (q - uo[s]) / so[s, None]
                    jp, jl = self.jacobians(poses[a], Pb, Pc)
                    Jp[s], Jl[s] = jp / so[s, None, None], jl / so[s, None, None]
            bad = z < 0.05
            w = 1 / (1 + (np.linalg.norm(r, axis=1) / 2.0) ** 2)
            w[bad] = 0
            Jp[bad], Jl[bad], r[bad] = 0, 0, 0
            return r, Jp, Jl, w

        def odom_terms(poses):
            out = []
            for i in free:  # wheel odometry keeps the scale metric
                a, b = order.index(i - 1) if i - 1 in order else None, order.index(i)
                if a is None:
                    continue
                z = between(self.kfs[i - 1].odom, self.kfs[i].odom)
                out.append((a, b, *se2_edge(poses[a], poses[b], z), edge_sigma(z)))
            return out

        def cost(r, od):
            return (2 * np.log1p((r**2).sum(1) / 4)).sum() * 2 + sum(((e / s) ** 2).sum() for _, _, e, _, _, s in od)

        # The camera's pitch and roll are refined too: loosely at first, then nearly frozen.
        ext_w = 1 / math.radians(1.0 if self.tilt_kfs < 25 else 0.05) ** 2
        self.tilt_kfs += 1
        R0, ext = self.R_bc.copy(), np.zeros(2)  # rotations about base x (roll) and y (pitch)

        def ext_jac(poses, X, Jl):
            Pb = np.einsum("nji,nj->ni", np.stack([rot_z(t) for t in poses[:, 2]])[ko],
                           X[pi] - np.c_[poses[ko, :2], np.zeros(len(ko))])
            q = Pb - self.t_bc
            Jb = np.einsum("nai,nij->naj", Jl, np.stack([rot_z(t) for t in poses[:, 2]])[ko])
            return np.stack([np.einsum("nai,ni->na", Jb, np.cross(q, e)) for e in np.eye(3)[:2]], 2)

        state = residuals(poses, X), odom_terms(poses)
        c0 = cost(state[0][0], state[1])
        for _ in range(iters):
            (r, Jp, Jl, w), od = state
            M = 3 * F + 2
            Hpp, gp = np.zeros((M, M)), np.zeros(M)
            W = np.zeros((F, len(ids), 3, 3))
            Je = ext_jac(poses, X, Jl)
            We = np.zeros((len(ids), 2, 3))
            np.add.at(We, pi, np.einsum("nai,n,naj->nij", Je, w, Jl))
            Hpp[-2:, -2:] = np.einsum("nai,n,naj->ij", Je, w, Je) + ext_w * np.eye(2)
            gp[-2:] = np.einsum("nai,n,na->i", Je, w, r) + ext_w * ext
            Hll, gl = np.zeros((len(ids), 3, 3)), np.zeros((len(ids), 3))
            np.add.at(Hll, pi, np.einsum("nai,n,naj->nij", Jl, w, Jl))
            np.add.at(gl, pi, np.einsum("nai,n,na->ni", Jl, w, r))
            for a in range(F):
                s = np.where(ko == a)[0]
                Hpp[3*a:3*a+3, 3*a:3*a+3] += np.einsum("nai,n,naj->ij", Jp[s], w[s], Jp[s])
                gp[3*a:3*a+3] += np.einsum("nai,n,na->i", Jp[s], w[s], r[s])
                Hpp[3*a:3*a+3, -2:] = np.einsum("nai,n,naj->ij", Jp[s], w[s], Je[s])
                Hpp[-2:, 3*a:3*a+3] = Hpp[3*a:3*a+3, -2:].T
                np.add.at(W[a], pi[s], np.einsum("nai,n,naj->nij", Jp[s], w[s], Jl[s]))
            for a, b, e, Ja, Jb, s in od:
                om = np.diag(1 / s**2)
                for i, Ji in ((a, Ja), (b, Jb)):
                    if i >= F:
                        continue
                    gp[3*i:3*i+3] += Ji.T @ om @ e
                    for j, Jj in ((a, Ja), (b, Jb)):
                        if j < F:
                            Hpp[3*i:3*i+3, 3*j:3*j+3] += Ji.T @ om @ Jj
            gl += stiff[:, None] * (X - X0)
            Hll += stiff[:, None, None] * np.eye(3) + (lam * np.einsum("nii->n", Hll) / 3 + 1e-3)[:, None, None] * np.eye(3)
            Hi = np.linalg.inv(Hll)
            Wf = np.vstack([W.transpose(0, 2, 1, 3).reshape(3 * F, -1), We.transpose(1, 0, 2).reshape(2, -1)])
            WHf = np.einsum("mpi,pij->mpj", Wf.reshape(M, -1, 3), Hi).reshape(M, -1)
            S = Hpp + np.diag(lam * np.diag(Hpp) + 1e-6) - WHf @ Wf.T
            dp = np.linalg.solve(S, -(gp - WHf @ gl.ravel()))
            dl = -np.einsum("pij,pj->pi", Hi, gl + (Wf.T @ dp).reshape(-1, 3))
            poses2 = poses.copy()
            poses2[:F] += dp[:-2].reshape(F, 3)
            poses2[:, 2] = wrap(poses2[:, 2])
            X2, ext2 = X + dl, ext + dp[-2:]
            R_old, self.R_bc = self.R_bc, cv2.Rodrigues(np.array([*ext2, 0.0]))[0] @ R0
            new = residuals(poses2, X2), odom_terms(poses2)
            c1 = cost(new[0][0], new[1]) + ext_w * (ext2 @ ext2) + (stiff[:, None] * (X2 - X0) ** 2).sum()
            if c1 < c0:
                done = c0 - c1 < 1e-3 * c0
                poses, X, ext, state, c0, lam = poses2, X2, ext2, new, c1, lam * 0.3
                if done:
                    break
            else:
                self.R_bc = R_old
                lam *= 10
        moved = self.alive.copy()
        moved[ids] = False
        for a in range(F):      # landmarks seen only once move along with their keyframe
            i, k = order[a], self.kfs[order[a]]
            m = np.where(moved & (self.ref == i))[0]
            if len(m):
                turn = rot_z(poses[a][2] - k.pose[2])
                self.P[m] = (self.P[m] - [k.pose[0], k.pose[1], 0]) @ turn.T + [poses[a][0], poses[a][1], 0]
            k.pose = poses[a]
        self.P[ids] = X
        if (np.trace(self.R_cfg.T @ self.R_bc) - 1) / 2 < math.cos(math.radians(self.tilt_range)):
            self.R_bc, self.tilt_kfs = self.R_cfg.copy(), 0  # not believable: start the tilt estimate again
        bad = np.linalg.norm(state[0][0], axis=1) > 4  # drop outlier observations
        for a, i in enumerate(order):
            drop = po[(ko == a) & bad]
            if len(drop):
                k = self.kfs[i]
                k.pts[np.isin(k.pts, drop)] = -1

    def check_direction(self, n):
        """Compare the direction the camera saw us move in with what the wheels reported."""
        for j in range(n - 1, max(-1, n - 5), -1):
            A, B = self.kfs[j], self.kfs[n]
            z = between(A.odom, B.odom)
            d = math.hypot(z[0], z[1])
            if d > 0.1:
                break
        else:
            return
        if abs(z[2]) > 0.15:
            return
        m = [x for x in self.bfx.match(A.desc, B.desc) if x.distance < 45]
        if len(m) < 60:
            return
        a, b = A.uv[[x.queryIdx for x in m]], B.uv[[x.trainIdx for x in m]]
        if np.median(np.linalg.norm(a - b, axis=1)) < 4:
            return
        E, mask = cv2.findEssentialMat(a, b, self.K, cv2.RANSAC, 0.999, 1.5)
        if E is None or E.shape != (3, 3):
            return
        k, R, t, _ = cv2.recoverPose(E, a, b, self.K, mask=mask)
        if k < 40:
            return
        v = self.R_bc @ (-R.T @ t).ravel()
        self.dirs = (self.dirs + [wrap(math.atan2(v[1], v[0]) - math.atan2(z[1], z[0]))])[-8:]

    def direction_error(self):
        """Typical angle (degrees) between wheel and camera motion, None until there is enough data."""
        return None if len(self.dirs) < 4 else math.degrees(np.median(np.abs(self.dirs)))

    # ---------- loops ----------
    def close_loop(self, n, gap=15):
        if n < gap + 3 or (self.loops and n - self.loops[-1][1] < 5):
            return False
        cur = self.kfs[n]
        have = cur.pts[cur.pts >= 0]
        if (self.ref[have] < n - gap).sum() >= 25:
            return False  # already tracking the old part of the map
        d = np.array([np.hypot(*(k.pose - cur.pose)[:2]) for k in self.kfs[:n - gap]])
        cands = list(np.argsort(d)[:10])
        rest = [i for i in range(n - gap) if i not in cands]
        cands += [rest[(n * 7 + 13 * i) % len(rest)] for i in range(min(5, len(rest)))]
        best = None
        for c in dict.fromkeys(int(i) for i in cands):
            k = self.kfs[c]
            f = np.where(k.pts >= 0)[0]
            f = f[self.alive[k.pts[f]]]
            if len(f) < 25:
                continue
            m = [x[0] for x in self.bf.knnMatch(k.desc[f], cur.desc, k=2)
                 if len(x) == 2 and x[0].distance < 60 and x[0].distance < 0.8 * x[1].distance]
            if len(m) < 25:
                continue
            mp = k.pts[f[[x.queryIdx for x in m]]]
            mf = np.array([x.trainIdx for x in m])
            ok, rv, tv, _ = cv2.solvePnPRansac(self.P[mp], cur.uv[mf], self.K, None, iterationsCount=200,
                                               reprojectionError=4, confidence=0.999)
            if not ok:
                continue
            Rwb = cv2.Rodrigues(rv)[0].T @ self.R_bc.T
            yaw = math.atan2(Rwb[1, 0], Rwb[0, 0])
            t = (-cv2.Rodrigues(rv)[0].T @ tv).ravel() - rot_z(yaw) @ self.t_bc
            pose, inl = self.optimise_pose(np.array([t[0], t[1], yaw]), self.P[mp], cur.uv[mf], 1.2 ** cur.octave[mf])
            shift = np.hypot(*(pose - cur.pose)[:2])
            since = sum(np.hypot(*(self.kfs[i + 1].pose - self.kfs[i].pose)[:2]) for i in range(c, n))
            turn = abs(wrap(pose[2] - cur.pose[2]))
            high = (self.P[mp[inl], 2] > 0.08).sum()       # floor tiles look alike everywhere
            if (inl.sum() < 30 or inl.mean() < 0.5 or high < 15 or shift > 0.2 + 0.06 * since
                    or turn > 0.15 + 0.02 * since):
                continue
            if best is None or inl.sum() > best[0]:
                best = (int(inl.sum()), c, pose, mp[inl], mf[inl])
        if best is None:
            return False
        _, c, pose, mp, mf = best
        # believe it only when a second view asks for the same correction
        fix = compose(pose, between(cur.pose, np.zeros(3)))
        last, self.proposal = self.proposal, (n, fix)
        if last is None or n - last[0] > 4:
            return False
        diff = compose(fix, cur.pose) - compose(last[1], cur.pose)
        if math.hypot(diff[0], diff[1]) > 0.10 or abs(wrap(diff[2])) > 0.05:
            return False
        self.proposal = None
        self.loops.append((c, n, between(self.kfs[c].pose, pose)))
        self.optimise_graph()
        cur.pts[np.isin(cur.pts, mp)] = -1
        cur.pts[mf] = mp
        return True

    def optimise_graph(self, iters=8):
        old = np.array([k.pose for k in self.kfs])
        x = old.copy()
        edges = [(i, i + 1, between(old[i], old[i + 1])) for i in range(len(old) - 1)]
        edges = [(*e, edge_sigma(e[2], 0.004, 0.004, 0.03)) for e in edges]
        edges += [(*e, np.array([0.04, 0.04, 0.02])) for e in self.loops]
        for _ in range(iters):
            I, J, V, g = [0, 1, 2], [0, 1, 2], [1e9] * 3, np.zeros(x.size)
            for a, b, z, s in edges:
                e, Ja, Jb = se2_edge(x[a], x[b], z)
                om = np.diag(1 / s**2) / (1 + (e / s) @ (e / s) / 9 if b != a + 1 else 1)   # doubtful loops count less
                for i, Ji in ((a, Ja), (b, Jb)):
                    g[3*i:3*i+3] += Ji.T @ om @ e
                    for j, Jj in ((a, Ja), (b, Jb)):
                        H = Ji.T @ om @ Jj
                        for r in range(3):
                            for q in range(3):
                                I.append(3*i + r); J.append(3*j + q); V.append(H[r, q])
            dx = spsolve(coo_matrix((V, (I, J)), shape=(x.size, x.size)).tocsc(), -g).reshape(-1, 3)
            x += dx
            x[:, 2] = wrap(x[:, 2])
            if np.abs(dx).max() < 1e-5:
                break
        # landmarks and the drawn path move with their keyframes
        dyaw = x[:, 2] - old[:, 2]
        c, s = np.cos(dyaw), np.sin(dyaw)

        def carry(xy, r):
            d = xy - old[r, :2]
            return np.stack([c[r] * d[:, 0] - s[r] * d[:, 1], s[r] * d[:, 0] + c[r] * d[:, 1]], 1) + x[r, :2]

        if len(self.P):
            self.P[:, :2] = carry(self.P[:, :2], self.ref)
        for k, p in zip(self.kfs, x):
            k.pose = p.copy()
        self.pose = self.kfs[-1].pose.copy()
        self.path = [k.pose.copy() for k in self.kfs]

    def tilt(self):
        """Estimated camera (pitch down, roll) in degrees."""
        f, r = self.R_bc[:, 2], self.R_bc[:, 0]
        return math.degrees(math.asin(-f[2])), math.degrees(math.asin(np.clip(-r[2], -1, 1)))

    def snapshot(self, max_points=2500):
        P = self.P[self.alive & (self.seen >= 3)]
        if len(P) > max_points:
            P = P[np.linspace(0, len(P) - 1, max_points).astype(int)]
        path = self.path[::max(1, len(self.path) // 1500)] + [self.pose]
        return {"points": np.round(P, 3).tolist(),
                "path": np.round(np.array(path)[:, :2], 3).tolist(),
                "keyframes": len(self.kfs), "loops": len(self.loops)}


def se2_edge(a, b, z):
    r = between(a, b)
    e = np.array([r[0] - z[0], r[1] - z[1], wrap(r[2] - z[2])])
    c, s = math.cos(a[2]), math.sin(a[2])
    Rt = np.array([[c, s], [-s, c]])
    Ja, Jb = np.zeros((3, 3)), np.zeros((3, 3))
    Ja[:2, :2], Jb[:2, :2] = -Rt, Rt
    Ja[:2, 2] = [r[1], -r[0]]
    Ja[2, 2], Jb[2, 2] = -1, 1
    return e, Ja, Jb
