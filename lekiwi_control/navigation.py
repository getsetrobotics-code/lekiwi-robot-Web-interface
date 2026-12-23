"""Obstacle scans from depth pictures, the occupancy map, and route planning."""
import heapq
import math
import time

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from vslam import between, wrap

BINS = np.radians(np.arange(-44, 45, 1.5))   # scan directions, left positive
MAX_RANGE = 3.0
ROBOT_RADIUS = 0.18


class Scan:
    def __init__(self, obstacle, free, odom, t, skip=None, scale=1.0):
        self.scale = scale
        self.obstacle, self.free, self.odom, self.t = obstacle, free, odom, t
        self.skip = np.zeros(len(BINS), bool) if skip is None else skip  # people: not part of the map

    def ahead(self, half_width=0.20):
        """Distance from the robot's centre to the nearest obstacle in its path."""
        y, x = self.obstacle * np.sin(BINS), self.obstacle * np.cos(BINS)
        hit = np.isfinite(self.obstacle) & (np.abs(y) < half_width)
        return float(x[hit].min()) if hit.any() else MAX_RANGE


def scan_from_depth(depth, K, R_bc, t_bc):
    """depth: metres along the optical axis. K must match the depth picture's size."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    Pc = np.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1).reshape(-1, 3)
    P = Pc @ R_bc.T + t_bc
    from_cam = np.linalg.norm(Pc, axis=1)
    r = np.hypot(P[:, 0], P[:, 1])
    b = np.round((np.arctan2(P[:, 1], P[:, 0]) - BINS[0]) / (BINS[1] - BINS[0])).astype(int)
    use = (b >= 0) & (b < len(BINS)) & (from_cam > 0.2) & np.isfinite(r)  # nearer than 0.2 m is the robot itself
    margin = 0.04 + 0.04 * r
    obstacle, free = np.full(len(BINS), np.inf), np.zeros(len(BINS))
    is_obs = use & (P[:, 2] > margin) & (P[:, 2] < 0.45)
    is_floor = use & (np.abs(P[:, 2]) <= margin)
    for i in range(len(BINS)):
        o = r[is_obs & (b == i)]
        if len(o) >= 4:
            obstacle[i] = np.partition(o, 3)[3]
        f = r[is_floor & (b == i)]
        if len(f) >= 3:
            free[i] = np.percentile(f, 95)
    free = np.minimum(np.minimum(free, obstacle), MAX_RANGE)
    # a wall beyond the last visible floor also proves the space in front of it is empty
    seen = np.isfinite(obstacle) & (obstacle < MAX_RANGE)
    free[seen] = obstacle[seen]
    return obstacle, free


class Grid:
    RES, N = 0.05, 400

    def __init__(self, poses, scans, scale=1.0):
        """poses: (n, 3) map poses of the scans. scale: the present depth correction."""
        n2 = self.N * self.N
        free_n, hit_n = np.zeros(n2), np.zeros(n2)
        if len(poses):
            ang = poses[:, 2, None] + BINS
            c, s = np.cos(ang), np.sin(ang)
            free = np.array([np.where(k.skip, 0, k.free) * scale / k.scale for k in scans])
            obs = np.array([np.where(k.skip, np.inf, k.obstacle) * scale / k.scale for k in scans])
            for r in np.arange(0.12, MAX_RANGE, 0.045):
                m = r < free - 0.1
                free_n += self._count(poses[:, 0, None] + r * c, poses[:, 1, None] + r * s, m)
            m = obs < 2.5
            d = np.where(m, obs, 0)
            hit_n = self._count(poses[:, 0, None] + d * c, poses[:, 1, None] + d * s, m)
            free_n += self._count(poses[:, :1], poses[:, 1:2], np.ones((len(poses), 1), bool)) * 3
        score = (3 * hit_n - 0.6 * free_n).reshape(self.N, self.N)
        self.occ = score > 2.5
        self.free = (free_n.reshape(self.N, self.N) >= 2) & ~self.occ

    def _count(self, x, y, m):
        i, j = self.cell(x, y)
        m = m & (i >= 0) & (i < self.N) & (j >= 0) & (j < self.N)
        return np.bincount((i[m] * self.N + j[m]).ravel(), minlength=self.N * self.N).astype(float)

    def cell(self, x, y):
        return (np.floor(np.asarray(x) / self.RES).astype(int) + self.N // 2,
                np.floor(np.asarray(y) / self.RES).astype(int) + self.N // 2)

    def point(self, i, j):
        return (i - self.N // 2 + 0.5) * self.RES, (j - self.N // 2 + 0.5) * self.RES


ROUTES = {"astar": "A*", "dijkstra": "Dijkstra", "theta": "Theta*", "rrt": "RRT*"}
STEPS8 = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class Plan:
    """Where the robot can go, and safe routes there. Every planner uses the same costs:
    metres, made dearer close to obstacles and in unexplored places."""

    def __init__(self, grid, pose, unknown_ok):
        g, N = grid, grid.N
        self.g = g
        self.gap = gap = cv2.distanceTransform((~g.occ).astype(np.uint8), cv2.DIST_L2, 5) * g.RES
        si, sj = (int(v) for v in g.cell(pose[0], pose[1]))
        if not (2 <= si < N - 2 and 2 <= sj < N - 2):
            raise ValueError("outside the map area")
        ii, jj = np.mgrid[:N, :N]
        near = np.hypot(ii - si, jj - sj) * g.RES < 0.2
        ok = (gap > ROBOT_RADIUS) & (g.free | unknown_ok)
        ok |= near & ~g.occ
        ok[[0, -1]] = ok[:, [0, -1]] = False
        self.cost = 1 + 8 * np.clip((0.38 - gap) / 0.38, 0, 1) + 1.5 * ~g.free
        self.ok, self.si, self.sj, self.start = ok, si, sj, si * N + sj
        lab = cv2.connectedComponents(ok.astype(np.uint8), connectivity=8)[1]
        self.reach = ok & (lab == lab[si, sj])
        self._dist = None

    @property
    def dist(self):
        """Cost of the best way to every place at once (Dijkstra)."""
        if self._dist is None:
            N, ok, cost = self.g.N, self.ok, self.cost
            idx = np.arange(N * N).reshape(N, N)
            I, J, V = [], [], []
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                a = (slice(0, N - di), slice(max(0, -dj), N - max(0, dj)))
                b = (slice(di, N), slice(max(0, dj), N - max(0, -dj)))
                m = ok[a] & ok[b]
                I.append(idx[a][m]); J.append(idx[b][m]); V.append(math.hypot(di, dj) * self.g.RES * (cost[a][m] + cost[b][m]) / 2)
            graph = coo_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(N * N, N * N)).tocsr()
            d, self.pred = dijkstra(graph, directed=False, indices=self.start, return_predecessors=True)
            self._dist = d.reshape(N, N)
        return self._dist

    def route(self, i, j, how="dijkstra"):
        """Points from the robot to cell (i, j), or None."""
        i, j = int(i), int(j)
        cells = {"dijkstra": self._dijkstra, "astar": self._astar, "theta": self._theta, "rrt": self._rrt}[how](i, j)
        if cells is None:
            return None
        # corners only -> evenly spaced points
        out = [np.array(self.g.point(*cells[0]), float)]
        for c in cells[1:]:
            q = np.array(self.g.point(*c), float)
            k = max(1, int(math.ceil(np.linalg.norm(q - out[-1]) / 0.071)))
            out += [out[-1] + (q - out[-1]) * f for f in np.arange(1, k + 1) / k]
        return np.array(out)

    def _dijkstra(self, i, j):
        if not np.isfinite(self.dist[i, j]):
            return None
        k, out = i * self.g.N + j, []
        while k >= 0:
            out.append((k // self.g.N, k % self.g.N))
            if k == self.start:
                break
            k = self.pred[k]
        return out[::-1]

    def _astar(self, i, j):
        """The same best route as Dijkstra, but searching towards the goal first."""
        N, R = self.g.N, self.g.RES
        ok, cost = self.ok.ravel().tolist(), self.cost.ravel().tolist()
        goal, best, came, done = i * N + j, {self.start: 0.0}, {}, set()
        steps = [(di * N + dj, math.hypot(di, dj) * R / 2) for di, dj in STEPS8]

        def left(k):
            a, b = abs(k // N - i), abs(k % N - j)
            return (max(a, b) + 0.41421 * min(a, b)) * R
        heap = [(left(self.start), self.start)]
        while heap:
            _, k = heapq.heappop(heap)
            if k == goal:
                out = [k]
                while out[-1] in came:
                    out.append(came[out[-1]])
                return [(q // N, q % N) for q in out[::-1]]
            if k in done:
                continue
            done.add(k)
            g0, c0 = best[k], cost[k]
            for step, half in steps:
                q = k + step
                if ok[q] and q not in done:
                    g = g0 + half * (c0 + cost[q])
                    if g < best.get(q, 1e9):
                        best[q], came[q] = g, k
                        heapq.heappush(heap, (g + left(q), q))
        return None

    def _line(self, a, b):
        """Cost of the straight way between two cells, infinite if something is in the way."""
        n = 2 * max(abs(a[0] - b[0]), abs(a[1] - b[1]), 1)
        f = np.arange(n + 1) / n
        ii, jj = np.rint(a[0] + (b[0] - a[0]) * f).astype(int), np.rint(a[1] + (b[1] - a[1]) * f).astype(int)
        if not self.ok[ii, jj].all():
            return math.inf
        return math.hypot(a[0] - b[0], a[1] - b[1]) * self.g.RES * float(self.cost[ii, jj].mean())

    def _theta(self, i, j, seconds=1.0):
        """Lazy Theta*: like A*, but a place may be reached straight from any earlier corner."""
        goal, s = (i, j), (self.si, self.sj)
        best, came, done = {s: 0.0}, {s: s}, set()
        R, ok, cost = self.g.RES, self.ok, self.cost
        left = lambda c: math.hypot(c[0] - i, c[1] - j) * R
        heap, t0 = [(left(s), s)], time.monotonic()
        while heap and time.monotonic() - t0 < seconds:
            _, c = heapq.heappop(heap)
            if c in done:
                continue
            p = came[c]
            if p != c and max(abs(p[0] - c[0]), abs(p[1] - c[1])) > 1:      # was the straight line really possible, and worth it?
                straight = best[p] + self._line(p, c)
                step, q = min(((best[n] + math.hypot(a, b) * R * (cost[n] + cost[c]) / 2, n) for a, b in STEPS8
                               if (n := (c[0] + a, c[1] + b)) in done), default=(math.inf, p))
                best[c], came[c] = (straight, p) if straight <= step else (step, q)
            done.add(c)
            if c == goal:
                out = [c]
                while came[out[-1]] != out[-1]:
                    out.append(came[out[-1]])
                return out[::-1]
            p = came[c]
            for a, b in STEPS8:
                n = (c[0] + a, c[1] + b)
                if not ok[n] or n in done:
                    continue
                g = best[p] + math.hypot(n[0] - p[0], n[1] - p[1]) * R * float(cost[n] + cost[p]) / 2      # checked when n is taken up
                if g < best.get(n, 1e9):
                    best[n], came[n] = g, p
                    heapq.heappush(heap, (g + left(n), n))
        return None

    def _rrt(self, i, j, seconds=0.25, seed=0):
        """RRT*: a tree of random straight pieces that keeps shortening itself until time is up."""
        rng, goal, s = np.random.default_rng(seed), (i, j), (self.si, self.sj)
        direct = self._line(s, goal)
        free = np.argwhere(self.reach)
        reach = max(6, int(1.0 / self.g.RES))
        lo, hi = np.minimum(s, goal) - 40, np.maximum(s, goal) + 40          # 2 m around the direct way
        free = free[((free >= lo) & (free <= hi)).all(1)]
        P, cost, parent, kids = np.empty((4000, 2)), np.empty(4000), [-1], [[]]
        P[0], cost[0], n, end, t0 = s, 0.0, 1, None, time.monotonic()
        while n < 4000 and time.monotonic() - t0 < seconds and len(free):
            q = np.array(goal) if end is None and rng.random() < 0.1 else free[rng.integers(len(free))]
            d = np.hypot(*(P[:n] - q).T)
            k = int(d.argmin())
            if d[k] < 1:
                continue
            if d[k] > reach:
                q = np.rint(P[k] + (q - P[k]) * reach / d[k]).astype(int)
                if not self.ok[tuple(q)]:
                    continue
                d = np.hypot(*(P[:n] - q).T)
            near = np.flatnonzero(d < reach * 0.8)
            near = near[np.argsort(d[near])[:12]] if len(near) else np.array([k])
            at = tuple(int(v) for v in q)
            lines = np.array([self._line(tuple(P[m].astype(int)), at) for m in near])
            total = cost[near] + lines
            m = int(total.argmin())
            if not np.isfinite(total[m]):
                continue
            P[n], cost[n] = q, total[m]
            parent.append(int(near[m])); kids.append([]); kids[near[m]].append(n)
            for o, l in zip(near, lines):        # better ways through the new point
                if cost[n] + l < cost[o] - 1e-9:
                    kids[parent[o]].remove(o); parent[o] = n; kids[n].append(int(o))
                    gain, todo = cost[o] - cost[n] - l, [int(o)]
                    while todo:
                        x = todo.pop(); cost[x] -= gain; todo += kids[x]
            if at == goal:
                end = n
            n += 1
        if end is None:
            return [s, goal] if np.isfinite(direct) else None
        if direct <= cost[end]:
            return [s, goal]
        out = [end]
        while parent[out[-1]] >= 0:
            out.append(parent[out[-1]])
        return [tuple(int(v) for v in P[k]) for k in out[::-1]]

    def price(self, path):
        """Cost of a finished route, to compare planners."""
        c = [tuple(int(v) for v in self.g.cell(*p)) for p in path]
        return sum(math.hypot(*(np.array(p) - q)) * float(self.cost[a] + self.cost[b]) / 2 for p, q, a, b in zip(path, path[1:], c, c[1:]))

    def clear(self, path):
        i, j = self.g.cell(path[:, 0], path[:, 1])
        return bool(self.ok[i, j].all())

    def nearest_reachable(self, x, y, within=0.35):
        i, j = (int(v) for v in self.g.cell(x, y))
        R = int(within / self.g.RES)
        c = np.argwhere(self.reach[max(0, i - R):i + R + 1, max(0, j - R):j + R + 1]) + [max(0, i - R), max(0, j - R)]
        if not len(c):
            return None
        return tuple(int(v) for v in c[np.hypot(*(c - [i, j]).T).argmin()])

    def frontiers(self, min_cells=8):
        """Reachable places that border unexplored space: list of (cost, i, j, size)."""
        g = self.g
        k = np.ones((3, 3), np.uint8)
        unknown = (~g.free & ~g.occ).astype(np.uint8)
        edge = g.free & (cv2.dilate(unknown, k) > 0) & (cv2.dilate(g.occ.astype(np.uint8), k) == 0)
        n, lab = cv2.connectedComponents(edge.astype(np.uint8), connectivity=8)
        reach = self.reach
        out = []
        for c in range(1, n):
            ii, jj = np.where(lab == c)
            if len(ii) < min_cells:
                continue
            m = np.argmin(np.hypot(ii - ii.mean(), jj - jj.mean()))
            spot = self.nearest_reachable(*g.point(ii[m], jj[m]), within=0.45)
            if spot and reach[spot]:
                out.append((float(self.dist[spot]) - 0.02 * len(ii), *spot, len(ii)))
        return sorted(out)


def heading_error(pose, x, y):
    return wrap(math.atan2(y - pose[1], x - pose[0]) - pose[2])


def behind(grid, pose, half_width=0.20, look=0.9):
    """(metres free behind the robot's back edge, True if the map knows the next 25 cm)."""
    if grid is None:
        return look, False
    x, y = np.meshgrid(-np.arange(ROBOT_RADIUS, ROBOT_RADIUS + look, 0.04), np.arange(-half_width, half_width + 0.01, 0.04), indexing="ij")
    c, s = math.cos(pose[2]), math.sin(pose[2])
    i, j = grid.cell(pose[0] + c * x - s * y, pose[1] + s * x + c * y)
    i, j = np.clip(i, 0, grid.N - 1), np.clip(j, 0, grid.N - 1)
    hit = grid.occ[i, j].any(1)
    known = grid.free[i, j][:7].mean() > 0.7
    return (float(np.argmax(hit)) * 0.04 if hit.any() else look), bool(known)


V, W = (a.ravel() for a in np.meshgrid(np.linspace(0, 0.22, 7), np.radians(np.linspace(-50, 50, 21)), indexing="ij"))


def dwa(pose, target, gap, grid, scan, wheels):
    """Dynamic window: tries many speeds and turns, drops those that would hit something in the
    next 3 s, and takes the best of the rest. Returns (forward m/s, turn deg/s) or None."""
    t = np.arange(1, 11) * 0.3
    a = W[:, None] * t
    r = np.where(np.abs(W) > 1e-3, V / np.where(np.abs(W) > 1e-3, W, 1), 0)[:, None]
    x = np.where(np.abs(W[:, None]) > 1e-3, r * np.sin(a), V[:, None] * t)
    y = np.where(np.abs(W[:, None]) > 1e-3, r * (1 - np.cos(a)), 0)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    X, Y = pose[0] + c * x - s * y, pose[1] + s * x + c * y
    room = np.full(x.shape, 9.0)
    if gap is not None:
        i, j = grid.cell(X, Y)
        room = gap[np.clip(i, 0, grid.N - 1), np.clip(j, 0, grid.N - 1)]
    if scan is not None:             # what the camera sees now, also things that are not on the map yet
        m = np.isfinite(scan.obstacle) & (scan.obstacle < 2)
        if m.any():
            d = between(scan.odom, wheels) if wheels is not None else np.zeros(3)
            px, py = scan.obstacle[m] * np.cos(BINS[m]) - d[0], scan.obstacle[m] * np.sin(BINS[m]) - d[1]
            co, si = math.cos(d[2]), math.sin(d[2])
            px, py = co * px + si * py, -si * px + co * py
            room = np.minimum(room, np.hypot(x[..., None] - px, y[..., None] - py).min(-1))
    room = room.min(1)
    ok = (room > ROBOT_RADIUS + 0.03) | (V == 0)
    if not (ok & (V > 0)).any():
        return None
    far = np.hypot(target[0] - X[:, -1], target[1] - Y[:, -1])
    off = np.abs((np.arctan2(target[1] - Y[:, -1], target[0] - X[:, -1]) - pose[2] - a[:, -1] + math.pi) % (2 * math.pi) - math.pi)
    score = 2.0 * far + 0.35 * off + 1.5 * np.clip(0.42 - room, 0, 1) - 0.4 * V + 0.02 * np.abs(W)
    k = int(np.where(ok, score, 1e9).argmin())
    return float(V[k]), math.degrees(W[k])
