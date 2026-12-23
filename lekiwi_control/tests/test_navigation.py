"""Route planners and DWA on a known map, and backing away from a person."""
import copy, math, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import numpy as np
from autopilot import Autopilot, World
from navigation import BINS, ROUTES, Grid, Plan, Scan, behind, dwa
g = Grid(np.zeros((0, 3)), [])
def fill(a, x0, x1, y0, y1, v=True): (i0, j0), (i1, j1) = g.cell(x0, y0), g.cell(x1, y1); a[i0:i1, j0:j1] = v
g.occ[:] = False; g.free[:] = False; fill(g.free, -2, 6, -3, 3); fill(g.occ, 1.5, 1.7, -3, 1.2); fill(g.occ, 3.4, 3.6, -.8, 3); fill(g.occ, 5, 5.4, -1, 1); g.free &= ~g.occ
start, goal = np.array([0., 0, 0]), (4.4, 1.5)      # an S-shaped way round two walls
for name in ROUTES:
    t = time.time(); p = Plan(g, start, False); spot = p.nearest_reachable(*goal); r = p.route(*spot, name); ms = (time.time() - t) * 1e3
    price = p.price(r); base = price if name == "astar" else base; L = np.hypot(*np.diff(r, axis=0).T).sum()
    print(f"{ROUTES[name]:9} {L:.2f} m, cost {price:.2f}, {ms:.0f} ms"); assert p.clear(r) and math.hypot(*(r[-1] - goal)) < .1 and math.hypot(*r[0]) < .1 and ms < 600
    assert price < base * {"dijkstra": 1.001, "astar": 1.001, "theta": 1.02, "rrt": 1.25}[name], (price, base)
    if name == "dijkstra": assert abs(price - base) < .01 * base, "A* and Dijkstra must agree"
fill(g.occ, 1.4, 1.8, 1.0, 3.1); t = time.time(); p = Plan(g, start, False); assert p.nearest_reachable(*goal) is None; print("walled in: no way, %.0f ms" % ((time.time() - t) * 1e3))
fill(g.occ, 1.4, 1.8, 1.0, 3.1, False); fill(g.free, 1.4, 1.8, 1.2, 3)
def drive(route, how, surprise=None, T=70):
    """Perfect robot, 10 Hz, that sees the map's walls and a box the map does not know."""
    occ = g.occ.copy(); near = 9
    if surprise: (i0, j0), (i1, j1) = g.cell(*surprise[:2]), g.cell(*surprise[2:]); occ[i0:i1, j0:j1] = True
    I, J = np.where(occ); ox, oy = g.point(I, J); a = Autopilot(); a.route, a.drive = route, how; q = start.copy(); t = 0; m = Grid(np.zeros((0, 3)), []); m.occ, m.free = g.occ.copy(), g.free.copy()
    def see(q, t):
        d, b = np.hypot(ox - q[0], oy - q[1]), (np.arctan2(oy - q[1], ox - q[0]) - q[2] + math.pi) % (2 * math.pi) - math.pi; o = np.full(len(BINS), np.inf)
        for k, c in enumerate(BINS):
            z = (np.abs(b - c) < .02 + .03 / np.maximum(d, .1)) & (d < 2.5)
            if z.any(): o[k] = d[z].min()
        return Scan(o, np.minimum(o, 3), q.copy(), t)
    a.start("goto", World(0, q.copy(), 0, m), goal)
    while a.mode and t < T:
        t += .1; s = see(q, t)
        if round(t * 10) % 10 == 0 and surprise:      # like the real map: what the camera sees is added once a second
            h = np.isfinite(s.obstacle); m = copy.copy(m); m.occ, m.free = m.occ.copy(), m.free.copy(); c = m.cell(q[0] + s.obstacle[h] * np.cos(q[2] + BINS[h]), q[1] + s.obstacle[h] * np.sin(q[2] + BINS[h])); m.occ[c] = True; m.free &= ~m.occ
        v = a.step(World(t, q.copy(), q[2], m, s, wheels=q.copy())); w = math.radians(v[2]) * .1
        q = q + [math.cos(q[2] + w / 2) * v[0] * .1, math.sin(q[2] + w / 2) * v[0] * .1, w]; near = min(near, np.hypot(ox - q[0], oy - q[1]).min())
    return a.text, t, near, math.hypot(q[0] - goal[0], q[1] - goal[1])
for route in ROUTES:
    for how in ("path", "dwa"):
        text, t, near, off = drive(route, how); print(f"{ROUTES[route]:9} {how:4} {text} after {t:.0f} s, {near:.2f} m from the walls"); assert text == "Arrived" and near > .16 and off < .2
text, t, near, off = drive("astar", "dwa", (.75, .85, .95, 1.1)); print("box in the way, missing on the map, DWA:", text, f"{t:.0f} s, {near:.2f} m"); assert text == "Arrived" and near > .17
text, t, near, off = drive("astar", "path", (.75, .85, .95, 1.1)); print("same with path following:", text, f"{t:.0f} s, {near:.2f} m"); assert near > .17
h = Grid(np.zeros((0, 3)), []); h.occ[:] = False; h.free[:] = False; rng = np.random.default_rng(1)      # 16 x 16 m, mostly unexplored, 60 boxes
for _ in range(60): i, j = rng.integers(40, 360, 2); h.occ[i:i + 8, j:j + 8] = abs(i - 40) + abs(j - 40) > 30
s = np.array([*h.point(45, 45), 0]); p = Plan(h, s, True); spot = p.nearest_reachable(*h.point(350, 340), within=1)
for name in ROUTES: t = time.time(); r = Plan(h, s, True).route(*spot, name); print(f"large map, {ROUTES[name]:9} {(time.time() - t) * 1e3:.0f} ms", "no route" if r is None else "")
# ----- a person comes closer -----
far = Scan(np.full(len(BINS), 3.), np.full(len(BINS), 3.), np.zeros(3), 0)
def follow(q, d, grid, secs, b=0.):
    a = Autopilot(); q = np.array(q, float); a.start("follow", World(0, q, 0, grid)); x0 = q.copy(); t = 0; vs = []
    while t < secs:
        t += .1; far.t = t; v = a.step(World(t, q.copy(), q[2], grid, far, [(b, d)], t, wheels=q.copy())); vs.append(v[0]); q[:2] += np.array([math.cos(q[2]), math.sin(q[2])]) * v[0] * .1
    return vs, math.hypot(*(q - x0)[:2]), a.text
v, m, text = follow((0, 0, 0), .5, g, 1); assert v[-1] < -.15, v; print(f"person at 0.5 m: {v[-1]:.2f} m/s, {text}")
assert follow((0, 0, 0), .9, g, 1)[0][-1] == 0 and follow((0, 0, 0), 1.5, g, 1)[0][-1] > 0
v, m, text = follow((2.2, -1, 0), .5, g, 8); print(f"wall behind: backed {m:.2f} m, {text}"); assert v[-1] == 0 and .05 < m < .32
v, m, text = follow((0, 0, 0), .5, None, 15); print(f"no map: backed {m:.2f} m, {text}"); assert v[-1] == 0 and .4 < m < .6 and min(v) >= -.101
a = Autopilot(); a.start("follow", World(0, np.zeros(3), 0, g)); near = Scan(np.full(len(BINS), .5), np.full(len(BINS), .5), np.zeros(3), 0); vs = []
for k in range(1, 60):         # seen at 0.9 m for half a second, then only legs at 0.5 m
    near.t = k * .1; vs.append(a.step(World(k * .1, np.zeros(3), 0, g, near, [(0., .9)] if k < 5 else [], min(k, 4) * .1, wheels=np.zeros(3))))
assert vs[15][0] < -.1 and vs[30][0] < -.1 and vs[-1][0] == 0, vs; print("only legs in view: keeps backing away")
print("navigation: passed")
