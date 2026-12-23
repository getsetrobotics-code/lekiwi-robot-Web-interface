"""What the robot does by itself: go to a point, explore, follow a person, pick up a cube.

Pure decisions: step() gets a World and returns a velocity (m/s, m/s, deg/s). Control still
applies the speed limits, and stops everything if the page goes quiet.
"""
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from control import JOINTS, clamp
from navigation import BINS, ROUTES, Plan, behind, dwa, heading_error
from vslam import between, wrap

STOP_AT, SLOW_AT = 0.38, 0.75     # metres from the robot's centre to an obstacle ahead
FOLLOW_AT, TOO_CLOSE = 1.0, 0.8
BLIND_BACK = 0.5                  # metres it may back into a place the map does not know
STILL = (0.0, 0.0, 0.0)
TURN = 15
# calibration: a picture before the first and after every step (forward m, left m).
# First these short moves with the cube in view, then on the spot until the first view comes back.
STEPS = [None, (-0.15, 0), (-0.15, 0), (0.30, 0), (0, 0.10), (0, -0.20), (0, 0.10)]
MAX_TURNS = 40          # wheels may read far more than the robot really turns
SPEED = 0.06
ROUNDS, CARRY, BACK_OFF, PRIVATE = 3, 0.10, 0.15, 1.8       # collecting samples: rounds, metres; pauses for people closer than this


@dataclass
class World:
    t: float
    pose: np.ndarray
    wheel_yaw: float = 0.0        # for counting turns: it never jumps when the map is corrected
    grid: object = None
    scan: object = None           # latest obstacle scan, None if there is no recent one
    people: list = field(default_factory=list)   # (bearing rad, distance m)
    people_t: float = 0.0
    cube: tuple = None            # floor position (x forward, y left) in metres
    cube_t: float = 0.0
    arm: dict = field(default_factory=dict)
    setpoint: dict = field(default_factory=dict)
    wheels: np.ndarray = None     # position from the wheels alone
    blind: float = 0.0            # metres driven since the camera last confirmed the position


def find_route(grid, pose, x, y, unknown_ok, how, old):
    """Returns (path or None, a line about it, distance of every cell to the nearest obstacle)."""
    t0 = time.perf_counter()
    try:
        plan = Plan(grid, pose, unknown_ok)
        spot = plan.nearest_reachable(x, y)
    except ValueError:
        spot = None
    if not spot:
        return None, "", None
    # random routes differ each time and Theta* is slow, so theirs is kept while it stays free and the robot is on it
    if (how in ("rrt", "theta") and old is not None and plan.clear(old) and np.hypot(*(old - pose[:2]).T).min() < 0.3
            and math.hypot(*(old[-1] - grid.point(*spot))) < 0.2):
        return old, "", plan.gap
    name, path = ROUTES[how], plan.route(*spot, how)
    if path is None and how != "astar":
        name, path = f"A* ({name} ran out of time)", plan.route(*spot, "astar")
    if path is None:
        return None, "", None
    return path, f"{name}: {np.hypot(*np.diff(path, axis=0).T).sum():.1f} m, planned in {(time.perf_counter() - t0) * 1e3:.0f} ms", plan.gap


class Autopilot:
    def __init__(self, background=False):
        self.background, self.pool, self.job = background, ThreadPoolExecutor(1), None      # planning may take longer than a step
        self.mode, self.text, self.path, self.goal = None, "", None, None
        self.arm_target = None    # joint targets to apply, consumed by the caller
        self.taught = {}
        self.waiting = False      # someone is close: nothing moves and nothing is recorded
        self.events = []          # for the sample recorder: begin, keep, drop
        self.route, self.drive, self.route_info, self.gap = "astar", "path", "", None

    # ----- commands -----
    def start(self, mode, w, goal=None):
        if mode in ("pick", "sample"):
            missing = [k for k in ("ready", "above", "grasp", "cube") if k not in self.taught]
            if missing:
                return "Teach the cube picker first. Missing: " + ", ".join(missing)
        if mode == "sample" and (not w.cube or w.t - w.cube_t > 0.5):
            return "The base camera does not see the cube. Put it on the floor about 50 cm in front of the camera, or choose its colour."
        self.rounds, self.fails, self.begun, self.near_t = 0, 0, False, -9.0
        self.mode, self.goal, self.path = mode, goal, None
        self.home, self.t_plan, self.blocked_since, self.turned = w.pose.copy(), -9, None, 0.0
        self.last_yaw, self.tried, self.stage, self.t_stage = w.wheel_yaw, [], "start", w.t
        self.side, self.seen_t, self.bearing, self.tries, self.detours = 1, w.t, None, 0, 0
        self.backed, self.back_from, self.job, self.route_info = 0.0, None, None, ""
        self.near_cube, self.spun, self.closed = False, 0.0, False
        self.mark, self.n_move, self.move_from, self.shoot = None, 0, None, False
        self.text = "Starting"
        return None

    def cancel(self, text="Stopped"):
        if self.mode:
            self.mode, self.path, self.goal, self.arm_target, self.text = None, None, None, None, text

    # ----- main step -----
    def step(self, w):
        if not self.mode:
            return STILL
        self.turned += wrap(w.wheel_yaw - self.last_yaw)
        self.spun += wrap(w.wheel_yaw - self.last_yaw)
        self.last_yaw = w.wheel_yaw
        if self.mode in ("goto", "explore") and w.blind > 1.5:
            self.cancel("Stopped: the camera lost its place on the map")
            return STILL
        v = {"goto": self.goto, "explore": self.explore, "follow": self.follow, "pick": self.pick, "sample": self.sample,
             "calibrate": self.calibrate}[self.mode](w)
        return self.guard(w, v)

    def guard(self, w, v):
        """Never drive towards something close, or without a recent obstacle scan."""
        if v[0] <= 0 or self.mode == "calibrate" or (self.mode in ("pick", "sample") and self.stage == "approach"):
            return v
        if w.scan is None or w.t - w.scan.t > 0.6:
            return (0.0, 0.0, v[2])
        return (v[0] * clamp((w.scan.ahead() - STOP_AT) / (SLOW_AT - STOP_AT), 0, 1), v[1], v[2])

    def set_stage(self, name, w):
        self.stage, self.t_stage, self.turned = name, w.t, 0.0

    # ----- driving along a route -----
    def follow_path(self, w):
        p = self.path
        d = np.hypot(p[:, 0] - w.pose[0], p[:, 1] - w.pose[1])
        i = int(d.argmin())
        while i < len(p) - 1 and d[i] < 0.3:
            i += 1
        err = heading_error(w.pose, *p[i])
        if self.drive == "dwa" and abs(err) < math.radians(60):
            k = i
            while k < len(p) - 1 and d[k] < 0.6:
                k += 1
            best = dwa(w.pose, p[k], self.gap, w.grid, w.scan, w.wheels)
            if best:
                return (best[0] * clamp(d[-1] / 0.3, 0.4, 1), 0.0, best[1])
        turn = clamp(math.degrees(err) * 1.6, -35, 35)
        if abs(err) > math.radians(25):
            return (0.0, 0.0, turn)
        return (0.2 * math.cos(err) * clamp(d[-1] / 0.3, 0.4, 1), 0.0, turn)

    def is_blocked(self, w, v):
        if v[0] > 0 and w.scan is not None and w.scan.ahead() < STOP_AT + 0.03:
            self.blocked_since = self.blocked_since or w.t
            return w.t - self.blocked_since > 3
        self.blocked_since = None
        return False

    def go(self, w, x, y, unknown_ok):
        """Returns (velocity, 'moving' | 'arrived' | 'unreachable')."""
        if math.hypot(x - w.pose[0], y - w.pose[1]) < 0.12:
            return STILL, "arrived"
        if w.grid is None:
            return STILL, "moving"
        # give up on a place we cannot get closer to (turning towards it counts as progress for a while)
        if self.mark is None or self.mark[0] != (x, y) or math.hypot(*(w.pose[:2] - self.mark[1])) > 0.06:
            self.mark = ((x, y), w.pose[:2].copy(), w.t)
        elif w.t - self.mark[2] > 9:
            self.mark = None
            return STILL, "unreachable"
        ask = (x, y, unknown_ok, self.route)
        if self.job is None and (self.path is None or w.t - self.t_plan > 1.5):
            self.t_plan = w.t
            self.job = ask, self.pool.submit(find_route, w.grid, w.pose.copy(), *ask, self.path)
        if self.job and (self.job[1].done() or not self.background):
            asked, job = self.job
            self.job = None
            if asked == ask:
                path, info, gap = job.result()
                if path is None:
                    self.path = None
                    return STILL, "unreachable"
                self.path, self.gap, self.route_info = path, gap, info or self.route_info
        if self.path is None:          # still planning
            self.mark = None
            return STILL, "moving"
        if math.hypot(*(self.path[-1] - w.pose[:2])) < 0.12:
            return STILL, "arrived"
        v = self.follow_path(w)
        if self.is_blocked(w, v):
            self.blocked_since, self.path = None, None
            self.detours += 1
            return STILL, "unreachable" if self.detours > 3 else "moving"
        return v, "moving"

    def goto(self, w):
        v, s = self.go(w, *self.goal, unknown_ok=True)
        self.text = "Driving to the marked point"
        if s != "moving":
            self.cancel("Arrived" if s == "arrived" else "No clear way to that point")
        return v

    # ----- exploring -----
    def explore(self, w):
        if self.stage == "start":
            self.text = "Looking around"
            if abs(self.turned) < 2 * math.pi:
                return (0.0, 0.0, 30.0)
            self.set_stage("choose", w)
        if self.stage == "choose":
            if w.grid is None:
                return STILL
            plan = Plan(w.grid, w.pose, False)
            options = []
            for c, i, j, n in plan.frontiers():
                x, y = w.grid.point(i, j)
                if all(math.hypot(x - a, y - b) > 0.3 for a, b in self.tried):
                    options.append((c, x, y))
            if not options:
                self.goal, self.path, self.detours = tuple(self.home[:2]), None, 0
                self.set_stage("home", w)
            else:
                self.goal, self.path, self.detours = min(options)[1:], None, 0
                self.set_stage("drive", w)
        if self.stage == "home":
            self.text = "Room explored, driving back to the start"
            v, s = self.go(w, *self.goal, unknown_ok=False)
            if s != "moving":
                self.cancel("Room explored")
            return v
        self.text = "Exploring"
        v, s = self.go(w, *self.goal, unknown_ok=False)
        if s != "moving" or w.t - self.t_stage > 60:
            self.tried.append(self.goal)
            self.set_stage("choose", w)
            return STILL
        return v

    # ----- following a person -----
    def follow(self, w):
        fresh = w.people if w.t - w.people_t < 0.5 else []
        if fresh:
            if self.bearing is None:
                b, d = min(fresh, key=lambda p: p[1])
            else:                    # stay with the same person
                b, d = min(fresh, key=lambda p: abs(p[0] - self.bearing) + 0.3 * abs(p[1] - self.range))
            self.bearing, self.range, self.seen_t, self.side = b, d, w.t, 1 if b >= 0 else -1
            self.turned = 0.0
            self.text = f"Following a person, {d:.1f} m away"
            turn = clamp(math.degrees(b) * 1.5, -50, 50) if abs(b) > math.radians(4) else 0.0
            if d < TOO_CLOSE and abs(b) < math.radians(45):
                return (self.back_off(w, d), 0.0, turn)
            self.backed, self.back_from = 0.0, None
            v = clamp(0.7 * (d - FOLLOW_AT), 0, 0.25) if d > FOLLOW_AT + 0.1 and abs(b) < math.radians(25) else 0.0
            return (v, 0.0, turn)
        lost = w.t - self.seen_t
        if self.bearing is not None and self.range < 1.1 and lost < 4 and w.scan is not None and w.t - w.scan.t < 0.6:
            # this close the camera may see only legs, which the detector misses: use what stands where the person was
            legs = w.scan.obstacle[np.abs(BINS - self.bearing) < math.radians(12)]
            if len(legs) and legs.min() < TOO_CLOSE:
                self.range = float(legs.min())
                return (self.back_off(w, self.range), 0.0, 0.0)
        if lost < 1.0:
            return STILL
        self.bearing = None
        if abs(self.turned) < 2 * math.pi:
            self.text = "Looking for a person"
            return (0.0, 0.0, 30.0 * self.side)
        self.text = "Waiting for a person to come into view"
        return STILL

    def back_off(self, w, d):
        """Speed for backing away from a person. There is no camera at the back: the map has to do."""
        room, known = behind(w.grid, w.pose)
        if room < 0.10:
            self.text = f"The person is close ({d:.1f} m), but something is behind the robot"
            return 0.0
        v = clamp(0.9 * (FOLLOW_AT - d), 0.06, 0.22) * clamp((room - 0.05) / 0.35, 0.25, 1)
        at = w.pose if w.wheels is None else w.wheels
        if not known:
            if self.back_from is not None:
                self.backed += math.hypot(*(at[:2] - self.back_from))
            self.back_from = at[:2].copy()
            if self.backed > BLIND_BACK:
                self.text = f"The person is close ({d:.1f} m), but the robot does not know what is behind it"
                return 0.0
            v = min(v, 0.10)
        else:
            self.backed, self.back_from = 0.0, None
        self.text = f"Backing away from a person, {d:.1f} m away"
        return -v

    # ----- automatic calibration -----
    def calibrate(self, w):
        """Pictures joined by short measured moves. self.shoot asks the caller to keep one."""
        self.shoot = False
        n = len(STEPS)
        if self.stage == "start":
            if "ready" in self.taught:
                self.text = "Moving the arm out of the camera's view"
                try:
                    if not self.arm_to(w, self.taught["ready"], None, 12):
                        return STILL
                except TimeoutError:
                    self.cancel("Stopped: the arm did not reach its ready pose")
                    return STILL
            self.set_stage("settle", w)
        if self.stage == "settle":      # stand still first: the picture then fits the wheel reading
            k = self.n_move - n + 1
            self.text = f"Calibrating: picture {self.n_move + 1} of {n}" if k <= 0 else f"Calibrating: turning until the first view comes back, picture {k}"
            if w.t - self.t_stage < 1.0:
                return STILL
            self.shoot = True
            self.n_move += 1
            self.move_from = w.wheels
            if self.n_move == n:
                self.spun = 0.0
            self.set_stage("move", w)
            return STILL
        if self.stage == "move":
            if self.closed:             # set by the caller when the first view is back
                self.set_stage("solve", w)
                return STILL
            if self.n_move >= n + MAX_TURNS:
                self.cancel("Calibration failed: the robot kept turning without seeing its first view again. Keep people out of its view, and check that all wheels grip")
                return STILL
            if self.n_move >= n:        # counted from the start of the turn, so that overshoot does not add up
                left = TURN * (self.n_move - n + 1) - math.degrees(self.spun)
                arrived, v = left < 1.5, (0.0, 0.0, clamp(left * 2, 10, 25))
            else:
                x, y = STEPS[self.n_move]
                done = between(self.move_from, w.wheels)
                k = 0 if x else 1
                goal = (x, y)[k]
                arrived = (goal - done[k]) * goal <= 0.004 * abs(goal)
                v = tuple(math.copysign(SPEED, goal) if i == k else 0.0 for i in range(3))
            if arrived:
                self.set_stage("settle", w)
                return STILL
            if w.t - self.t_stage > 12:
                self.cancel("Stopped: the wheels did not cover the distance")
                return STILL
            return v
        self.text = "Calculating"
        return STILL

    # ----- picking up a cube -----
    def arm_to(self, w, pose, gripper=None, timeout=8):
        """Moves the arm; True when it is there (or has clearly stopped trying)."""
        self.arm_target = {**{j: pose[j] for j in JOINTS}, **({} if gripper is None else {"gripper": gripper})}
        there = all(abs(w.setpoint.get(j, 999) - self.arm_target[j]) < 0.5 and abs(w.arm.get(j, 999) - self.arm_target[j]) < 6
                    for j in JOINTS if j != "gripper")
        grip = abs(w.setpoint.get("gripper", 999) - self.arm_target["gripper"]) < 0.5
        if w.t - self.t_stage > timeout:
            raise TimeoutError
        return there and grip and w.t - self.t_stage > 0.4

    def hop(self, w, dist):
        """A short straight move, measured by the wheels. None when it is done, or something keeps it from finishing."""
        if self.move_from is None:
            self.move_from = w.wheels.copy()
        if math.hypot(*(w.wheels - self.move_from)[:2]) >= abs(dist) or w.t - self.t_stage > 8:
            self.move_from = None
            return None
        return (math.copysign(SPEED, dist), 0.0, 0.0)

    def failed(self, w, why):
        self.events.append("drop")
        self.fails += 1
        if self.fails >= 3:
            self.cancel(f"Stopped after three failed tries ({why}). Good rounds: {self.rounds}")
        else:
            self.set_stage("start", w)

    def sample(self, w):
        """Rounds of: pick up the cube, drive a little, put it down, back off. The recorder keeps the good ones."""
        T, open_g, s = self.taught, self.taught["grasp"]["gripper"], self.stage
        if w.t - w.people_t < 1 and any(d < PRIVATE for _, d in w.people):
            self.near_t = w.t
        self.waiting = w.t - self.near_t < 2
        if self.waiting:
            self.t_stage = w.t          # waiting does not count
            self.text = "Waiting: someone is close to the robot"
            self.arm_target = dict(w.setpoint)       # the arm freezes too
            return STILL
        if s == "start" and not self.begun:
            self.events.append("begin")
            self.begun = True
        if s == "search" and not (w.cube and w.t - w.cube_t < 0.4):       # it does not go looking for it
            if w.t - self.t_stage > 3:
                self.cancel(f"Stopped: the cube is out of view. Good rounds: {self.rounds}")
            return STILL
        try:
            if s in ("start", "search", "approach", "above", "down", "close", "lift"):
                v = self.pick(w)
                if self.mode and s == "lift" and self.stage == "start":       # came up empty
                    self.begun = False
                    self.failed(w, "the gripper came up empty")
                return v
            if s == "carry":
                self.text = "Lifting the cube"
                self.arm_target = {**T["ready"], "gripper": 0.0}
                if w.t - self.t_stage > 4.0:
                    if w.arm.get("gripper", 0) > 4:
                        self.set_stage("shift", w)
                    else:
                        self.begun = False
                        self.failed(w, "the cube fell out")
            elif s == "shift":          # back and forth by turns, so that it stays on the same patch of floor
                self.text = "Driving a little with the cube"
                v = self.hop(w, CARRY if self.rounds % 2 else -CARRY)
                if v:
                    return v
                self.set_stage("over", w)
            elif s == "over":
                self.text = "Putting the cube down"
                if self.arm_to(w, T["above"], 0.0, 12):
                    self.set_stage("lower", w)
            elif s == "lower":
                if self.arm_to(w, T["grasp"], 0.0):
                    self.set_stage("release", w)
            elif s == "release":
                self.arm_target = {**T["grasp"], "gripper": open_g}
                if w.t - self.t_stage > 2.0:
                    self.set_stage("leave", w)
            elif s == "leave":
                if self.arm_to(w, T["above"], open_g):
                    self.set_stage("fold", w)
            elif s == "fold":
                if self.arm_to(w, T["ready"], open_g, 12):
                    self.set_stage("backoff", w)
            elif s == "backoff":
                self.text = "Backing off"
                v = self.hop(w, -BACK_OFF)
                if v:
                    return v
                self.set_stage("check", w)
            elif s == "check":
                self.text = "Checking that the cube stands where it was put"
                want = self.taught["cube"]
                if w.cube and w.t - w.cube_t < 0.3 and w.t - self.t_stage > 0.6 and math.hypot(w.cube[0] - want[0] - BACK_OFF, w.cube[1] - want[1]) < 0.12:
                    self.events.append("keep")
                    self.rounds, self.begun = self.rounds + 1, False
                    if self.rounds >= ROUNDS:
                        self.cancel(f"Sample done: {self.rounds} good rounds")
                    else:
                        self.set_stage("start", w)
                elif w.t - self.t_stage > 3:
                    self.begun = False
                    self.failed(w, "the cube was not where it was put")
        except TimeoutError:
            self.cancel(f"Stopped: the arm did not reach its pose. Good rounds: {self.rounds}")
        return STILL

    def pick(self, w):
        T = self.taught
        open_g = T["grasp"]["gripper"]
        try:
            if self.stage == "start":
                self.text = "Moving the arm to its ready pose"
                if self.arm_to(w, T["ready"], open_g, 12):
                    self.set_stage("search", w)
            elif self.stage == "search":
                self.text = "Looking for the cube"
                if w.t - w.cube_t < 0.4 and w.cube:
                    self.set_stage("approach", w)
                elif abs(self.turned) > 2 * math.pi:
                    self.cancel("No cube found")
                else:
                    return (0.0, 0.0, 25.0)
            elif self.stage == "approach":
                self.text = "Driving to the cube"
                if w.t - w.cube_t > 0.4 or not w.cube:
                    lost = w.t - w.cube_t
                    if self.near_cube and lost < 3.0:     # too close: its lower edge left the picture, so back up a little
                        self.t_stage = w.t
                        return (-0.03, 0.0, 0.0)
                    if lost > 1.5:
                        self.set_stage("search", w)
                    return STILL
                x, y = w.cube
                ex, ey = x - T["cube"][0], y - T["cube"][1]
                far = math.hypot(ex, ey)
                self.near_cube = far < 0.15
                if far > 0.25:      # face it first, then drive
                    b = math.atan2(y, x)
                    self.t_stage = w.t
                    ahead = w.scan.ahead(0.15) if w.scan is not None and w.t - w.scan.t < 0.6 else 0
                    if ahead < min(STOP_AT, x - 0.15):
                        self.text = "Something is between the robot and the cube"
                        return (0.0, 0.0, 0.0)
                    return (0.10 if abs(b) < 0.25 else 0.0, 0.0, clamp(math.degrees(b) * 1.5, -30, 30))
                if abs(ex) > 0.012 or abs(ey) > 0.012:
                    self.t_stage = w.t
                    go = lambda e: 0.0 if abs(e) < 0.008 else math.copysign(clamp(abs(e) * 0.9, 0.025, 0.07), e)
                    return (go(ex), go(ey), 0.0)
                if w.t - self.t_stage > 0.8:
                    self.set_stage("above", w)
            elif self.stage == "above":
                self.text = "Reaching for the cube"
                if self.arm_to(w, T["above"], open_g):
                    self.set_stage("down", w)
            elif self.stage == "down":
                if self.arm_to(w, T["grasp"], open_g):
                    self.set_stage("close", w)
            elif self.stage == "close":
                self.text = "Closing the gripper"
                self.arm_target = {**T["grasp"], "gripper": 0.0}
                if w.t - self.t_stage > 2.5:
                    self.set_stage("lift", w)
            elif self.stage == "lift":
                self.text = "Lifting"
                self.arm_target = {**T["above"], "gripper": 0.0}
                if w.t - self.t_stage > 3.0:
                    if w.arm.get("gripper", 0) > 4:
                        self.set_stage("carry", w)
                    else:
                        self.tries += 1
                        if self.tries >= 3 and self.mode == "pick":
                            self.cancel("The gripper came up empty three times")
                        else:
                            self.set_stage("start", w)
            elif self.stage == "carry":
                self.arm_target = {**T["ready"], "gripper": 0.0}
                if w.t - self.t_stage > 4.0:
                    self.cancel("Cube picked up")
        except TimeoutError:
            self.cancel("Stopped: the arm did not reach its pose")
        return STILL
