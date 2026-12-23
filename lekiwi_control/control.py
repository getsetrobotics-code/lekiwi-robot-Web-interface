"""Turns web commands into safe robot actions. No network or hardware code in here."""
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Control:
    DRIVE_TIMEOUT = 0.3   # stop the wheels if the page goes quiet
    DISARM_TIMEOUT = 2.0

    def __init__(self, limits):
        self.lim = limits
        self.armed, self.last_msg = False, 0.0
        self.drive, self.vel = [0.0] * 3, [0.0] * 3
        self.target, self.setpoint = {}, {}
        self.stop_frames = 0
        self.auto, self.auto_t = False, 0.0   # True while the autopilot drives

    def enable(self, measured, now):
        """Start from where the arm is now, so enabling never moves it."""
        if any(j not in measured for j in JOINTS):
            return False
        self.setpoint = {j: float(measured[j]) for j in JOINTS}
        self.target = dict(self.setpoint)
        self.drive, self.vel, self.last_msg, self.armed = [0.0] * 3, [0.0] * 3, now, True
        return True

    def stop(self):
        """Stop the wheels, hold the arm where it is, ignore commands until re-enabled."""
        if self.armed:
            self.stop_frames = 5
        self.armed = self.auto = False
        self.drive, self.vel = [0.0] * 3, [0.0] * 3
        self.target = dict(self.setpoint)

    def alive(self, now):
        if self.armed:
            self.last_msg = now

    def set_auto(self, v, now):
        if self.armed:
            keep = self.last_msg     # only the page's heartbeat keeps the robot enabled
            self.set_drive(*v, now)
            self.last_msg, self.auto, self.auto_t = keep, True, now

    def end_auto(self):
        if self.auto:
            self.auto, self.drive = False, [0.0] * 3
            self.target = dict(self.setpoint)

    def set_drive(self, x, y, theta, now):
        if self.armed:
            m = [self.lim["xy"], self.lim["xy"], self.lim["theta"]]
            self.drive = [clamp(float(v), -a, a) if v == v else 0.0 for v, a in zip((x, y, theta), m)]
            self.last_msg = now

    def set_joint(self, joint, value):
        if self.armed and joint in JOINTS and value == value:
            self.target[joint] = clamp(float(value), 0 if joint == "gripper" else -100, 100)

    def step(self, measured, now, dt):
        """Action to send now, or None to send nothing."""
        if not self.armed:
            if self.stop_frames <= 0 or not self.setpoint:
                return None
            self.stop_frames -= 1
            return self._action()
        if now - self.last_msg > self.DISARM_TIMEOUT:
            self.stop()
            return self._action()
        fresh = now - self.last_msg < self.DRIVE_TIMEOUT and (not self.auto or now - self.auto_t < 0.5)
        want = self.drive if fresh else [0.0] * 3
        for i, (w, acc) in enumerate(zip(want, (0.6, 0.6, 180.0))):
            v = self.vel[i]
            if abs(w) <= abs(v) or w * v < 0:
                v = w if w * v >= 0 else 0.0   # slow down at once
            else:
                v += clamp(w - v, -acc * dt, acc * dt)
            self.vel[i] = v
        for j in JOINTS:
            step = clamp(self.target[j] - self.setpoint[j], -self.lim["arm_units_per_s"] * dt,
                         self.lim["arm_units_per_s"] * dt)
            new = self.setpoint[j] + step
            lead = self.lim["arm_max_lead"]  # wait for a joint that is blocked or lagging
            if abs(new - measured[j]) <= lead or abs(new - measured[j]) < abs(self.setpoint[j] - measured[j]):
                self.setpoint[j] = new
        return self._action()

    def _action(self):
        return {f"arm_{j}.pos": v for j, v in self.setpoint.items()} | dict(
            zip(("x.vel", "y.vel", "theta.vel"), self.vel))
