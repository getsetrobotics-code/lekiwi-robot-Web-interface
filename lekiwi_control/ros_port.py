"""Local socket for the ROS 2 bridge (~/lekiwi_isaac, package lekiwi_connector).

Publishes what the robot does and accepts commands. Commands only count while control is
enabled on the page and "ROS 2 control" is on; Control's limits and STOP still apply.
"""
import json
import logging
import threading
import time

import cv2
import numpy as np
import zmq

from control import JOINTS
from vslam import between, compose

log = logging.getLogger("lekiwi")


class RosPort(threading.Thread):
    def __init__(self, app, port):
        super().__init__(daemon=True)
        self.app, self.port = app, port

    def run(self):
        ctx = zmq.Context.instance()
        tx, rx = ctx.socket(zmq.XPUB), ctx.socket(zmq.PULL)
        try:
            tx.setsockopt(zmq.SNDHWM, 20)
            tx.setsockopt(zmq.XPUB_VERBOSE, 1)      # report every new listener, so it gets the map at once
            rx.setsockopt(zmq.RCVHWM, 20)
            tx.bind(f"tcp://127.0.0.1:{self.port}")
            rx.bind(f"tcp://127.0.0.1:{self.port + 1}")
        except zmq.ZMQError as e:
            log.error("the ROS 2 connection is off: port %d or %d is taken (%s)", self.port, self.port + 1, e)
            return
        poll = zmq.Poller()
        poll.register(tx, zmq.POLLIN)
        poll.register(rx, zmq.POLLIN)
        link, seq, map_id, cloud_id, listeners = self.app.link, 0, -1, -1, 0
        while True:
            try:
                for s, _ in poll.poll(5):
                    if s is tx:
                        m = tx.recv()
                        listeners = max(0, listeners + (1 if m[0] else -1))
                        map_id = cloud_id = -1
                    else:
                        self.command(json.loads(rx.recv()))
                if not listeners or link.new == seq:
                    continue
                seq = link.new
                state, frames = self.state()
                tx.send_multipart([b"state", json.dumps(state).encode()])
                for cam, img in frames.items():
                    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        tx.send_multipart([b"image", cam.encode(), jpg.tobytes()])
                m = self.app.map
                if m.map_id != map_id and m.grid is not None:
                    map_id = m.map_id
                    self.send_map(tx, m.grid)
                if m.cloud.id != cloud_id:
                    with m.cloud.lock:
                        cloud_id, data = m.cloud.id, m.cloud.data
                    tx.send_multipart([b"cloud", data])       # empty after a map reset
            except Exception:
                log.exception("ROS 2 connection")
                time.sleep(0.2)

    def state(self):
        l, (pose, at) = self.app.link, self.app.map.anchor
        with l.lock:
            armed, arm, vel, odom, frames = l.control.armed, dict(l.arm), list(l.vel), l.odom.copy(), l.frames
        return {"arm": arm, "vel": vel, "odom": odom.tolist(), "pose": compose(pose, between(at, odom)).tolist(),
                "armed": armed, "ros": armed and self.app.pilot.auto.mode == "ros"}, frames

    @staticmethod
    def send_map(tx, g):
        ii, jj = np.where(g.occ | g.free)
        if not len(ii):
            return
        i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
        cells = np.full((i1 - i0, j1 - j0), -1, np.int8)
        cells[g.free[i0:i1, j0:j1]] = 0
        cells[g.occ[i0:i1, j0:j1]] = 100
        x, y = g.point(i0 - 0.5, j0 - 0.5)
        head = {"w": int(i1 - i0), "h": int(j1 - j0), "res": g.RES, "x": float(x), "y": float(y)}
        tx.send_multipart([b"map", json.dumps(head).encode(), cells.T.tobytes()])

    def command(self, m):
        pilot, c = self.app.pilot, self.app.link.control
        if "vel" in m:
            v = [float(x) for x in m["vel"]]
            if len(v) == 3 and np.isfinite(v).all():
                pilot.ros_vel, pilot.ros_t = v, time.monotonic()
        if "arm" in m:
            with self.app.link.lock:
                if c.armed and pilot.auto.mode == "ros":
                    for j, x in m["arm"].items():
                        if j in JOINTS and np.isfinite(float(x)):
                            c.set_joint(j, float(x))
