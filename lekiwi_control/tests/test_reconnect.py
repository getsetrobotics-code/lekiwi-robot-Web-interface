"""The page must recover when the robot vanishes without closing its connection."""
import pathlib, socket, sys, threading, time
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import json, zmq
from server import Link
ctx = zmq.Context(); tx = ctx.socket(zmq.PUSH); tx.setsockopt(zmq.CONFLATE, 1); real = tx.bind_to_random_port("tcp://127.0.0.1")
dead = threading.Event(); srv = socket.create_server(("127.0.0.1", 0)); port = srv.getsockname()[1]
def pipe(a, b, d):
    try:
        while data := a.recv(65536):
            if d.is_set(): time.sleep(99)       # silently drops everything, connection stays open
            b.sendall(data)
    except OSError: pass
def proxy():
    while True:
        c, _ = srv.accept(); d = dead if not dead.is_set() else threading.Event()
        s = socket.create_connection(("127.0.0.1", real))
        for x, y in ((c, s), (s, c)): threading.Thread(target=pipe, args=(x, y, d), daemon=True).start()
threading.Thread(target=proxy, daemon=True).start()
def send():
    while True:
        try: tx.send_string(json.dumps({"x.vel": 0}), zmq.NOBLOCK)
        except zmq.Again: pass
        time.sleep(.04)
threading.Thread(target=send, daemon=True).start()
l = Link({"robot_ip": "127.0.0.1", "port_obs": port, "port_cmd": port + 1, "limits": {"xy": .3, "theta": 90, "arm_units_per_s": 40, "arm_max_lead": 25}}); l.start()
time.sleep(1.5); assert l.alive(); dead.set(); time.sleep(1); assert not l.alive(); t = time.time()
while not l.alive() and time.time() - t < 10: time.sleep(.05)
assert l.alive(); print("reconnect: passed, back after %.1f s" % (time.time() - t + 1))
