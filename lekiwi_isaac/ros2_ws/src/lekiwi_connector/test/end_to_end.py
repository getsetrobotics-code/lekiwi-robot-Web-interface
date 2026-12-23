"""Whole chain with a SIMULATED robot: robot -> page -> ROS 2 -> robot. Never touches the real one.
usage: end_to_end.py OUTDIR [--hold SECONDS]   (run with ROS 2 sourced; uses ROS domain 77)"""
import asyncio, json, math, os, pathlib, signal, subprocess, sys, threading, time
os.environ["ROS_DOMAIN_ID"] = "77"
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, PointCloud2
from std_msgs.msg import Bool, String
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lekiwi_connector.joints import to_model, to_robot
OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
hold = float(sys.argv[3]) if len(sys.argv) > 3 else 0
CTL = pathlib.Path.home() / "lekiwi_control"; PY = str(pathlib.Path.home() / "miniconda3/envs/lerobot_yolo/bin/python")
clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
(OUT / "camera_mount.json").write_text('{"height_m": 0.15, "pitch_deg": 0.0}')
run = lambda name, cmd, env: subprocess.Popen(cmd, stdout=open(OUT / f"{name}.log", "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
P = [run("sim", [PY, str(CTL / "tests/sim.py"), "--cmd", "6700", "--obs", "6701"], clean),
     run("server", [PY, str(CTL / "server.py"), "--sim", "--robot", "127.0.0.1", "--cmd", "6700", "--obs", "6701", "--port", "8170", "--ros", "5665", "--data", str(OUT)], clean),
     run("ros", ["ros2", "launch", "lekiwi_connector", "real.launch.py", "port:=5665"], dict(os.environ))]
WS = '''
import asyncio, aiohttp, json, sys
async def m():
    u = "http://127.0.0.1:8170"
    async with aiohttp.ClientSession() as h:
        while True:
            try: ws = await h.ws_connect(u + "/ws", headers={"Origin": u}, max_msg_size=0); break
            except aiohttp.ClientError: await asyncio.sleep(.3)
        async def rx():
            n = 0
            async for x in ws:
                x = x.json()
                if x["type"] == "state":
                    n += 1
                    if n % 2 == 0: print(json.dumps({k: x.get(k) for k in ("connected", "armed", "vel", "arm", "truth")} | {"mode": x["auto"]["mode"], "text": x["auto"]["text"]}), flush=True)
        async def beat():
            while True: await ws.send_json({"type": "drive", "x": 0, "y": 0, "theta": 0}); await asyncio.sleep(.066)
        async def cmd():
            loop = asyncio.get_running_loop()
            while True:
                l = await loop.run_in_executor(None, sys.stdin.readline)
                if not l: return
                await ws.send_json(json.loads(l))
        await asyncio.gather(rx(), beat(), cmd())
asyncio.run(m())
'''
page = subprocess.Popen([PY, "-c", WS], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(OUT / "ws.log", "w"), text=True, env=clean, start_new_session=True)
S, got = {}, {}
def reader():
    for l in page.stdout: S.update(json.loads(l))
threading.Thread(target=reader, daemon=True).start()
def tell(**m): page.stdin.write(json.dumps(m) + "\n"); page.stdin.flush()
rclpy.init(); n = rclpy.create_node("test", namespace="lekiwi_real"); count = {}
def sub(t, topic, qos=1):
    def f(m): got[topic] = m; count[topic] = count.get(topic, 0) + 1
    n.create_subscription(t, topic, f, qos)
latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
sub(JointState, "joint_states"); sub(Odometry, "odom"); sub(PoseStamped, "pose"); sub(OccupancyGrid, "map", latched); sub(Bool, "ros_control", latched); sub(PointCloud2, "cloud", latched)
sub(Image, "front/image_raw", qos_profile_sensor_data); sub(String, "robot_description", latched)
vel, arm = n.create_publisher(Twist, "cmd_vel", 1), n.create_publisher(JointState, "arm_cmd", 1)
def spin(s, tw=None):
    t = time.time()
    while time.time() - t < s:
        if tw: m = Twist(); m.linear.x, m.linear.y, m.angular.z = map(float, tw); vel.publish(m)
        rclpy.spin_once(n, timeout_sec=.02); 
        if tw: time.sleep(.03)
def until(f, s, what):
    t = time.time()
    while time.time() - t < s:
        rclpy.spin_once(n, timeout_sec=.05)
        try:
            if f(): return
        except KeyError: pass
    raise AssertionError(what)
ok = lambda s: print("ok  ", s, flush=True)
try:
    until(lambda: S["connected"] and got["joint_states"] and got["map"] and got["front/image_raw"] and got["robot_description"], 45, "no data")
    c0 = count["joint_states"]; spin(3); ok(f"joint_states {(count['joint_states'] - c0) / 3:.0f} Hz, picture {got['front/image_raw'].width}x{got['front/image_raw'].height}, map {got['map'].info.width}x{got['map'].info.height} cells")
    js = dict(zip(got["joint_states"].name, got["joint_states"].position)); assert abs(to_robot("elbow_flex", js["arm_elbow_flex"]) - S["arm"]["elbow_flex"]) < .5; ok("joint angles match the robot")
    spin(1, (.1, 0, 0)); assert S["truth"][0] == 0; ok("ignored while control is off")
    tell(type="enable"); until(lambda: S["armed"], 3, "enable"); spin(1, (.1, 0, 0)); assert abs(S["truth"][0]) < 1e-6; ok("ignored while only the page has control")
    tell(type="auto", mode="ros"); until(lambda: got["ros_control"].data, 3, "ros on")
    x0 = list(S["truth"]); spin(3, (.1, 0, 0)); spin(1); x1 = list(S["truth"]); d = x1[0] - x0[0]; assert .2 < d < .36, d; assert max(map(abs, S["vel"])) < .02; ok(f"cmd_vel forward {d*100:.0f} cm in 3 s, stops when the topic goes quiet")
    spin(2, (0, .1, 0)); spin(.7); y = S["truth"][1] - x1[1]; assert .1 < y < .25, y; a = S["truth"][2]; spin(2, (0, 0, .5)); spin(.7); w = S["truth"][2] - a; assert .6 < w < 1.2, w; ok(f"left {y*100:.0f} cm, turned left {math.degrees(w):.0f} deg")
    spin(1, (5, 0, 0)); v = S["vel"][0]; assert .2 < v <= .33, v; spin(.8); ok(f"5 m/s was limited to {v:.2f} m/s")
    m = JointState(name=["arm_shoulder_pan", "arm_gripper", "nonsense"], position=[to_model("shoulder_pan", 40), to_model("gripper", 70), 1.0]); arm.publish(m); before = S["arm"]["wrist_flex"]
    until(lambda: abs(S["arm"]["shoulder_pan"] - 40) < 1.5 and abs(S["arm"]["gripper"] - 70) < 1.5, 8, "arm"); assert abs(S["arm"]["wrist_flex"] - before) < 1; ok("arm_cmd moved only the joints it named")
    o, t = got["odom"].pose.pose.position, S["truth"]; g = got["pose"].pose.position; e = math.hypot(g.x - t[0], g.y - t[1]); assert e < .15, e; ok(f"pose is {e*100:.0f} cm from the truth")
    m = JointState(name=["arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex"], position=[to_model("shoulder_lift", -20), to_model("elbow_flex", 30), to_model("wrist_flex", 40)]); arm.publish(m); spin(4)
    until(lambda: got["cloud"].width > 2000, 25, "no 3D map"); import numpy as np
    c = np.frombuffer(bytes(got["cloud"].data), [("p", "<f4", 3), ("c", "u1", 4)]); assert len(c) == got["cloud"].width and -.01 <= c["p"][:, 2].min() and c["p"][:, 2].max() < 1.7 and np.abs(c["p"]).max() < 6 and c["c"][:, :3].mean() > 20
    ok(f"3D map with {len(c)} points")
    if hold:
        (OUT / "ready").write_text("1"); print("holding for the twin", flush=True); t = time.time()
        while time.time() - t < hold and not (OUT / "done").exists(): spin(.5)
    pos = got["pose"].pose; js = got["joint_states"]
    (OUT / "ros.json").write_text(json.dumps({"q": dict(zip(js.name, js.position)), "pose": [pos.position.x, pos.position.y, 2 * math.atan2(pos.orientation.z, pos.orientation.w)], "occupied": sum(v > 50 for v in got["map"].data)}))
    tell(type="stop"); until(lambda: not S["armed"] and not got["ros_control"].data, 3, "stop"); q = S["truth"][0]; spin(1, (.1, 0, 0)); assert abs(S["truth"][0] - q) < .02; ok("STOP on the page beats ROS 2")
    print("end to end: PASSED")
finally:
    for p in [page, *P]:
        try: os.killpg(p.pid, signal.SIGINT)
        except ProcessLookupError: pass
    time.sleep(1.5)
    for p in [page, *P]:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
