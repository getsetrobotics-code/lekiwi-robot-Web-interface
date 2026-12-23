"""LeKiwi in Isaac Sim 5.1 with the internal ROS 2 Humble bridge.

Run (headless is recommended on a 6 GB GPU):
    source ~/lekiwi_isaac/setup_env.sh
    lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --headless
    lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --scene /path/to/your_warehouse.usd
    lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --task pickplace
    lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --list-joints     # print joints and exit

It only ever adds /World/LeKiwi (+ /World/LeKiwiGraph, optional /World/LeKiwiTask). With --scene it
REFERENCES your stage read-only into /World/Scene, it never edits or saves it.

Base model: the 3 omni wheels cannot strafe with plain cylinder colliders, so the chassis is driven
by setting body-frame x/y/yaw velocity directly, while the wheel joints are spun with the exact
kiwi inverse kinematics so the visuals and wheel joint_states are correct.
"""
import argparse
import math
import os
import re
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--scene", default=None, help="optional USD (e.g. your warehouse) referenced as /World/Scene")
p.add_argument("--task", default="none", choices=["none", "pickplace"])
p.add_argument("--headless", action="store_true")
p.add_argument("--list-joints", action="store_true")
args, _ = p.parse_known_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np
import yaml
import omni.graph.core as og
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics

enable_extension("isaacsim.ros2.bridge")
app.update()

ROOT = os.environ.get("LEKIWI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
cfg_path = args.config or os.path.join(ROOT, "config", "lekiwi.yaml")
with open(cfg_path) as f:
    raw = f.read().replace("${LEKIWI_ROOT}", ROOT)
CFG = yaml.safe_load(raw)

ROBOT = CFG["robot"]["prim_path"]
TOP = CFG["ros"]["topics"]
GRAPH = "/World/LeKiwiGraph"

# ----------------------------------------------------------------------------- world / scene
world = World(stage_units_in_meters=1.0, physics_dt=1 / 120.0, rendering_dt=1 / 30.0)
stage = omni.usd.get_context().get_stage()

if args.scene:
    add_reference_to_stage(os.path.abspath(args.scene), "/World/Scene")
else:
    world.scene.add_default_ground_plane()
    UsdLux.DistantLight.Define(stage, Sdf.Path("/World/LeKiwiSun")).CreateIntensityAttr(2500.0)

def die(msg):
    # Kit's sys.exit hook crashes on string args, so print and exit with a code instead
    print(f"[lekiwi] ERROR: {msg}", file=sys.stderr, flush=True)
    app.close()
    sys.exit(1)


usd_path = CFG["robot"]["usd_path"]
if not os.path.exists(usd_path):
    die(f"{usd_path} missing. Run scripts/import_lekiwi_urdf.py first.")
add_reference_to_stage(usd_path, ROBOT)

x, y, yaw = CFG["robot"]["spawn_xy_yaw"]
xf = UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT))
xf.ClearXformOpOrder()
xf.AddTranslateOp().Set(Gf.Vec3d(x, y, CFG["robot"]["spawn_z"]))
xf.AddRotateZOp().Set(float(yaw))


# ----------------------------------------------------------------------------- joint discovery
def all_joints():
    out = []
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(ROBOT):
            continue
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            out.append(prim)
    return out


joint_prims = all_joints()
joint_names = [j.GetName() for j in joint_prims]
if args.list_joints:
    print("[lekiwi] joints found:")
    for n in joint_names:
        print("   ", n)
    app.close()
    sys.exit(0)


def match(pattern):
    r = re.compile(pattern, re.I)
    hits = [n for n in joint_names if r.search(n)]
    return hits[0] if hits else None


arm_names, wheel_names, wheel_angles = [], [], []
for a in CFG["joints"]["arm"]:
    n = match(a["pattern"])
    if n is None:
        die(f"no joint matches arm '{a['key']}' ({a['pattern']}). Found: {joint_names}")
    arm_names.append(n)
for w in CFG["joints"]["wheels"]:
    n = match(w["pattern"])
    if n is None:
        die(f"no joint matches wheel '{w['key']}' ({w['pattern']}). Found: {joint_names}")
    wheel_names.append(n)
    wheel_angles.append(math.radians(w["angle_deg"]))
print("[lekiwi] arm joints   :", arm_names)
print("[lekiwi] wheel joints :", wheel_names)

# drives: arm = position PD, wheels = velocity (stiffness 0)
ad = CFG["arm_drive"]
for j in joint_prims:
    kind = "angular" if j.IsA(UsdPhysics.RevoluteJoint) else "linear"
    drive = UsdPhysics.DriveAPI.Get(j, kind) or UsdPhysics.DriveAPI.Apply(j, kind)
    if j.GetName() in wheel_names:
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(100.0)
        drive.CreateMaxForceAttr(5.0)
    elif j.GetName() in arm_names:
        drive.CreateStiffnessAttr(ad["stiffness"])
        drive.CreateDampingAttr(ad["damping"])
        drive.CreateMaxForceAttr(ad["max_force"])

# find the articulation root + a base link prim
art_root = None
for prim in stage.Traverse():
    if str(prim.GetPath()).startswith(ROBOT) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        art_root = str(prim.GetPath())
        break
if art_root is None:  # URDF importer sometimes leaves it on the robot prim; apply if missing
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(ROBOT))
    art_root = ROBOT


def find_link(pattern):
    r = re.compile(pattern, re.I)
    for prim in stage.Traverse():
        s = str(prim.GetPath())
        if s.startswith(ROBOT) and prim.IsA(UsdGeom.Xform) and r.search(prim.GetName()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return s
    return art_root


base_link = find_link(CFG["cameras"]["front"]["link_pattern"])

# ----------------------------------------------------------------------------- optional task scene
if args.task == "pickplace":
    t = CFG["task_pickplace"]
    tx, ty = t["table_xy"]
    sx, sy, sz = t["table_size"]
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid

    world.scene.add(FixedCuboid(prim_path="/World/LeKiwiTask/table", name="lk_table",
                                position=np.array([tx, ty, sz / 2]), scale=np.array([sx, sy, sz]),
                                color=np.array([0.55, 0.4, 0.25])))
    cs = t["cube_size"]
    world.scene.add(DynamicCuboid(prim_path="/World/LeKiwiTask/cube", name="lk_cube",
                                  position=np.array([tx, ty, sz + cs / 2 + 0.002]),
                                  scale=np.array([cs, cs, cs]), mass=0.03,
                                  color=np.array([0.9, 0.1, 0.1])))


# ----------------------------------------------------------------------------- cameras
def add_camera(name, spec):
    link = find_link(spec["link_pattern"])
    path = f"{link}/lekiwi_{name}_cam"
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(18.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
    cxf = UsdGeom.Xformable(cam)
    cxf.AddTranslateOp().Set(Gf.Vec3d(*spec["translation"]))
    # USD camera looks down -Z; rotate so it looks along +X of the link
    r = spec["rpy_deg"]
    cxf.AddRotateXYZOp().Set(Gf.Vec3f(90 + r[0], r[1], -90 + r[2]))
    return path


cams = {}
if CFG["cameras"]["enabled"]:
    cams["front"] = add_camera("front", CFG["cameras"]["front"])
    cams["wrist"] = add_camera("wrist", CFG["cameras"]["wrist"])

# ----------------------------------------------------------------------------- ROS 2 graph
keys = og.Controller.Keys
nodes = [
    ("tick", "omni.graph.action.OnPlaybackTick"),
    ("ctx", "isaacsim.ros2.bridge.ROS2Context"),
    ("simtime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
    ("clock", "isaacsim.ros2.bridge.ROS2PublishClock"),
    ("jstate_pub", "isaacsim.ros2.bridge.ROS2PublishJointState"),
    ("arm_sub", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
    ("arm_ctl", "isaacsim.core.nodes.IsaacArticulationController"),
    ("twist_sub", "isaacsim.ros2.bridge.ROS2SubscribeTwist"),
    ("odom_calc", "isaacsim.core.nodes.IsaacComputeOdometry"),
    ("odom_pub", "isaacsim.ros2.bridge.ROS2PublishOdometry"),
]
connect = [
    ("tick.outputs:tick", "clock.inputs:execIn"),
    ("tick.outputs:tick", "jstate_pub.inputs:execIn"),
    ("tick.outputs:tick", "arm_sub.inputs:execIn"),
    ("tick.outputs:tick", "arm_ctl.inputs:execIn"),
    ("tick.outputs:tick", "twist_sub.inputs:execIn"),
    ("tick.outputs:tick", "odom_calc.inputs:execIn"),
    ("tick.outputs:tick", "odom_pub.inputs:execIn"),
    ("ctx.outputs:context", "clock.inputs:context"),
    ("ctx.outputs:context", "jstate_pub.inputs:context"),
    ("ctx.outputs:context", "arm_sub.inputs:context"),
    ("ctx.outputs:context", "twist_sub.inputs:context"),
    ("ctx.outputs:context", "odom_pub.inputs:context"),
    ("simtime.outputs:simulationTime", "clock.inputs:timeStamp"),
    ("simtime.outputs:simulationTime", "jstate_pub.inputs:timeStamp"),
    ("simtime.outputs:simulationTime", "odom_pub.inputs:timeStamp"),
    ("arm_sub.outputs:jointNames", "arm_ctl.inputs:jointNames"),
    ("arm_sub.outputs:positionCommand", "arm_ctl.inputs:positionCommand"),
    ("odom_calc.outputs:position", "odom_pub.inputs:position"),
    ("odom_calc.outputs:orientation", "odom_pub.inputs:orientation"),
    ("odom_calc.outputs:linearVelocity", "odom_pub.inputs:linearVelocity"),
    ("odom_calc.outputs:angularVelocity", "odom_pub.inputs:angularVelocity"),
]
values = [
    ("ctx.inputs:domain_id", int(os.environ.get("ROS_DOMAIN_ID", 0))),
    ("clock.inputs:topicName", TOP["clock"]),
    ("jstate_pub.inputs:topicName", TOP["joint_states"]),
    ("arm_sub.inputs:topicName", TOP["arm_cmd"]),
    ("twist_sub.inputs:topicName", TOP["cmd_vel"]),
    ("odom_pub.inputs:topicName", TOP["odom"]),
    ("odom_pub.inputs:chassisFrameId", "lekiwi_base_link"),
    ("odom_pub.inputs:odomFrameId", "lekiwi_odom"),
    ("jstate_pub.inputs:targetPrim", [Sdf.Path(art_root)]),
    ("arm_ctl.inputs:targetPrim", [Sdf.Path(art_root)]),
    ("odom_calc.inputs:chassisPrim", [Sdf.Path(base_link)]),
]

# camera publishers
for name, path in cams.items():
    nodes += [
        (f"rp_{name}", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        (f"cam_{name}", "isaacsim.ros2.bridge.ROS2CameraHelper"),
    ]
    connect += [
        ("tick.outputs:tick", f"rp_{name}.inputs:execIn"),
        (f"rp_{name}.outputs:execOut", f"cam_{name}.inputs:execIn"),
        (f"rp_{name}.outputs:renderProductPath", f"cam_{name}.inputs:renderProductPath"),
        ("ctx.outputs:context", f"cam_{name}.inputs:context"),
    ]
    values += [
        (f"rp_{name}.inputs:cameraPrim", [Sdf.Path(path)]),
        (f"rp_{name}.inputs:width", CFG["cameras"]["width"]),
        (f"rp_{name}.inputs:height", CFG["cameras"]["height"]),
        (f"cam_{name}.inputs:topicName", TOP[f"{name}_rgb"]),
        (f"cam_{name}.inputs:type", "rgb"),
        (f"cam_{name}.inputs:frameId", f"lekiwi_{name}_cam"),
    ]

og.Controller.edit({"graph_path": GRAPH, "evaluator_name": "execution"},
                   {keys.CREATE_NODES: nodes, keys.CONNECT: connect, keys.SET_VALUES: values})

# ----------------------------------------------------------------------------- run
world.reset()
robot = SingleArticulation(prim_path=art_root, name="lekiwi")
robot.initialize()
dof_names = list(robot.dof_names)
wheel_idx = np.array([dof_names.index(n) for n in wheel_names])
print("[lekiwi] articulation dofs:", dof_names)

B = CFG["base"]
R, L = B["wheel_radius"], B["base_radius"]
ang = np.array(wheel_angles)
# wheel i linear speed at its contact = -sin(a)*vx + cos(a)*vy + L*wz  (wheel drive direction tangent)
J = np.stack([-np.sin(ang), np.cos(ang), np.full(3, L)], axis=1) / R
twist_attr_lin = og.Controller.attribute(f"{GRAPH}/twist_sub.outputs:linearVelocity")
twist_attr_ang = og.Controller.attribute(f"{GRAPH}/twist_sub.outputs:angularVelocity")
last_cmd_t = 0.0
last_cmd = np.zeros(3)


def _vec3(v):
    """OmniGraph returns None or a numpy array; never use `or` on an array."""
    if v is None:
        return np.zeros(3)
    a = np.asarray(v, dtype=float).reshape(-1)
    return a[:3] if a.size >= 3 else np.zeros(3)

print("[lekiwi] ready. topics:", {k: v for k, v in TOP.items()})
while app.is_running():
    world.step(render=not args.headless)
    if not world.is_playing():
        continue
    lin = _vec3(twist_attr_lin.get())
    angv = _vec3(twist_attr_ang.get())
    cmd = np.array([lin[0], lin[1], angv[2]])
    if np.any(np.abs(cmd) > 1e-6):
        last_cmd, last_cmd_t = cmd, time.time()
    elif time.time() - last_cmd_t > B["cmd_timeout"]:
        last_cmd = np.zeros(3)
    c = last_cmd
    vx = float(np.clip(c[0], -B["max_lin_vel"], B["max_lin_vel"]))
    vy = float(np.clip(c[1], -B["max_lin_vel"], B["max_lin_vel"]))
    wz = float(np.clip(c[2], -B["max_ang_vel"], B["max_ang_vel"]))

    # body-frame -> world-frame chassis velocity, keep z velocity for gravity/contacts
    _, quat = robot.get_world_pose()  # (w, x, y, z)
    w, qx, qy, qz = quat
    th = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    cur = robot.get_linear_velocity()
    robot.set_linear_velocity(np.array([vx * math.cos(th) - vy * math.sin(th),
                                        vx * math.sin(th) + vy * math.cos(th), cur[2]]))
    cur_w = robot.get_angular_velocity()
    robot.set_angular_velocity(np.array([cur_w[0], cur_w[1], wz]))

    # visual wheel spin from the same kinematics
    robot.apply_action(ArticulationAction(joint_velocities=J @ np.array([vx, vy, wz]),
                                          joint_indices=wheel_idx))

app.close()
