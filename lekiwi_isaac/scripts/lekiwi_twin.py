"""Digital twin: the LeKiwi in Isaac Sim copies the REAL robot, live, over ROS 2.

    ~/lekiwi_isaac/run_ros.sh      # terminal 1: real robot -> ROS 2
    ~/lekiwi_isaac/run_twin.sh     # terminal 2: this script

It listens to /lekiwi_real/joint_states, pose, map and cloud, and never sends anything to the robot.
The robot is placed kinematically (no physics): it goes exactly where the real one says it is.
The room is the control page's coloured 3D map; until there is one, orange blocks show the obstacles.
"""
import argparse
import json
import math
import os
import time

p = argparse.ArgumentParser()
p.add_argument("--headless", action="store_true")
p.add_argument("--scene", default=None, help="optional USD to show around the robot")
p.add_argument("--fps", type=float, default=15, help="pictures per second; low keeps the GPU free for the robot's vision")
p.add_argument("--seconds", type=float, default=0, help="stop by itself (for tests)")
p.add_argument("--report", default=None, help="folder for a picture and the final pose (for tests)")
args, _ = p.parse_known_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np
import omni.timeline
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.extensions import enable_extension
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, Vt

enable_extension("isaacsim.ros2.bridge")
app.update()

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState, PointCloud2

import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ros2_ws/src/lekiwi_connector"))
from lekiwi_connector.joints import CENTRE, GROUND  # noqa: E402

ROBOT = "/World/LeKiwi"
world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 30)
stage = omni.usd.get_context().get_stage()
UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(600.0)
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(1800.0)
UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, 25, 0))
if args.scene:
    add_reference_to_stage(os.path.abspath(args.scene), "/World/Scene")
else:       # plain floor with 1 m lines; needs no download
    def slab(path, size, at, colour):
        c = UsdGeom.Cube.Define(stage, path)
        c.CreateSizeAttr(1.0)
        c.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
        x = UsdGeom.Xformable(c)
        x.AddTranslateOp().Set(Gf.Vec3d(*at))
        x.AddScaleOp().Set(Gf.Vec3f(*size))
    slab("/World/Floor/base", (20, 20, 0.01), (0, 0, -0.006), (0.32, 0.34, 0.36))
    for i in range(-10, 11):
        slab(f"/World/Floor/x{i + 10}", (20, 0.01, 0.002), (0, i, 0), (0.55, 0.58, 0.6))
        slab(f"/World/Floor/y{i + 10}", (0.01, 20, 0.002), (i, 0, 0), (0.55, 0.58, 0.6))

add_reference_to_stage(os.path.join(ROOT, "assets/lekiwi/lekiwi.usd"), ROBOT)
art = None
for q in stage.Traverse():
    if str(q.GetPath()).startswith(ROBOT):
        if q.HasAPI(UsdPhysics.ArticulationRootAPI):
            art = str(q.GetPath())
        if q.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(q).CreateDisableGravityAttr(True)
        if q.IsA(UsdPhysics.RevoluteJoint):        # joints are set directly, so nothing may pull on them
            d = UsdPhysics.DriveAPI.Apply(q, "angular")
            d.CreateStiffnessAttr(0.0)
            d.CreateDampingAttr(0.0)

walls = UsdGeom.PointInstancer.Define(stage, "/World/RealMap")
block = UsdGeom.Cube.Define(stage, "/World/RealMap/block")
block.CreateSizeAttr(1.0)
block.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.6, 0.2)])
block_scale = UsdGeom.Xformable(block).AddScaleOp()
walls.CreatePrototypesRel().SetTargets([block.GetPath()])
walls.CreatePositionsAttr(Vt.Vec3fArray())
walls.CreateProtoIndicesAttr(Vt.IntArray())

room = UsdGeom.Mesh.Define(stage, "/World/RealRoom")       # one small block per point: the renderer ignores the colours of plain points
room.CreateSubdivisionSchemeAttr("none")
room.CreateDoubleSidedAttr(True)
for f in (room.CreatePointsAttr, room.CreateFaceVertexCountsAttr, room.CreateFaceVertexIndicesAttr):
    f()
room_colour = UsdGeom.PrimvarsAPI(room).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
UsdGeom.PrimvarsAPI(room).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
CORNERS = np.array([(x, y, z) for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)], np.float32) * 0.027
SIDES = np.array([4, 5, 7, 6, 0, 1, 5, 4, 1, 3, 7, 5, 3, 2, 6, 7, 2, 0, 4, 6], np.int32)       # top and four sides

world.reset()
robot = SingleArticulation(prim_path=art, name="lekiwi")
robot.initialize()
dofs = list(robot.dof_names)
set_camera_view(eye=np.array([-1.1, -1.0, 0.9]), target=np.array([0.0, 0.0, 0.12]))

if not args.headless:       # a smaller picture, scaled to the window, for the same reason
    try:
        from omni.kit.viewport.utility import get_active_viewport
        get_active_viewport().resolution = (1120, 630)
    except Exception as e:  # noqa: BLE001
        print("[twin] could not lower the resolution:", e)

# ----- ROS 2 -----
seen = {"joints": None, "pose": None, "map": None, "cloud": None, "t": 0.0, "n": 0}


def on_joints(m):
    seen["joints"], seen["t"] = dict(zip(m.name, m.position)), time.monotonic()
    seen["n"] += 1


def on_pose(m):
    o = m.pose.orientation
    seen["pose"] = np.array([m.pose.position.x, m.pose.position.y, 2 * math.atan2(o.z, o.w)])


rclpy.init()
node = rclpy.create_node("isaac_twin", namespace="lekiwi_real")
node.create_subscription(JointState, "joint_states", on_joints, 1)
node.create_subscription(PoseStamped, "pose", on_pose, 1)
node.create_subscription(OccupancyGrid, "map", lambda m: seen.update(map=m),
                         QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

node.create_subscription(PointCloud2, "cloud", lambda m: seen.update(cloud=m),
                         QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))


def show_cloud(m):
    n = m.width
    a = np.frombuffer(bytes(m.data), [("p", "<f4", 3), ("c", "u1", 4)], n)
    rgb = (a["c"][:, 2::-1] / 255.0) ** 1.5             # the scene's light is linear; a little brighter than the dark room
    with Sdf.ChangeBlock():
        if n:
            room.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy((a["p"][:, None] + CORNERS).reshape(-1, 3)))
            room.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy((SIDES + 8 * np.arange(n, dtype=np.int32)[:, None]).ravel()))
            room.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(5 * n, 4, np.int32)))
            room_colour.Set(Vt.Vec3fArray.FromNumpy(np.repeat(rgb.astype(np.float32), 8, 0)))
    (room.MakeVisible if n else room.MakeInvisible)()
    (walls.MakeInvisible if n else walls.MakeVisible)()
    return n


def show_map(m):
    w, h, r = m.info.width, m.info.height, m.info.resolution
    a = np.asarray(m.data, np.int8).reshape(h, w)
    j, i = np.where(a > 50)
    x, y = m.info.origin.position.x + (i + 0.5) * r, m.info.origin.position.y + (j + 0.5) * r
    block_scale.Set(Gf.Vec3f(r, r, 0.25))
    pts = np.stack([x, y, np.full(len(x), 0.125)], 1).astype(np.float32)
    walls.GetProtoIndicesAttr().Set(Vt.IntArray([0] * len(pts)))
    walls.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(pts) if len(pts) else Vt.Vec3fArray())
    return len(pts)


def near(a, b, k):
    """Move angle a towards b the short way round."""
    return a + k * math.atan2(math.sin(b - a), math.cos(b - a))


q, pose, live, blocks, points, t0 = np.zeros(len(dofs)), None, None, 0, 0, time.monotonic()
print(f"[twin] ready, waiting for the real robot on /lekiwi_real (ROS domain {os.environ.get('ROS_DOMAIN_ID', 0)})", flush=True)
while app.is_running() and rclpy.ok():
    t_frame = time.monotonic()
    for _ in range(12):
        rclpy.spin_once(node, timeout_sec=0)
    now_live = time.monotonic() - seen["t"] < 1.0 and seen["n"] > 0
    if now_live != live and (now_live or live):
        print("[twin] following the real robot" if now_live else "[twin] no data from the real robot: the twin is frozen", flush=True)
    live = now_live
    if seen["map"] is not None:
        blocks, seen["map"] = show_map(seen["map"]), None
    if seen["cloud"] is not None:
        t, points, seen["cloud"] = time.monotonic(), show_cloud(seen["cloud"]), None
        print(f"[twin] 3D map: {points} points, shown in {(time.monotonic() - t) * 1e3:.0f} ms", flush=True)
    if live and seen["pose"] is not None:
        g = seen["pose"]
        first = pose is None or math.hypot(*(g[:2] - pose[:2])) > 0.5       # a restarted map jumps
        k = 1.0 if first else 0.5                                            # smooths 25 Hz data to the screen
        pose = g.copy() if first else np.array([*(pose[:2] + k * (g[:2] - pose[:2])), near(pose[2], g[2], k)])
        for i, n in enumerate(dofs):
            if n in seen["joints"]:
                q[i] = near(q[i], seen["joints"][n], k)
    if world.is_playing() and pose is not None:
        c, s, yaw = math.cos(pose[2]), math.sin(pose[2]), pose[2] - math.pi / 2      # the model's front is +y
        ox, oy = -CENTRE[1], CENTRE[0]
        robot.set_world_pose(np.array([pose[0] + c * ox - s * oy, pose[1] + s * ox + c * oy, GROUND]),
                             np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
        robot.set_joint_positions(q)
        robot.set_joint_velocities(np.zeros(len(dofs)))
        robot.set_linear_velocity(np.zeros(3))
        robot.set_angular_velocity(np.zeros(3))
    world.step(render=True)
    time.sleep(max(0.0, 1 / args.fps - (time.monotonic() - t_frame)))
    if args.seconds and time.monotonic() - t0 > args.seconds:
        break

if args.report:
    import omni.replicator.core as rep
    from PIL import Image
    os.makedirs(args.report, exist_ok=True)
    c = pose if pose is not None else np.zeros(3)
    pics = {"side": ([c[0] + 0.15, c[1] - 0.8, 0.35], [c[0] + 0.05, c[1], 0.13]), "room": ([c[0] - 2.6, c[1] - 2.2, 2.6], [c[0] + 0.4, c[1], 0])}
    for name, (eye, at) in pics.items():
        cam = rep.create.camera(position=tuple(float(v) for v in eye), look_at=tuple(float(v) for v in at), focal_length=22, clipping_range=(0.01, 100.0))
        ann = rep.AnnotatorRegistry.get_annotator("rgb")
        ann.attach(rep.create.render_product(cam, (900, 600)))
        for _ in range(25):
            world.step(render=True)
        Image.fromarray(np.asarray(ann.get_data())[..., :3]).save(os.path.join(args.report, f"{name}.png"))
    at, rot = robot.get_world_pose()
    view = robot._articulation_view._physics_view
    links = dict(zip(view.shared_metatype.link_names, np.asarray(view.get_link_transforms())[0].tolist()))
    json.dump({"messages": seen["n"], "pose": None if pose is None else pose.tolist(), "root": at.tolist(), "rot": rot.tolist(),
               "q": dict(zip(dofs, np.asarray(robot.get_joint_positions()).tolist())), "blocks": blocks, "points": points, "links": links},
              open(os.path.join(args.report, "twin.json"), "w"))
rclpy.try_shutdown()
app.close()
