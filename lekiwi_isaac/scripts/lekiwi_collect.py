"""LeKiwi vision-guided pick-and-place demo generator (table A -> table B) for VLA training.

    source ~/lekiwi_isaac/setup_env.sh
    lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_collect.py --list-tables           # SimReady table candidates
    lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_collect.py --snapshot               # calibrate + save camera/debug images
    lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_collect.py --episodes 100 --headless

What it does (no ROS needed)
  * measures the gripper from the USD meshes: open/closed joint values, approach axis, grasp point
  * mounts a FRONT camera (chassis) and a WRIST camera (gripper, looking at the grasp point)
  * solves position + orientation IK once for six waypoints and picks the base standoff that works
  * per episode: FRONT camera finds the cube and the base docks to it, WRIST camera refines the grasp
    (cube position from the image, corrections through the stored IK Jacobian), grasp is verified
    (jaw stall + cube lifted), base strafes to table B, places, retreats; success-checked, only
    successful episodes are saved (front/wrist images, 9-D state/action in LeRobot LeKiwi layout)
"""
import argparse
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lekiwi_geom as G  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default=None)
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--out", default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--headless", action="store_true")
p.add_argument("--list-links", action="store_true")
p.add_argument("--list-tables", action="store_true", help="list SimReady table assets found on the asset server")
p.add_argument("--snapshot", action="store_true", help="calibrate, run ONE unrecorded episode, save PNGs to data/snapshots")
p.add_argument("--table-usd", default=None, help="SimReady table USD (relative to the assets root, or a full path/URL)")
p.add_argument("--no-simready", action="store_true", help="use plain boxes for the tables")
p.add_argument("--max-attempts", type=int, default=0)
args, _ = p.parse_known_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np
import yaml
import omni.client
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROOT = os.environ.get("LEKIWI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
with open(args.config or os.path.join(ROOT, "config", "lekiwi.yaml")) as f:
    CFG = yaml.safe_load(f.read().replace("${LEKIWI_ROOT}", ROOT))
ROBOT = CFG["robot"]["prim_path"]
C = CFG.get("collect", {})
IKC = CFG.get("ik", {})
CAMC = CFG["cameras"]
rng = np.random.default_rng(args.seed)


def die(msg):
    print(f"[collect] ERROR: {msg}", file=sys.stderr, flush=True)
    app.close()
    sys.exit(1)


# ----------------------------------------------------------------------------- SimReady discovery
def discover_tables(root, max_calls=150):
    roots = ["Isaac/Environments/Simple_Warehouse/Props", "Isaac/Props",
             "NVIDIA/Assets/DigitalTwin/Assets/Warehouse", "NVIDIA/Assets/ArchVis"]
    queue = [(f"{root}/{r}", 0) for r in roots]
    found, calls = [], 0
    while queue and calls < max_calls:
        url, depth = queue.pop(0)
        calls += 1
        res, entries = omni.client.list(url)
        if res != omni.client.Result.OK:
            continue
        for e in entries:
            name = e.relative_path
            full = url.rstrip("/") + "/" + name
            if e.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN:
                if depth < 3 and not re.search(r"texture|material|thumb|looks", name, re.I):
                    queue.append((full, depth + 1))
            elif (re.search(r"table|desk|bench", name, re.I) and name.lower().endswith((".usd", ".usda", ".usdc"))
                  and not re.search(r"_mat|material|texture|thumb|tablet", name, re.I)):
                found.append(full)
    return found


ASSETS_ROOT = get_assets_root_path()
if args.list_tables:
    if not ASSETS_ROOT:
        die("no Isaac assets root found (offline?)")
    print(f"[tables] searching {ASSETS_ROOT} ...")
    for u in discover_tables(ASSETS_ROOT):
        print("   ", u[len(ASSETS_ROOT) + 1:])
    app.close()
    sys.exit(0)

# ----------------------------------------------------------------------------- scene + robot
world = World(stage_units_in_meters=1.0, physics_dt=1 / 120.0, rendering_dt=1 / 30.0)
stage = omni.usd.get_context().get_stage()
world.scene.add_default_ground_plane()
UsdLux.DistantLight.Define(stage, Sdf.Path("/World/LeKiwiSun")).CreateIntensityAttr(2500.0)

usd_path = CFG["robot"]["usd_path"]
if not os.path.exists(usd_path):
    die(f"{usd_path} missing. Run import_lekiwi_urdf.py first.")
add_reference_to_stage(usd_path, ROBOT)
sp = CFG["robot"]["spawn_xy_yaw"]
xf = UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT))
xf.ClearXformOpOrder()
xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5))      # far from everything while geometry is measured

# --- joints
joint_prims = [j for j in stage.Traverse() if str(j.GetPath()).startswith(ROBOT)
               and (j.IsA(UsdPhysics.RevoluteJoint) or j.IsA(UsdPhysics.PrismaticJoint))]
joint_names = [j.GetName() for j in joint_prims]


def match(pattern, names):
    r = re.compile(pattern, re.I)
    return next((n for n in names if r.search(n)), None)


arm_names, wheel_names = [], []
for a in CFG["joints"]["arm"]:
    arm_names.append(match(a["pattern"], joint_names) or die(f"no joint for arm {a['key']}: {joint_names}"))
for w in CFG["joints"]["wheels"]:
    wheel_names.append(match(w["pattern"], joint_names) or die(f"no joint for wheel {w['key']}: {joint_names}"))
wheel_angles = [math.radians(w["angle_deg"]) for w in CFG["joints"]["wheels"]]

# limits: the importer leaves them unlimited; config can override (degrees, by key)
lim = {}
for a, n in zip(CFG["joints"]["arm"], arm_names):
    lo, hi = (-180.0, 90.0 if a["key"] == "gripper" else 180.0)
    if a["key"] == "gripper":
        lo = -90.0
    ov = (CFG.get("joint_limits_deg") or {}).get(a["key"])
    if ov:
        lo, hi = ov
    lim[n] = (math.radians(lo), math.radians(hi))
arm_lo = np.array([lim[n][0] for n in arm_names])
arm_hi = np.array([lim[n][1] for n in arm_names])

ad = CFG["arm_drive"]
for j in joint_prims:
    kind = "angular" if j.IsA(UsdPhysics.RevoluteJoint) else "linear"
    d = UsdPhysics.DriveAPI.Get(j, kind) or UsdPhysics.DriveAPI.Apply(j, kind)
    if j.GetName() in wheel_names:
        d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(100.0); d.CreateMaxForceAttr(5.0)
    elif j.GetName() in arm_names:
        d.CreateStiffnessAttr(ad["stiffness"]); d.CreateDampingAttr(ad["damping"]); d.CreateMaxForceAttr(ad["max_force"])

# --- kinematic graph from the USD joints
edges = []
for q in stage.Traverse():
    if str(q.GetPath()).startswith(ROBOT) and q.IsA(UsdPhysics.Joint):
        J = UsdPhysics.Joint(q)
        t0, t1 = J.GetBody0Rel().GetTargets(), J.GetBody1Rel().GetTargets()
        edges.append({"name": q.GetName(), "fixed": q.IsA(UsdPhysics.FixedJoint),
                      "b0": str(t0[0]) if t0 else None, "b1": str(t1[0]) if t1 else None})
by_name = {e["name"]: e for e in edges}
children = {}
for e in edges:
    if e["b0"] and e["b1"]:
        children.setdefault(e["b0"], []).append(e["b1"])
bodies = {b for e in edges for b in (e["b0"], e["b1"]) if b}
has_parent = {e["b1"] for e in edges if e["b0"] and e["b1"]}


def descendants(start):
    seen, stack = {start}, [start]
    while stack:
        for c in children.get(stack.pop(), []):
            if c not in seen:
                seen.add(c); stack.append(c)
    return seen


roots = [b for b in bodies if b not in has_parent]
if not roots:
    die("could not find the base link from the USD joints")
BASE_LINK = max(roots, key=lambda b: len(descendants(b)))


def fixed_group(body):
    adj = {}
    for e in edges:
        if e["fixed"] and e["b0"] and e["b1"]:
            adj.setdefault(e["b0"], set()).add(e["b1"]); adj.setdefault(e["b1"], set()).add(e["b0"])
    seen, stack = {body}, [body]
    while stack:
        for c in adj.get(stack.pop(), ()):
            if c not in seen:
                seen.add(c); stack.append(c)
    return seen


pan_e, grip_e = by_name[arm_names[0]], by_name[arm_names[5]]
ARM_LINKS = descendants(pan_e["b1"])
EE_BODY, MJ_BODY = grip_e["b0"], grip_e["b1"]
if args.list_links:
    print("[collect] base link:", BASE_LINK, "| ee (fixed jaw side):", EE_BODY, "| moving jaw:", MJ_BODY)
    for b in sorted(bodies):
        print("   ", b)
    app.close(); sys.exit(0)


def mesh_points(link_paths, frame_path, max_pts=4000):
    """all mesh vertices of the given links, expressed in frame_path's local frame (static USD pose)"""
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    inv = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(frame_path)).GetInverse()
    out = []
    for lp in link_paths:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(lp), Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh):
                pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if pts is None or len(pts) == 0:
                    continue
                A = np.array(xc.GetLocalToWorldTransform(prim) * inv)
                out.append(np.asarray(pts, float).reshape(-1, 3) @ A[:3, :3] + A[3, :3])
    if not out:
        die(f"no mesh geometry found under {list(link_paths)[:3]}...")
    P = np.concatenate(out)
    if len(P) > max_pts:
        P = P[rng.choice(len(P), max_pts, replace=False)]
    return P


def origin_in(frame_path, link_path):
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    A = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(link_path))
                 * xc.GetLocalToWorldTransform(stage.GetPrimAtPath(frame_path)).GetInverse())
    return A[3, :3].copy()


PTS_F = mesh_points(fixed_group(EE_BODY), EE_BODY)
PTS_M = mesh_points(fixed_group(MJ_BODY), MJ_BODY)
PTS_CH = mesh_points(bodies - ARM_LINKS, BASE_LINK, 8000)
arm_base_L = origin_in(BASE_LINK, pan_e["b1"])
ch_mid = 0.5 * (PTS_CH.min(0) + PTS_CH.max(0))
fwd_dir = arm_base_L[:2] - ch_mid[:2]
if CFG["robot"].get("forward_deg") is not None:
    PHI = math.radians(CFG["robot"]["forward_deg"])
elif np.linalg.norm(fwd_dir) < 0.02:
    PHI = 0.0
    print("[collect] arm base is at the chassis centre: assuming forward = +x (set robot.forward_deg to override)")
else:
    PHI = G.snap_90(math.atan2(fwd_dir[1], fwd_dir[0]))
PCH_B = PTS_CH @ G.Rz(-PHI).T                       # chassis points in the "forward = +x" frame B
CH_FRONT = float(np.percentile(PCH_B[:, 0], 99.5))
print(f"[collect] base link {BASE_LINK.split('/')[-1]} | forward = {math.degrees(PHI):.0f} deg in the link frame | "
      f"chassis front at x_B={CH_FRONT:.3f} m, half-width {float(np.percentile(np.abs(PCH_B[:, 1]), 99)):.3f} m")
print(f"[collect] gripper: fixed side '{EE_BODY.split('/')[-1]}' ({len(PTS_F)} pts) | moving jaw '{MJ_BODY.split('/')[-1]}' ({len(PTS_M)} pts)")

# --- task objects (far away until the layout is known)
FAR = np.array([0.0, 40.0, 0.0])
CS = CFG["task_pickplace"]["cube_size"]
tableA = world.scene.add(FixedCuboid(prim_path="/World/LeKiwiTask/tableA", name="tableA", position=FAR + [0, 0, 0.05],
                                     scale=np.array([0.2, 0.4, 0.1]), color=np.array([0.55, 0.4, 0.25])))
tableB = world.scene.add(FixedCuboid(prim_path="/World/LeKiwiTask/tableB", name="tableB", position=FAR + [5, 0, 0.05],
                                     scale=np.array([0.2, 0.4, 0.1]), color=np.array([0.25, 0.4, 0.55])))
cube = world.scene.add(DynamicCuboid(prim_path="/World/LeKiwiTask/cube", name="cube", position=FAR + [10, 0, 0.5],
                                     scale=np.array([CS, CS, CS]), mass=0.03, color=np.array([0.9, 0.1, 0.1])))
mat = PhysicsMaterial(prim_path="/World/LeKiwiTask/grip_mat", static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
cube.apply_physics_material(mat)
GRIP_GROUP = fixed_group(EE_BODY) | fixed_group(MJ_BODY)
for _ in range(6):                                   # the importer made the collision meshes instanceable: un-instance them
    changed = False
    for g_ in GRIP_GROUP:
        for q in Usd.PrimRange(stage.GetPrimAtPath(g_)):
            if q.IsInstance():
                q.SetInstanceable(False); changed = True
    if not changed:
        break
n_bound = 0
for g_ in GRIP_GROUP:
    for q in Usd.PrimRange(stage.GetPrimAtPath(g_), Usd.TraverseInstanceProxies()):
        if q.HasAPI(UsdPhysics.CollisionAPI) and not q.IsInstanceProxy():
            UsdShade.MaterialBindingAPI.Apply(q).Bind(UsdShade.Material(mat.prim), UsdShade.Tokens.weakerThanDescendants, "physics")
            n_bound += 1
print(f"[collect] high-friction material bound to {n_bound} gripper collision prims")

# ----------------------------------------------------------------------------- physics handles
world.reset()
world.play()
robot = SingleArticulation(prim_path=next((str(q.GetPath()) for q in stage.Traverse() if str(q.GetPath()).startswith(ROBOT)
                                           and q.HasAPI(UsdPhysics.ArticulationRootAPI)), ROBOT), name="lekiwi")
robot.initialize()
class LinkPose:
    """world pose of one articulation link, read from the articulation's physics view (links of an
    articulation cannot be wrapped in a separate rigid-body view)"""
    def __init__(self, link_path):
        self.name = link_path.rstrip("/").split("/")[-1]
        self.idx = None

    def get_world_pose(self):
        pv = robot._articulation_view._physics_view
        if self.idx is None:
            names = list(pv.shared_metatype.link_names)
            if self.name not in names:
                die(f"link '{self.name}' not found in the articulation; links: {names}")
            self.idx = names.index(self.name)
        t = np.asarray(pv.get_link_transforms())[0, self.idx]        # x y z qx qy qz qw
        return t[:3].astype(float), np.array([t[6], t[3], t[4], t[5]], float)


ee, mj, base_prim = LinkPose(EE_BODY), LinkPose(MJ_BODY), LinkPose(BASE_LINK)
dof_names = list(robot.dof_names)
arm_idx = np.array([dof_names.index(n) for n in arm_names])
wheel_idx = np.array([dof_names.index(n) for n in wheel_names])
B_ = CFG["base"]
ang = np.array(wheel_angles)
JW = np.stack([-np.sin(ang), np.cos(ang), np.full(3, B_["base_radius"])], axis=1) / B_["wheel_radius"]
STEP_N, REC, ROOT_Z = 0, None, 0.05


def base_R(qb):
    return G.quat_to_mat(qb) @ G.Rz(PHI)                 # B -> world


def base_pose():
    pb, qb = robot.get_world_pose()
    return np.asarray(pb, float), G.yaw_of(qb) + PHI


def teleport_arm(q6):
    q6 = np.asarray(q6, float)
    robot.set_joint_positions(q6, joint_indices=arm_idx)
    robot.set_joint_velocities(np.zeros(6), joint_indices=arm_idx)
    robot.apply_action(ArticulationAction(joint_positions=q6, joint_indices=arm_idx))
    robot.set_linear_velocity(np.zeros(3)); robot.set_angular_velocity(np.zeros(3))


def reset_robot(xy, q6, z=None):
    robot.set_world_pose(position=np.array([xy[0], xy[1], ROOT_Z if z is None else z]), orientation=G.yaw_quat(-PHI))
    teleport_arm(q6)
    robot.set_joint_velocities(np.zeros(len(dof_names)))


HOME = np.zeros(6)
reset_robot([0.0, 0.0], HOME, z=0.08)
for _ in range(90):
    world.step(render=False)
ROOT_Z = float(robot.get_world_pose()[0][2])
dpose = np.linalg.norm(np.asarray(robot.get_world_pose()[0]) - np.asarray(base_prim.get_world_pose()[0]))
print(f"[collect] robot root rests at z={ROOT_Z:.3f}" + ("" if dpose < 0.01 else f"  (WARNING: articulation root and base link differ by {dpose:.3f} m)"))


# ----------------------------------------------------------------------------- gripper calibration (from the real meshes)
def calibrate_gripper():
    tip_m = PTS_M[np.argmax(np.linalg.norm(PTS_M, axis=1))]            # jaw tip = farthest vertex from the jaw pivot
    qs = np.linspace(max(arm_lo[5], -1.6), min(arm_hi[5], 1.6), 25)
    gaps, tips = [], []
    piv = None
    for qg in qs:
        teleport_arm(np.append(np.zeros(5), qg))
        world.step(render=False)
        pf, qf = ee.get_world_pose(); pm, qm = mj.get_world_pose()
        Rf, Rm = G.quat_to_mat(qf), G.quat_to_mat(qm)
        tip_f = Rf.T @ (Rm @ tip_m + np.asarray(pm) - np.asarray(pf))
        piv = Rf.T @ (np.asarray(pm) - np.asarray(pf))
        gaps.append(float(np.min(np.linalg.norm(PTS_F - tip_f, axis=1))))
        tips.append(tip_f)
    gaps = np.array(gaps)
    i0 = int(np.argmin(gaps))
    side = 1.0 if (gaps[i0:].max() >= gaps[:i0 + 1].max()) else -1.0         # direction in which the jaw opens
    want = CS + 0.035
    cand = [i for i in range(len(qs)) if (qs[i] - qs[i0]) * side > 0]
    if not cand or gaps[cand].max() < CS + 0.01:
        print("[collect] gripper gap table (joint rad -> jaw-tip gap m):")
        for q_, g_ in zip(qs, gaps):
            print(f"      {q_:6.2f} {g_:.3f}")
        die("the gripper cannot open wide enough for the cube in the tested range; check joint_limits_deg.gripper")
    io = min(cand, key=lambda i: abs(gaps[i] - want))
    q_open, q_touch = float(qs[io]), float(qs[i0])
    q_closed = q_touch - side * 0.12
    teleport_arm(np.append(np.zeros(5), q_open)); world.step(render=False)
    pf, qf = ee.get_world_pose(); pm, qm = mj.get_world_pose()
    Rf, Rm = G.quat_to_mat(qf), G.quat_to_mat(qm)
    pm_open_f = (PTS_M @ Rm.T + np.asarray(pm) - np.asarray(pf)) @ Rf
    ax = G.gripper_axes(PTS_F, pm_open_f, piv, tips[i0], tips[io], frac=float(C.get("grasp_depth_frac", 0.75)))
    print(f"[collect] gripper: jaw opens toward {'+' if side > 0 else '-'} | open={q_open:.2f} rad (gap {gaps[io] * 100:.1f} cm) "
          f"closed cmd={q_closed:.2f} rad (touch at {q_touch:.2f}) | jaw length {ax['length'] * 100:.1f} cm")
    print(f"[collect]   approach axis (link frame) {np.round(ax['a'], 2)}  swing axis {np.round(ax['c'], 2)}  "
          f"grasp point {np.round(ax['tip_loc'], 3)}")
    return q_open, q_closed, ax


G_OPEN, G_CLOSED, AX = calibrate_gripper()
if C.get("gripper_open") is not None:
    G_OPEN = float(C["gripper_open"])
if C.get("gripper_closed") is not None:
    G_CLOSED = float(C["gripper_closed"])
TIP_LOC, A_LOC, C_LOC = AX["tip_loc"], AX["a"], AX["c"]
HOME = np.append(np.array(C.get("home_q5", [0, 0, 0, 0, 0]), float), G_OPEN)
NOM = np.array(IKC.get("nominal_q", [0.0, 0.5, 0.8, 0.8, 0.0]), float)

# ----------------------------------------------------------------------------- cameras
W, H = CAMC["width"], CAMC["height"]
FOCAL, HAP = float(CAMC.get("focal", 18.0)), 20.955
FX, CX, CY = G.intrinsics(W, H, FOCAL, HAP)


def make_cam(parent, name, M_col, w, h):
    path = f"{parent}/lekiwi_{name}_cam"
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(FOCAL); cam.CreateHorizontalApertureAttr(HAP)
    cam.CreateVerticalApertureAttr(HAP * h / w); cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 20.0))
    x = UsdGeom.Xformable(cam); x.ClearXformOpOrder()
    x.AddTransformOp().Set(Gf.Matrix4d(M_col.T.tolist()))
    return path


fcfg, wcfg = CAMC.get("front_mount", {}), CAMC.get("wrist_mount", {})
pitch = math.radians(fcfg.get("pitch_deg", 25.0))
eye_B = np.array([CH_FRONT - fcfg.get("back_from_front", 0.03), 0.0, fcfg.get("height", 0.20)])
fwd_B, up_B = np.array([math.cos(pitch), 0, -math.sin(pitch)]), np.array([math.sin(pitch), 0, math.cos(pitch)])
RzP = G.Rz(PHI)                                          # B -> link frame
M_FRONT = G.cam_matrix(RzP @ eye_B, RzP @ fwd_B, RzP @ up_B)
eye_w = TIP_LOC - A_LOC * wcfg.get("eye_back", 0.06) + np.cross(A_LOC, C_LOC) * wcfg.get("eye_side", 0.03)
M_WRIST = G.cam_matrix(eye_w, A_LOC, C_LOC)
SNAP = args.snapshot
SNAP_DIR = os.path.join(ROOT, "data", "snapshots")
cam_sizes = {"front": (W, H), "wrist": (W, H)}
annotators = {}


def attach(name, path, size):
    rp = rep.create.render_product(path, size)
    a = rep.AnnotatorRegistry.get_annotator("rgb")
    a.attach([rp])
    annotators[name] = a


attach("front", make_cam(BASE_LINK, "front", M_FRONT, W, H), (W, H))
attach("wrist", make_cam(EE_BODY, "wrist", M_WRIST, W, H), (W, H))


def cam_pose(name):
    pb, qb = (base_prim if name == "front" else ee).get_world_pose()
    return G.compose(G.quat_to_mat(qb), np.asarray(pb, float), M_FRONT if name == "front" else M_WRIST)


def grab(name):
    d = annotators[name].get_data()
    if d is None or getattr(d, "size", 0) == 0:
        w_, h_ = cam_sizes[name]
        return np.zeros((h_, w_, 3), np.uint8)
    return np.asarray(d)[..., :3].astype(np.uint8)


# ----------------------------------------------------------------------------- IK (position + approach pitch + jaw roll)
AZ_T = -math.sin(math.radians(IKC.get("approach_pitch_deg", 50.0)))


def fk5(q5):
    teleport_arm(np.append(q5, G_OPEN))
    world.step(render=False)
    pb, qb = robot.get_world_pose(); pe, qe = ee.get_world_pose()
    Rb, Re = base_R(qb), G.quat_to_mat(qe)
    return (Rb.T @ (np.asarray(pe) + Re @ TIP_LOC - np.asarray(pb)), Rb.T @ Re @ A_LOC, Rb.T @ Re @ C_LOC)


def resid(q5, tgt, w=0.05):
    tip, a, c = fk5(q5)
    return np.concatenate([tip - tgt, [w * (a[2] - AZ_T), w * c[2]]]), tip, a, c


def ik_ok(tip, a, c, tgt, tol):
    return np.linalg.norm(tip - tgt) < tol and abs(a[2] - AZ_T) < 0.2 and abs(c[2]) < 0.25


def ik_once(tgt, q0, tol, iters=45, lam=0.02):
    q = np.clip(q0, arm_lo[:5], arm_hi[:5])
    for _ in range(iters):
        r, tip, a, c = resid(q, tgt)
        if ik_ok(tip, a, c, tgt, tol):
            return q, True, float(np.linalg.norm(tip - tgt))
        J = np.zeros((5, 5))
        for i in range(5):
            dq = q.copy(); dq[i] += 1e-2
            J[:, i] = (resid(dq, tgt)[0] - r) / 1e-2
        step_ = -np.linalg.solve(J.T @ J + lam ** 2 * np.eye(5), J.T @ r)
        q = np.clip(q + np.clip(step_, -0.2, 0.2), arm_lo[:5], arm_hi[:5])
    r, tip, a, c = resid(q, tgt)
    return q, ik_ok(tip, a, c, tgt, tol), float(np.linalg.norm(tip - tgt))


def ik_solve(tgt, q0, tol):
    best = None
    for s in [q0, NOM] + [NOM + rng.normal(0, 0.35, 5) for _ in range(3)]:
        q, ok, err = ik_once(tgt, s, tol)
        if ok:
            return q, True, err
        if best is None or err < best[2]:
            best = (q, False, err)
    return best


def jac_pos(q5):
    t0 = fk5(q5)[0]
    J = np.zeros((3, 5))
    for i in range(5):
        dq = q5.copy(); dq[i] += 1e-2
        J[:, i] = (fk5(dq)[0] - t0) / 1e-2
    return J


WP_DZ = [("pre_grasp", 0.07), ("grasp", 0.0), ("lift", 0.11), ("pre_place", 0.09), ("place", 0.012), ("retreat", 0.11)]


def solve_all(xd, h, verbose=False):
    zB = h + CS / 2 - ROOT_Z
    q, out = NOM.copy(), {}
    for name, dz in WP_DZ:
        tgt = np.array([xd, 0.0, zB + dz])
        q, ok, err = ik_solve(tgt, q, 0.012 if name in ("grasp", "place") else 0.03)
        if not ok:
            if verbose:
                print(f"[collect]     x={xd:.2f} h={h:.2f}: fails at {name} (err {err * 1000:.0f} mm)")
            return None
        out[name] = {"q": q.copy(), "tgt": tgt}
    return out


OFF_LO, OFF_HI = C.get("cube_front_offset", [0.03, 0.06])
MARGIN = C.get("chassis_margin", 0.03)
XD_MIN = CH_FRONT + MARGIN + OFF_HI                   # table front edge must clear the chassis by MARGIN
print(f"[collect] searching for a base standoff x_dock >= {XD_MIN:.2f} m and a table height the arm can serve ...")
WP, XD, TH = None, None, None
for h in C.get("table_heights", [0.08, 0.10, 0.12, 0.06, 0.14, 0.04]):
    feas = []
    for xd in XD_MIN + np.arange(0, 0.19, 0.03):
        w_ = solve_all(float(xd), h, verbose=True)
        if w_:
            feas.append((float(xd), w_))
    if feas:
        XD, WP = feas[len(feas) // 2]
        TH = h
        print(f"[collect] -> table height {h:.2f} m, base standoff x_dock={XD:.2f} m ({len(feas)} feasible standoffs)")
        break
if WP is None:
    die("no reachable grasp with the required approach pitch. Lower ik.approach_pitch_deg, set joint_limits_deg, "
        "or run --snapshot and send me the images")
for name in WP:
    WP[name]["J"] = jac_pos(WP[name]["q"])
CUBE_Z = TH + CS / 2

# ----------------------------------------------------------------------------- layout + SimReady tables
TD = OFF_HI + 0.10                                       # table depth
TW = C.get("table_width", 0.40)
TAF = C.get("table_front_x", 0.60)                       # world x of the tables' front edge
GAP = C["table_gap"]
YR = C.get("cube_y_range", 0.12)
for t, yc in ((tableA, 0.0), (tableB, GAP)):
    t.set_local_scale(np.array([TD, TW, TH]))
    t.set_world_pose(position=np.array([TAF + TD / 2, yc, TH / 2]))


def table_visual(name, url, center, dims):
    root = f"/World/LeKiwiTask/{name}_vis"
    UsdGeom.Xform.Define(stage, root)
    add_reference_to_stage(url, root + "/Asset")
    for q in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if q.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr().Set(False)
        if q.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(q).CreateRigidBodyEnabledAttr().Set(False)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]) \
        .ComputeWorldBound(stage.GetPrimAtPath(root)).ComputeAlignedBox()
    mn, mx = np.array(box.GetMin()), np.array(box.GetMax())
    size = mx - mn
    if not np.all(np.isfinite(size)) or np.any(size < 1e-4):
        return False
    S = np.asarray(dims) / size
    T = np.asarray(center) - S * (mn + mx) / 2
    x = UsdGeom.Xformable(stage.GetPrimAtPath(root)); x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*T)); x.AddScaleOp().Set(Gf.Vec3d(*S))
    return True


use_url = None
if not args.no_simready and ASSETS_ROOT:
    sel = args.table_usd or CFG.get("assets", {}).get("table_usd")
    if sel:
        use_url = sel if ("://" in sel or sel.startswith("/")) else ASSETS_ROOT + "/" + sel
    else:
        found = discover_tables(ASSETS_ROOT)
        pref = [u for k in ("packing_table", "OakTableLarge", "OakTableSmall") for u in found if k.lower() in u.lower()]
        use_url = (pref or found or [None])[0]
        print("[collect] SimReady tables found:", [u[len(ASSETS_ROOT) + 1:] for u in found[:6]] or "none")
if use_url:
    ok_vis = all(table_visual(n, use_url, [TAF + TD / 2, yc, TH / 2], [TD, TW, TH]) for n, yc in (("tableA", 0.0), ("tableB", GAP)))
    if ok_vis:
        for t in (tableA, tableB):
            UsdGeom.Imageable(stage.GetPrimAtPath(t.prim_path)).MakeInvisible()     # keep the box only as collider
        print("[collect] tables use SimReady asset:", use_url[len(ASSETS_ROOT) + 1:] if use_url.startswith(ASSETS_ROOT) else use_url)
    else:
        print("[collect] SimReady table could not be fitted; using plain boxes")
else:
    print("[collect] using plain box tables (pass --table-usd <path relative to the assets root> to use a SimReady one)")

if SNAP:
    cam_sizes["side"] = (640, 480)
    # debug camera in the world (not part of the dataset): looks at the grasp area from the side/front
    ctr = np.array([TAF + 0.05 - XD + XD, 0.0, TH + 0.10])
    eye = ctr + np.array([-0.55, -0.45, 0.30])
    Ms = G.cam_matrix(eye, ctr - eye, [0, 0, 1])
    UsdGeom.Xform.Define(stage, "/World/LeKiwiTask/dbg")
    attach("side", make_cam("/World/LeKiwiTask/dbg", "side", Ms, 640, 480), (640, 480))

# ----------------------------------------------------------------------------- stepping / recording
def base_cmd_apply(vx, vy, wz):
    vx, vy = (float(np.clip(v, -B_["max_lin_vel"], B_["max_lin_vel"])) for v in (vx, vy))
    wz = float(np.clip(wz, -B_["max_ang_vel"], B_["max_ang_vel"]))
    _, q = robot.get_world_pose()
    th = G.yaw_of(q)
    cur = robot.get_linear_velocity()
    robot.set_linear_velocity(np.array([vx * math.cos(th) - vy * math.sin(th), vx * math.sin(th) + vy * math.cos(th), cur[2]]))
    cw = robot.get_angular_velocity()
    robot.set_angular_velocity(np.array([cw[0], cw[1], wz]))
    robot.apply_action(ArticulationAction(joint_velocities=JW @ np.array([vx, vy, wz]), joint_indices=wheel_idx))


def body_vel_B():
    _, yB = base_pose()
    v, w = robot.get_linear_velocity(), robot.get_angular_velocity()
    vb = G.Rz(-yB)[:2, :2] @ np.asarray(v[:2])
    return np.array([vb[0], vb[1], w[2]])


def step(arm6, base3):
    """one render step (1/30 s). base3 = (vx, vy, wz) in the forward-is-+x base frame B"""
    global STEP_N
    robot.apply_action(ArticulationAction(joint_positions=np.asarray(arm6, float), joint_indices=arm_idx))
    vL = G.Rz(PHI)[:2, :2] @ np.array(base3[:2])
    base_cmd_apply(vL[0], vL[1], base3[2])
    world.step(render=True)
    STEP_N += 1
    if REC is not None and STEP_N % C.get("record_every", 3) == 0:
        q = robot.get_joint_positions()
        REC["front"].append(grab("front")); REC["wrist"].append(grab("wrist"))
        REC["state"].append(np.concatenate([q[arm_idx], body_vel_B()]).astype(np.float32))
        REC["action"].append(np.concatenate([arm6, base3]).astype(np.float32))
        REC["t"].append(STEP_N / 30.0)


def minjerk(a):
    return a ** 3 * (10 - 15 * a + 6 * a * a)


def move(q_from, q_to, secs):
    n = max(1, int(secs * 30))
    for i in range(1, n + 1):
        step(q_from + (q_to - q_from) * minjerk(i / n), (0, 0, 0))


def hold(q6, n=8):
    for _ in range(n):
        step(q6, (0, 0, 0))


def goto(target_xy, q6, tol=0.008, timeout=25.0, vmax=0.15):
    ok_n, t0 = 0, STEP_N
    while (STEP_N - t0) / 30.0 < timeout:
        pos, yB = base_pose()
        e = np.asarray(target_xy) - pos[:2]
        ok_n = ok_n + 1 if np.linalg.norm(e) < tol else 0
        if ok_n >= 6:
            break
        vB = G.Rz(-yB)[:2, :2] @ np.clip(1.5 * e, -vmax, vmax)
        step(q6, (vB[0], vB[1], -1.5 * G.wrap(yB)))
    hold(q6, 5)


def tip_world():
    pe, qe = ee.get_world_pose()
    return np.asarray(pe) + G.quat_to_mat(qe) @ TIP_LOC


def wrist_error_B():
    """cube position (from the wrist image) minus the gripper grasp point, in the base frame; None if unseen"""
    det = G.detect_red(grab("wrist"))
    if det is None:
        return None
    R, t = cam_pose("wrist")
    est = G.pixel_to_world(R, t, FX, CX, CY, det[0], det[1], CUBE_Z)
    if est is None:
        return None
    e = est - tip_world()
    e[2] = 0.0
    _, qb = robot.get_world_pose()
    return base_R(qb).T @ e, est


def snap(tag):
    if not SNAP:
        return
    from PIL import Image
    os.makedirs(SNAP_DIR, exist_ok=True)
    hold(HOLD_Q[0], 3)
    for name in annotators:
        Image.fromarray(grab(name)).save(os.path.join(SNAP_DIR, f"{tag}_{name}.png"))
    cp, _ = cube.get_world_pose()
    w = wrist_error_B()
    txt = "cube not visible in the wrist camera" if w is None else \
        f"wrist-cam cube estimate is {np.linalg.norm(w[1][:2] - np.asarray(cp)[:2]) * 1000:.0f} mm from the true cube"
    print(f"[snap] {tag}: saved front/wrist/side PNGs; {txt}")


HOLD_Q = [HOME.copy()]


class Abort(Exception):
    pass


# ----------------------------------------------------------------------------- one episode
def run_episode(idx, record):
    global REC
    cube_xy = np.array([TAF + rng.uniform(OFF_LO, OFF_HI), rng.uniform(-YR, YR)])
    place_xy = np.array([TAF + rng.uniform(OFF_LO, OFF_HI), GAP + rng.uniform(-YR, YR)])
    cyaw = math.radians(rng.uniform(-C.get("cube_yaw_deg", 10.0), C.get("cube_yaw_deg", 10.0)))
    start = np.array([cube_xy[0] - XD - rng.uniform(0.30, 0.45), cube_xy[1] + rng.uniform(-0.12, 0.12)])
    reset_robot(start, HOME)
    cube.set_world_pose(position=np.array([cube_xy[0], cube_xy[1], CUBE_Z + 0.002]), orientation=G.yaw_quat(cyaw))
    cube.set_linear_velocity(np.zeros(3)); cube.set_angular_velocity(np.zeros(3))
    HOLD_Q[0] = HOME.copy()
    hold(HOME, 25)
    snap("0_start")
    REC = {k: [] for k in ("front", "wrist", "state", "action", "t")} if record else None
    info = {"cube_xy": cube_xy, "place_xy": place_xy, "vision_front_frames": 0, "vision_miss": False, "wrist_corr_mm": 0.0}
    cur = [HOME.copy()]

    def go(q5, gr, secs):
        nxt = np.append(q5, gr)
        move(cur[0], nxt, secs)
        cur[0] = nxt
        HOLD_Q[0] = nxt.copy()

    def grip(gr, secs):
        nxt = cur[0].copy(); nxt[5] = gr
        move(cur[0], nxt, secs)
        cur[0] = nxt
        HOLD_Q[0] = nxt.copy()

    def corr(name, d):
        return np.clip(WP[name]["q"] + np.linalg.pinv(WP[name]["J"], rcond=1e-3) @ d, arm_lo[:5], arm_hi[:5])

    try:
        # 1) FRONT camera: find the cube, dock the base so the cube sits at the nominal standoff
        est, ok_n, t0 = None, 0, STEP_N
        while (STEP_N - t0) / 30.0 < 16.0:
            det = G.detect_red(grab("front"))
            if det is not None:
                R, t = cam_pose("front")
                e = G.pixel_to_world(R, t, FX, CX, CY, det[0], det[1], CUBE_Z)
                if e is not None and (est is None or np.linalg.norm(e[:2] - est[:2]) < 0.25):
                    est = e if est is None else 0.6 * est + 0.4 * e
                    info["vision_front_frames"] += 1
            if est is None and STEP_N - t0 > 45:
                est = np.array([cube_xy[0], cube_xy[1], CUBE_Z]); info["vision_miss"] = True
                print("[collect]   front camera never saw the cube: using its true position (check --snapshot images)")
            if est is None:
                step(HOME, (0, 0, 0)); continue
            pos, yB = base_pose()
            err = est[:2] - np.array([XD, 0.0]) - pos[:2]
            ok_n = ok_n + 1 if np.linalg.norm(err) < 0.008 else 0
            if ok_n >= 6:
                break
            vB = G.Rz(-yB)[:2, :2] @ np.clip(1.5 * err, -0.15, 0.15)
            step(HOME, (vB[0], vB[1], -1.5 * G.wrap(yB)))
        hold(HOME, 8)
        snap("1_docked")

        # 2) WRIST camera: refine above the cube, then descend
        go(WP["pre_grasp"]["q"], G_OPEN, 2.0)
        hold(cur[0], 10)
        snap("2_pregrasp")
        delta = np.zeros(3)
        w1 = wrist_error_B()
        if w1 is not None and np.linalg.norm(w1[0]) < 0.05:
            delta = w1[0].copy()
        go(corr("pre_grasp", delta), G_OPEN, 0.8)
        go(corr("grasp", delta), G_OPEN, 1.2)
        hold(cur[0], 8)
        w2 = wrist_error_B()
        if w2 is not None and 0.004 < np.linalg.norm(w2[0][:2]) < 0.03:
            delta = delta + np.array([w2[0][0], w2[0][1], 0.0])
            go(corr("grasp", delta), G_OPEN, 0.8)
        info["wrist_corr_mm"] = float(np.linalg.norm(delta) * 1000)
        snap("3_grasp")

        # 3) close, verify the cube is really held, lift
        grip(G_CLOSED, 1.0)
        hold(cur[0], 10)
        qg = float(robot.get_joint_positions()[arm_idx[5]])
        snap("4_closed")
        if abs(qg - G_CLOSED) < 0.05:
            raise Abort(f"jaw closed fully (q={qg:.2f}): nothing between the jaws")
        go(corr("lift", delta), G_CLOSED, 1.2)
        hold(cur[0], 10)
        cp, _ = cube.get_world_pose()
        snap("5_lift")
        if cp[2] - CUBE_Z < 0.04:
            raise Abort(f"cube not lifted (rise {1000 * (cp[2] - CUBE_Z):.0f} mm)")

        # 4) carry to table B, place, release, retreat
        goto(place_xy - np.array([XD, 0.0]), cur[0])
        go(WP["pre_place"]["q"], G_CLOSED, 1.2)
        go(WP["place"]["q"], G_CLOSED, 1.0)
        grip(G_OPEN, 1.0)
        go(WP["retreat"]["q"], G_OPEN, 0.8)
        move(cur[0], HOME, 1.2)
        hold(HOME, 20)
        snap("6_done")
    except Abort as ex:
        print(f"[collect] episode {idx}: aborted - {ex}")
        data, REC = REC, None
        return False, data, info

    cp, _ = cube.get_world_pose()
    cv = cube.get_linear_velocity()
    dxy = float(np.linalg.norm(np.asarray(cp[:2]) - place_xy))
    ok = bool(dxy < C.get("success_xy_tol", 0.03) and abs(cp[2] - CUBE_Z) < 0.012 and np.linalg.norm(cv) < 0.05)
    print(f"[collect] episode {idx}: {'SUCCESS' if ok else 'fail'} (place error {dxy * 100:.1f} cm, wrist correction "
          f"{info['wrist_corr_mm']:.0f} mm, front-cam frames {info['vision_front_frames']})")
    data, REC = REC, None
    return ok, data, info


# ----------------------------------------------------------------------------- main
out_dir = args.out or os.path.join(ROOT, "data", "auto")
os.makedirs(out_dir, exist_ok=True)
saved = len([f for f in os.listdir(out_dir) if f.startswith("episode_") and f.endswith(".npz")])
instr = C.get("instruction", "pick up the red cube from the first table and place it on the second table")

if SNAP:
    print(f"[collect] snapshot episode; images go to {SNAP_DIR}")
    run_episode(0, False)
    app.close(); sys.exit(0)

attempts, max_attempts = 0, (args.max_attempts or args.episodes * 3)
target, t_start = saved + args.episodes, time.time()
while app.is_running() and saved < target and attempts < max_attempts:
    attempts += 1
    ok, data, info = run_episode(saved, True)
    if ok and data is not None and len(data["t"]) > 10:
        np.savez_compressed(os.path.join(out_dir, f"episode_{saved:04d}.npz"),
                            front=np.stack(data["front"]), wrist=np.stack(data["wrist"]),
                            state=np.stack(data["state"]), action=np.stack(data["action"]), t=np.array(data["t"]),
                            task=np.array(instr), cube_xy=info["cube_xy"], place_xy=info["place_xy"],
                            fps=np.array(30 // C.get("record_every", 3)))
        saved += 1
print(f"[collect] done: {saved} episodes in {out_dir} ({attempts} attempts, {time.time() - t_start:.0f}s)")
with open(os.path.join(out_dir, "info.json"), "w") as f:
    json.dump({"episodes": saved, "fps": 30 // C.get("record_every", 3), "instruction": instr,
               "state": "arm joints(6, rad) + base body vel (vx,vy,wz)",
               "action": "arm joint targets(6) + base cmd (vx,vy,wz)", "joint_order": arm_names}, f, indent=2)
app.close()
