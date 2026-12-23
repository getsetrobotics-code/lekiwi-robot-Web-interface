"""Convert the LeKiwi URDF to USD (standalone, one-off).

Run with Isaac's python:
    lekiwi_py scripts/import_lekiwi_urdf.py --urdf /path/to/LeKiwi.urdf

Get the URDF from https://github.com/SIGRobotics-UIUC/LeKiwi (folder URDF/) together with its
meshes, keep the relative mesh paths intact. Output goes to assets/lekiwi/lekiwi.usd, inside this
package only, so nothing in your warehouse repo is touched.
"""
import argparse
import os

from isaacsim import SimulationApp

p = argparse.ArgumentParser()
p.add_argument("--urdf", required=True, help="path to LeKiwi.urdf")
p.add_argument("--out", default=None, help="output .usd (default: assets/lekiwi/lekiwi.usd)")
args = p.parse_args()

root = os.environ.get("LEKIWI_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out = args.out or os.path.join(root, "assets", "lekiwi", "lekiwi.usd")
os.makedirs(os.path.dirname(out), exist_ok=True)

app = SimulationApp({"headless": True})

import omni.kit.commands
from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.asset.importer.urdf")
app.update()

ok, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
cfg.merge_fixed_joints = False
cfg.convex_decomp = False
cfg.import_inertia_tensor = True
cfg.fix_base = False          # mobile base
cfg.make_default_prim = True
cfg.self_collision = False
cfg.create_physics_scene = False   # the sim script creates the physics scene
# Isaac 5.1 wants the enum, not an int. Try the known locations/names, never crash on this.
try:
    from isaacsim.asset.importer.urdf._urdf import UrdfJointTargetType as _JT
    cfg.default_drive_type = _JT.JOINT_DRIVE_POSITION   # sim script re-tunes gains anyway
except Exception as e:  # noqa: BLE001
    print(f"[lekiwi] could not set default_drive_type ({e}); keeping importer default")
cfg.default_drive_strength = 400.0
cfg.default_position_drive_damping = 40.0

ok, prim_path = omni.kit.commands.execute(
    "URDFParseAndImportFile", urdf_path=os.path.abspath(args.urdf), import_config=cfg, dest_path=out
)
print(f"[lekiwi] import ok={ok} prim={prim_path} -> {out}")
app.close()
