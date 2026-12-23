"""Pure-numpy helpers for the LeKiwi collector (no Isaac imports, so they can be unit-tested anywhere).

Conventions
-----------
* Column-vector math, right-handed frames.
* Cameras follow the USD/OpenGL convention: looks down -Z, +Y up, +X right, image row 0 = top.
* ``M_col`` = 4x4 camera->parent transform (columns: right, up, -forward, eye).
"""
import math

import numpy as np


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def snap_90(phi):
    return round(phi / (math.pi / 2)) * (math.pi / 2)


def intrinsics(W, H, focal_mm, hap_mm):
    """square pixels: fx = fy = W*focal/aperture"""
    fx = W * focal_mm / hap_mm
    return fx, W / 2.0, H / 2.0


def detect_red(rgb, min_px=6):
    """centroid (u, v) and pixel count of the red cube, or None"""
    a = np.asarray(rgb)[..., :3].astype(np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    m = (r > 80) & (r > 1.8 * g) & (r > 1.8 * b)
    n = int(m.sum())
    if n < min_px:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean()), n


def pixel_to_world(R_wc, t_wc, fx, cx, cy, u, v, plane_z):
    """intersect the pixel ray with the horizontal plane z = plane_z (world). None if it points away."""
    d = R_wc @ np.array([(u - cx) / fx, -(v - cy) / fx, -1.0])
    if abs(d[2]) < 1e-9:
        return None
    s = (plane_z - t_wc[2]) / d[2]
    if s <= 0:
        return None
    return t_wc + s * d


def project(R_wc, t_wc, fx, cx, cy, p_w):
    """world point -> (u, v, depth); depth<=0 means behind the camera"""
    pc = R_wc.T @ (np.asarray(p_w) - t_wc)
    depth = -pc[2]
    if depth <= 1e-9:
        return None
    return cx + fx * pc[0] / depth, cy - fx * pc[1] / depth, depth


def cam_matrix(eye, forward, up_hint):
    """4x4 camera->parent matrix (column vectors) for a camera at `eye` looking along `forward`"""
    f = np.asarray(forward, float)
    f = f / np.linalg.norm(f)
    up = np.asarray(up_hint, float)
    up = up - (up @ f) * f
    if np.linalg.norm(up) < 1e-6:                      # hint parallel to forward: pick any perpendicular
        up = np.cross(f, [1.0, 0.0, 0.0]) if abs(f[0]) < 0.9 else np.cross(f, [0.0, 1.0, 0.0])
    up = up / np.linalg.norm(up)
    right = np.cross(f, up)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, up, -f, np.asarray(eye, float)
    return M


def compose(R_p, t_p, M_col):
    """parent pose (R_p, t_p) * local transform -> world (R, t)"""
    return R_p @ M_col[:3, :3], R_p @ M_col[:3, 3] + t_p


def gripper_axes(pts_f, pts_m_open_f, piv, tip_closed, tip_open, frac=0.75, slab=0.007):
    """Estimate the gripper frame from jaw geometry, all expressed in the fixed-jaw (end-effector) frame.

    pts_f         fixed-jaw points
    pts_m_open_f  moving-jaw points with the jaw OPEN
    piv           jaw pivot
    tip_closed    moving-jaw tip with the jaw closed (touching the fixed jaw)
    tip_open      moving-jaw tip with the jaw open
    returns dict: a (approach axis, pivot->tip), c (jaw swing axis), n, tip_loc (grasp point), length
    """
    v = np.asarray(tip_closed, float) - piv
    L = float(np.linalg.norm(v))
    if L < 1e-4:
        raise ValueError("moving-jaw tip coincides with its pivot")
    a = v / L
    cr = np.asarray(tip_open, float) - tip_closed
    c = cr - (cr @ a) * a
    if np.linalg.norm(c) < 1e-5:
        raise ValueError("the jaw tip does not move when the gripper joint moves")
    c = c / np.linalg.norm(c)
    n = np.cross(a, c)
    s = frac * L
    tip_loc = piv + a * s
    for w in (slab, 2 * slab, 4 * slab):
        rf, rm = pts_f - piv, pts_m_open_f - piv
        F = rf[np.abs(rf @ a - s) < w]
        M = rm[np.abs(rm @ a - s) < w]
        if len(F) >= 5 and len(M) >= 5:
            lat = 0.5 * (np.median(F @ c) + np.median(M @ c))
            nn = 0.5 * (np.median(F @ n) + np.median(M @ n))
            tip_loc = piv + a * s + c * lat + n * nn
            break
    return {"a": a, "c": c, "n": n, "tip_loc": tip_loc, "length": L}
