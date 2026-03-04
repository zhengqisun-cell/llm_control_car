import time
import math
import json
import socket
import threading
from pathlib import Path
import os
import base64
import io
import subprocess
import sys
import re
import shutil
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import imageio
import numpy as np
try:
    import Task_list as task_list
except Exception:
    task_list = None


HOST = "127.0.0.1"
POSE_PORT = 5005
CMD_PORT = 5006

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
STAGE_XML = BASE_DIR / "stage.xml"
OBSTACLE_AUTOGEN_XML = BASE_DIR / "obstacles_autogen.xml"

GD_DIR = PROJECT_ROOT / "GroundingDINO"
GD_DEMO_IMAGE = GD_DIR / "demo" / "demo.jpg"
GD_OUTPUT_DIR = GD_DIR / "outputs_export"
GD_PRED_JSON = GD_OUTPUT_DIR / "pred.json"
GD_PRED_IMAGE = GD_OUTPUT_DIR / "pred.png"
GD_RAW_IMAGE = GD_OUTPUT_DIR / "raw_image.png"
GD_SCRIPT = GD_DIR / "demo" / "inference_on_a_image_export.py"
GD_CONFIG = GD_DIR / "groundingdino" / "config" / "GroundingDINO_SwinB_cfg.py"
GD_WEIGHTS = GD_DIR / "weights" / "groundingdino_swinb_cogcoor.pth"
GD_VENV_PYTHON = GD_DIR / ".venv" / "Scripts" / "python.exe"
ARM_PICK_PLUGIN = BASE_DIR / "arm_pick_demo.py"
GD_ALL_ELEMENTS_PROMPT = (
    "white cube . red cube . green cube . blue cube . yellow cube . "
    "magenta cube . cube . box . obstacle ."
)
GD_BOX_THRESHOLD = 0.25
GD_TEXT_THRESHOLD = 0.20
GD_TIMEOUT_S = 120.0
GD_CPU_ONLY = str(os.environ.get("GROUNDING_DINO_CPU_ONLY", "1")).lower() not in (
    "0",
    "false",
    "no",
)

_gd_disable_reason = ""
_gd_warned = False


def _generate_floor_obstacles_from_regions(
    stage_xml_path: Path,
    out_xml_path: Path,
    obstacle_height: float = 1.0,
):
    """
    Generate collidable obstacles over floor areas not covered by region_* geoms.
    This makes obstacles automatically adapt when region positions/sizes change.
    """
    tree = ET.parse(stage_xml_path)
    root = tree.getroot()

    floor = None
    for geom in root.findall(".//worldbody/geom"):
        if geom.get("name") == "floor" and geom.get("type") == "plane":
            floor = geom
            break
    if floor is None:
        raise RuntimeError("stage.xml missing floor plane geom named 'floor'")

    try:
        floor_sx, floor_sy, _ = [float(v) for v in floor.get("size", "").split()]
    except Exception as exc:
        raise RuntimeError("invalid floor size in stage.xml") from exc

    x_min, x_max = -floor_sx, floor_sx
    y_min, y_max = -floor_sy, floor_sy

    # Collect axis-aligned region rectangles.
    regions = []
    for geom in root.findall(".//worldbody/geom"):
        name = geom.get("name", "")
        if not name.startswith("region_"):
            continue
        if geom.get("type") != "box":
            continue
        try:
            px, py, _ = [float(v) for v in geom.get("pos", "").split()]
            sx, sy, _ = [float(v) for v in geom.get("size", "").split()]
        except Exception as exc:
            raise RuntimeError(f"invalid pos/size for geom '{name}'") from exc

        rx1 = max(x_min, px - sx)
        rx2 = min(x_max, px + sx)
        ry1 = max(y_min, py - sy)
        ry2 = min(y_max, py + sy)
        if rx2 > rx1 and ry2 > ry1:
            regions.append((rx1, rx2, ry1, ry2))

    # Coordinate compression on region edges + floor boundary.
    def _uniq_sorted(vals, ndigits=9):
        return sorted({round(float(v), ndigits) for v in vals})

    xs = [x_min, x_max]
    ys = [y_min, y_max]
    for rx1, rx2, ry1, ry2 in regions:
        xs.extend([rx1, rx2])
        ys.extend([ry1, ry2])
    xs = _uniq_sorted(xs)
    ys = _uniq_sorted(ys)

    eps = 1e-9

    def _covered_by_region(cx, cy):
        for rx1, rx2, ry1, ry2 in regions:
            if (rx1 - eps) <= cx <= (rx2 + eps) and (ry1 - eps) <= cy <= (ry2 + eps):
                return True
        return False

    # Build non-covered rectangles from cell runs.
    merged_rects = []
    active = {}  # (x1, x2) -> [x1, x2, y1, y2]
    for j in range(len(ys) - 1):
        y1 = ys[j]
        y2 = ys[j + 1]
        row_runs = []
        i = 0
        while i < len(xs) - 1:
            cx = 0.5 * (xs[i] + xs[i + 1])
            cy = 0.5 * (y1 + y2)
            if _covered_by_region(cx, cy):
                i += 1
                continue

            run_x1 = xs[i]
            i += 1
            while i < len(xs) - 1:
                cx = 0.5 * (xs[i] + xs[i + 1])
                cy = 0.5 * (y1 + y2)
                if _covered_by_region(cx, cy):
                    break
                i += 1
            run_x2 = xs[i]
            if run_x2 > run_x1 + eps:
                row_runs.append((run_x1, run_x2, y1, y2))

        next_active = {}
        for rx1, rx2, _, _ in row_runs:
            key = (rx1, rx2)
            if key in active:
                rect = active.pop(key)
                rect[3] = y2
                next_active[key] = rect
            else:
                next_active[key] = [rx1, rx2, y1, y2]

        for rect in active.values():
            merged_rects.append(rect)
        active = next_active

    merged_rects.extend(active.values())

    # Emit standalone MJCF snippet included by scene.xml.
    lines = [
        "<mujoco model=\"autogen_floor_obstacles\">",
        "  <worldbody>",
        "    <!-- Auto-generated from stage.xml; do not edit manually. -->",
    ]
    hz = 0.5 * obstacle_height
    for idx, (rx1, rx2, ry1, ry2) in enumerate(merged_rects, start=1):
        cx = 0.5 * (rx1 + rx2)
        cy = 0.5 * (ry1 + ry2)
        sx = 0.5 * (rx2 - rx1)
        sy = 0.5 * (ry2 - ry1)
        if sx <= eps or sy <= eps:
            continue
        lines.append(
            "    <geom "
            f"name=\"autogen_obstacle_{idx:03d}\" "
            "type=\"box\" "
            f"pos=\"{cx:.6f} {cy:.6f} {hz:.6f}\" "
            f"size=\"{sx:.6f} {sy:.6f} {hz:.6f}\" "
            "rgba=\"0.45 0.45 0.45 1\" "
            "contype=\"1\" conaffinity=\"1\" "
            "friction=\"1.0 0.02 0.001\"/>"
        )
    lines += [
        "  </worldbody>",
        "</mujoco>",
        "",
    ]

    out_xml_path.write_text("\n".join(lines), encoding="utf-8")


_generate_floor_obstacles_from_regions(STAGE_XML, OBSTACLE_AUTOGEN_XML, obstacle_height=1.0)

model = mujoco.MjModel.from_xml_path(str(BASE_DIR / "scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

REGION_EPS = 1e-6


def _pretty_region_name(raw_name: str) -> str:
    name = str(raw_name)
    if name.startswith("region_"):
        name = name[len("region_") :]
    name = name.replace("_", " ").strip()
    return name or "unnamed"


def _build_region_index():
    regions = []
    for gid in range(model.ngeom):
        raw_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if not raw_name:
            continue
        raw_name = str(raw_name)
        if not raw_name.startswith("region_"):
            continue

        try:
            is_box = int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX)
        except Exception:
            is_box = True
        if not is_box:
            continue

        sx = float(model.geom_size[gid][0])
        sy = float(model.geom_size[gid][1])
        regions.append(
            {
                "gid": gid,
                "name": _pretty_region_name(raw_name),
                "sx": sx,
                "sy": sy,
            }
        )

    regions.sort(key=lambda r: r["name"])
    return regions


REGION_GEOMS = _build_region_index()
if REGION_GEOMS:
    print(f"[REGION] loaded {len(REGION_GEOMS)} region geoms")
else:
    print("[REGION] warning: no region_* box geoms found")


def _region_name_at_xy(x: float, y: float) -> str:
    if not REGION_GEOMS:
        return "unknown"

    p_world = np.array([float(x), float(y), 0.0], dtype=float)
    hits = []
    for reg in REGION_GEOMS:
        gid = reg["gid"]
        center = np.array(data.geom_xpos[gid], dtype=float)
        rot = np.array(data.geom_xmat[gid], dtype=float).reshape(3, 3)
        p_local = rot.T @ (p_world - center)
        if (
            abs(float(p_local[0])) <= reg["sx"] + REGION_EPS
            and abs(float(p_local[1])) <= reg["sy"] + REGION_EPS
        ):
            hits.append(reg["name"])

    if not hits:
        return "outside"
    hits = sorted(set(hits))
    if len(hits) == 1:
        return hits[0]
    return "boundary(" + "|".join(hits) + ")"

act_forward = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "forward")
act_turn = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "turn")
car_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "car")
if act_forward < 0 or act_turn < 0:
    raise RuntimeError("actuator 'forward' or 'turn' not found")
if car_bid < 0:
    raise RuntimeError("body 'car' not found")

car_j0 = model.body_jntadr[car_bid]
car_qpos_adr = model.jnt_qposadr[car_j0]
car_qvel_adr = model.jnt_dofadr[car_j0]

# In-sim pick-and-place config (same simulation, no subprocess).
PICK_PLACE_DEFAULT_OBJECT = "apple"
PICK_PLACE_DEFAULT_REGION = "fridge"
PICK_PLACE_OBJECT_CANDIDATES = ("apple", "banana", "hammer", "wrench")
ARM_LINK2_LEN = 0.17
ARM_LINK3_LEN = 0.15
ARM_SHOULDER_H = 0.12
ARM_PICKUP_RANGE = 0.24
ARM_PLACE_RANGE = 0.28
ARM_HOLD_Z_OFFSET = -0.028
ARM_PICK_Z_BIAS = 0.025
PICK_PLACE_GOTO_LINEAR = 0.9
PICK_PLACE_GOTO_ANGULAR = 1.0
ARM_REST_POSE = np.radians(np.array([0.0, 35.0, -70.0], dtype=float))
ARM_CARRY_POSE = np.radians(np.array([0.0, 22.0, -58.0], dtype=float))
ARM_SLEW_RAD_S = np.radians(np.array([120.0, 120.0, 140.0], dtype=float))

arm_joint_names = ["arm_joint1", "arm_joint2", "arm_joint3"]
arm_joint_qadr = []
arm_joint_dadr = []
_arm_ok = True
for _jn in arm_joint_names:
    _jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _jn)
    if _jid < 0:
        _arm_ok = False
        arm_joint_qadr.append(-1)
        arm_joint_dadr.append(-1)
    else:
        arm_joint_qadr.append(int(model.jnt_qposadr[_jid]))
        arm_joint_dadr.append(int(model.jnt_dofadr[_jid]))
arm_ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_ee")
arm_ee_pad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_ee_pad")
floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
ARM_RUNTIME_READY = _arm_ok and (arm_ee_sid >= 0) and (arm_ee_pad_gid >= 0) and (floor_gid >= 0)
if not ARM_RUNTIME_READY:
    print("[PICK_PLACE_WARN] arm/floor ids missing; in-sim pick_and_place disabled")

realtime_rate = 1.0
goal_tol = 0.2

k_rho = 1.2
k_rho_i = 0.35
k_alpha = 2.2
k_alpha_d = 1.2  # stronger damping on heading control to suppress oscillation
k_rho_d = 0.5    # derivative damping on distance (uses radial speed)
max_forward = 1.75  # lower speed cap to reduce rollover risk
max_turn = 1.50
# Control-rate limiting (units per second) to avoid abrupt torque spikes.
ctrl_ramp_forward = 1.8
ctrl_ramp_turn = 2.4
# Heading-alignment hysteresis to avoid left-right dithering near threshold.
align_enter_tol = 0.10
align_exit_tol = 0.04
# When heading error exceeds this (~2 degrees), prefer turning in place; smaller value -> tighter turning radius
alpha_turn = 0.035
allow_reverse = False
forward_sign = 1.0  # actuator sign: +1 if forward command increases x in car frame; -1 if opposite

print_every = 0.10

max_photos = 20
photo_dir = BASE_DIR / "photo"
photo_dir.mkdir(exist_ok=True)

cmd_lock = threading.Lock()
cmd_state = {
    "action": "idle",
    "dest_x": 0.0,
    "dest_y": 0.0,
    "dest_yaw": None,
    "center_x": 0.0,
    "center_y": 0.0,
    "radius": 0.30,
    "direction": "ccw",
    "speed": 0.20,
    "duration": 20.0,
    "start_sim": None,
    "phi": None,
    "last_sim": None,
    "manual_until": 0.0,
    "manual_fwd": 0.0,
    "manual_turn": 0.0,
    "speed_lin": max_forward,
    "speed_ang": max_turn,
    "path_waypoints": [],
    "path_idx": 0,
}

plugin_lock = threading.Lock()
plugin_proc = None
plugin_name = ""

pick_place_lock = threading.Lock()
pick_place_state = {
    "active": False,
    "state": "idle",
    "state_enter_t": 0.0,
    "object_name": "",
    "region_name": "",
    "object_bid": -1,
    "object_gid": -1,
    "object_qadr": -1,
    "object_dadr": -1,
    "place_sid": -1,
    "place_region_gid": -1,
    "picked": False,
    "dropped": False,
    "grasp_yaw": 0.0,
    "arm_target": np.array(ARM_REST_POSE, copy=True),
    "nav_dispatched": False,
    "nav_goal_x": 0.0,
    "nav_goal_y": 0.0,
}

photo_lock = threading.Lock()
photo_cond = threading.Condition(photo_lock)
photo_req = {
    "pending": False,
    "done": False,
    "req_id": 0,
    "camera": "front_cam",
    "detect_prompt": "",
    "capture_only": False,
    "reuse_last": False,
    "packet": None,
    "error": "",
}

photo_idx = 0
last_frame = {
    "valid": False,
    "camera": "front_cam",
    "rgb": None,
    "depth": None,
    "state": None,
    "caminfo": None,
    "photo_path": "",
}


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def quat_to_euler_xyz(qw, qx, qy, qz):
    t0 = 2 * (qw * qx + qy * qz)
    t1 = 1 - 2 * (qx * qx + qy * qy)
    roll = math.atan2(t0, t1)

    t2 = 2 * (qw * qy - qz * qx)
    t2 = max(-1.0, min(1.0, t2))
    pitch = math.asin(t2)

    t3 = 2 * (qw * qz + qx * qy)
    t4 = 1 - 2 * (qy * qy + qz * qz)
    yaw = math.atan2(t3, t4)
    return roll, pitch, yaw


def get_state():
    p = data.qpos[car_qpos_adr : car_qpos_adr + 3]
    q = data.qpos[car_qpos_adr + 3 : car_qpos_adr + 7]
    v = data.qvel[car_qvel_adr : car_qvel_adr + 3]
    w = data.qvel[car_qvel_adr + 3 : car_qvel_adr + 6]

    qw, qx, qy, qz = map(float, q)
    roll, pitch, yaw = quat_to_euler_xyz(qw, qx, qy, qz)

    return {
        "sim_time": float(data.time),
        "pos": [float(p[0]), float(p[1]), float(p[2])],
        "quat": [qw, qx, qy, qz],
        "rpy": [roll, pitch, yaw],
        "linvel": [float(v[0]), float(v[1]), float(v[2])],
        "angvel": [float(w[0]), float(w[1]), float(w[2])],
    }


def _norm_name(s: str) -> str:
    return "_".join(str(s or "").strip().lower().replace("-", " ").split())


def _solve_ik_elbow_up(r: float, dz: float, l2: float, l3: float):
    d = math.hypot(r, dz)
    d = clamp(d, abs(l2 - l3) + 1e-4, l2 + l3 - 1e-4)

    c3 = clamp((d * d - l2 * l2 - l3 * l3) / (2.0 * l2 * l3), -1.0, 1.0)
    q3_a = math.acos(c3)
    q3_b = -math.acos(c3)

    q2_a = math.atan2(r, dz) - math.atan2(l3 * math.sin(q3_a), l2 + l3 * math.cos(q3_a))
    q2_b = math.atan2(r, dz) - math.atan2(l3 * math.sin(q3_b), l2 + l3 * math.cos(q3_b))

    elbow_z_a = l2 * math.cos(q2_a)
    elbow_z_b = l2 * math.cos(q2_b)
    if elbow_z_a >= elbow_z_b:
        return q2_a, q3_a
    return q2_b, q3_b


def _arm_target_for_world_point(car_pos, car_yaw: float, target_world):
    dx = float(target_world[0] - car_pos[0])
    dy = float(target_world[1] - car_pos[1])
    c = math.cos(-car_yaw)
    s = math.sin(-car_yaw)
    rel_x = c * dx - s * dy
    rel_y = s * dx + c * dy
    yaw = math.atan2(rel_y, rel_x)

    shoulder_z = float(car_pos[2] + ARM_SHOULDER_H)
    target_z = clamp(float(target_world[2]), shoulder_z - 0.26, shoulder_z + 0.10)
    dz = target_z - shoulder_z
    r = clamp(math.hypot(rel_x, rel_y) - 0.010, 0.04, ARM_LINK2_LEN + ARM_LINK3_LEN - 0.015)
    q2, q3 = _solve_ik_elbow_up(r, dz, ARM_LINK2_LEN, ARM_LINK3_LEN)
    q2 = clamp(q2, math.radians(-90.0), math.radians(90.0))
    q3 = clamp(q3, math.radians(-120.0), math.radians(120.0))
    return yaw, q2, q3


def _geoms_in_contact(gid_a: int, gid_b: int) -> bool:
    if gid_a < 0 or gid_b < 0:
        return False
    for i in range(int(data.ncon)):
        c = data.contact[i]
        if (int(c.geom1) == gid_a and int(c.geom2) == gid_b) or (int(c.geom1) == gid_b and int(c.geom2) == gid_a):
            return True
    return False


def _point_in_region_geom_xy(gid: int, x: float, y: float, eps: float = 1e-6) -> bool:
    if gid < 0:
        return False
    p_world = np.array([float(x), float(y), 0.0], dtype=float)
    center = np.array(data.geom_xpos[gid], dtype=float)
    rot = np.array(data.geom_xmat[gid], dtype=float).reshape(3, 3)
    p_local = rot.T @ (p_world - center)
    sx = float(model.geom_size[gid][0])
    sy = float(model.geom_size[gid][1])
    return abs(float(p_local[0])) <= sx + eps and abs(float(p_local[1])) <= sy + eps


def _resolve_region_ids(region_name: str):
    raw = str(region_name or "").strip()
    norm = _norm_name(raw)
    alias_map = {
        "kitchen_subzone": "fridge",
        "workspace_subzone": "toolbox",
    }
    mapped = alias_map.get(norm, "")
    site_candidates = [raw, norm, mapped]
    geom_candidates = [raw, norm, mapped, f"region_{norm}"]

    place_sid = -1
    for n in site_candidates:
        if not n:
            continue
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n)
        if sid >= 0:
            place_sid = sid
            break

    place_region_gid = -1
    for n in geom_candidates:
        if not n:
            continue
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        if gid >= 0:
            place_region_gid = gid
            break

    if place_sid < 0:
        place_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, PICK_PLACE_DEFAULT_REGION)
    if place_region_gid < 0:
        place_region_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, PICK_PLACE_DEFAULT_REGION)
    if place_region_gid < 0:
        place_region_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "region_kitchen")
    return int(place_sid), int(place_region_gid)


def _resolve_pick_object_ids(object_name: str):
    raw = str(object_name or "").strip()
    norm = _norm_name(raw)
    candidates = [raw, norm]
    if PICK_PLACE_DEFAULT_OBJECT not in candidates:
        candidates.append(PICK_PLACE_DEFAULT_OBJECT)
    candidates.extend([n for n in PICK_PLACE_OBJECT_CANDIDATES if n not in candidates])

    body_name = ""
    body_id = -1
    for n in candidates:
        if not n:
            continue
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
        if bid >= 0:
            body_id = int(bid)
            body_name = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or n)
            break

    if body_id < 0:
        return None

    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{body_name}_geom")
    if geom_id < 0 and int(model.body_geomnum[body_id]) > 0:
        geom_id = int(model.body_geomadr[body_id])

    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{body_name}_free")
    if joint_id < 0 and int(model.body_jntnum[body_id]) > 0:
        joint_id = int(model.body_jntadr[body_id])
    if joint_id < 0:
        return None

    qadr = int(model.jnt_qposadr[joint_id])
    dadr = int(model.jnt_dofadr[joint_id])
    return {
        "object_name": body_name,
        "object_bid": int(body_id),
        "object_gid": int(geom_id),
        "object_qadr": qadr,
        "object_dadr": dadr,
    }


def _pick_place_is_active() -> bool:
    with pick_place_lock:
        return bool(pick_place_state.get("active", False))


def _start_pick_and_place_in_sim(params=None):
    if not ARM_RUNTIME_READY:
        return False, "pick_and_place_unavailable:arm_not_ready"
    _refresh_plugin_proc()
    with plugin_lock:
        if plugin_proc is not None and plugin_proc.poll() is None:
            return False, f"plugin_busy:{plugin_name}"

    params = params if isinstance(params, dict) else {}
    obj = str(params.get("object", PICK_PLACE_DEFAULT_OBJECT) or PICK_PLACE_DEFAULT_OBJECT).strip()
    reg = str(params.get("region", PICK_PLACE_DEFAULT_REGION) or PICK_PLACE_DEFAULT_REGION).strip()

    ids = _resolve_pick_object_ids(obj)
    if ids is None:
        return False, f"pick_object_not_found:{obj}"

    place_sid, place_region_gid = _resolve_region_ids(reg)
    if place_sid < 0 or place_region_gid < 0:
        return False, f"pick_region_not_found:{reg}"

    with pick_place_lock:
        if pick_place_state.get("active", False):
            return False, "plugin_busy:pick_and_place"
        pick_place_state["active"] = True
        pick_place_state["state"] = "locate"
        pick_place_state["state_enter_t"] = float(data.time)
        pick_place_state["object_name"] = str(ids["object_name"])
        pick_place_state["region_name"] = str(reg)
        pick_place_state["object_bid"] = int(ids["object_bid"])
        pick_place_state["object_gid"] = int(ids["object_gid"])
        pick_place_state["object_qadr"] = int(ids["object_qadr"])
        pick_place_state["object_dadr"] = int(ids["object_dadr"])
        pick_place_state["place_sid"] = int(place_sid)
        pick_place_state["place_region_gid"] = int(place_region_gid)
        pick_place_state["picked"] = False
        pick_place_state["dropped"] = False
        pick_place_state["grasp_yaw"] = 0.0
        pick_place_state["arm_target"] = np.array(ARM_REST_POSE, copy=True)
        pick_place_state["nav_dispatched"] = False
        pick_place_state["nav_goal_x"] = 0.0
        pick_place_state["nav_goal_y"] = 0.0

    st = get_state()
    x, y = st["pos"][0], st["pos"][1]
    with cmd_lock:
        cmd_state["action"] = "idle"
        cmd_state["dest_x"] = float(x)
        cmd_state["dest_y"] = float(y)
        cmd_state["dest_yaw"] = None
        cmd_state["manual_until"] = float(data.time)
        cmd_state["path_waypoints"] = []
        cmd_state["path_idx"] = 0

    print(
        "[PICK_PLACE_START] "
        f"object={pick_place_state['object_name']} region={reg} "
        "states=locate->navigate_pick(goto)->reach_pick->grasp->lift_pick->navigate_place(goto)->reach_place->release"
    )
    return True, "ok"


def _stop_pick_and_place_in_sim(reason: str = "stop"):
    with pick_place_lock:
        if not pick_place_state.get("active", False):
            return True, "already_stopped"
        obj_dadr = int(pick_place_state.get("object_dadr", -1))
        pick_place_state["active"] = False
        pick_place_state["state"] = "idle"
        pick_place_state["picked"] = False
        pick_place_state["dropped"] = False
        pick_place_state["arm_target"] = np.array(ARM_REST_POSE, copy=True)
        pick_place_state["nav_dispatched"] = False
        pick_place_state["nav_goal_x"] = 0.0
        pick_place_state["nav_goal_y"] = 0.0
    if obj_dadr >= 0:
        try:
            data.qvel[obj_dadr : obj_dadr + 6] = 0.0
        except Exception:
            pass
    try:
        _set_cmd_from_control({"action": "idle"})
    except Exception:
        pass
    print(f"[PICK_PLACE_STOP] reason={reason}")
    return True, "ok"


def _dispatch_pick_place_goto(goal_x: float, goal_y: float):
    ctrl = {
        "action": "goto",
        "target_position": {"x": float(goal_x), "y": float(goal_y), "frame": "world"},
        "target_pose": {"yaw_rad": 0.0, "frame": "body"},
        "trajectory_shape": "line",
        "target_speed": {
            "linear": float(PICK_PLACE_GOTO_LINEAR),
            "angular": float(PICK_PLACE_GOTO_ANGULAR),
        },
    }
    return _set_cmd_from_control(ctrl)


def _apply_arm_target(dt: float, target):
    if not ARM_RUNTIME_READY:
        return
    for i in range(3):
        qadr = int(arm_joint_qadr[i])
        dadr = int(arm_joint_dadr[i])
        if qadr < 0 or dadr < 0:
            continue
        q_now = float(data.qpos[qadr])
        if i == 0:
            q_err = wrap_pi(float(target[i] - q_now))
        else:
            q_err = float(target[i] - q_now)
        dq = clamp(q_err, -ARM_SLEW_RAD_S[i] * dt, ARM_SLEW_RAD_S[i] * dt)
        data.qpos[qadr] = q_now + dq
        data.qvel[dadr] = 0.0


def _step_pick_and_place(st):
    dt = float(model.opt.timestep)
    fwd_cmd = 0.0
    turn_cmd = 0.0
    override = False

    with pick_place_lock:
        active = bool(pick_place_state.get("active", False))
        if not active:
            target = np.array(ARM_REST_POSE, copy=True)
            pick_place_state["arm_target"] = target
            picked = False
            obj_qadr = -1
            obj_dadr = -1
        else:
            override = False
            state = str(pick_place_state.get("state", "idle"))
            sim_t = float(data.time)
            car_pos = np.array(data.xpos[car_bid], dtype=float)
            car_yaw = float(st["rpy"][2])

            obj_bid = int(pick_place_state.get("object_bid", -1))
            obj_gid = int(pick_place_state.get("object_gid", -1))
            obj_qadr = int(pick_place_state.get("object_qadr", -1))
            obj_dadr = int(pick_place_state.get("object_dadr", -1))
            place_sid = int(pick_place_state.get("place_sid", -1))
            place_region_gid = int(pick_place_state.get("place_region_gid", -1))
            obj_name = str(pick_place_state.get("object_name", "object"))

            if obj_bid < 0 or place_sid < 0:
                pick_place_state["active"] = False
                pick_place_state["state"] = "idle"
                pick_place_state["nav_dispatched"] = False
                pick_place_state["nav_goal_x"] = 0.0
                pick_place_state["nav_goal_y"] = 0.0
                target = np.array(ARM_REST_POSE, copy=True)
                pick_place_state["arm_target"] = target
                picked = False
                override = False
                try:
                    _set_cmd_from_control({"action": "idle"})
                except Exception:
                    pass
                print("[PICK_PLACE_ABORT] missing object/region ids")
            else:
                obj_pos = np.array(data.xpos[obj_bid], dtype=float)
                ee_pos = np.array(data.site_xpos[arm_ee_sid], dtype=float)
                place_pos = np.array(data.site_xpos[place_sid], dtype=float)

                dx_pick = float(obj_pos[0] - car_pos[0])
                dy_pick = float(obj_pos[1] - car_pos[1])
                dist_pick = math.hypot(dx_pick, dy_pick)
                dx_place = float(place_pos[0] - car_pos[0])
                dy_place = float(place_pos[1] - car_pos[1])
                dist_place = math.hypot(dx_place, dy_place)
                ee_dist_pick = float(np.linalg.norm(obj_pos - ee_pos))

                ee_touch_obj = _geoms_in_contact(arm_ee_pad_gid, obj_gid)
                obj_touch_floor = _geoms_in_contact(obj_gid, floor_gid)
                obj_in_place_region = _point_in_region_geom_xy(
                    place_region_gid,
                    float(obj_pos[0]),
                    float(obj_pos[1]),
                )

                if state == "locate":
                    print(
                        f"[PICK_PLACE_LOCATE] {obj_name}=({obj_pos[0]:.3f},{obj_pos[1]:.3f}) "
                        f"target=({place_pos[0]:.3f},{place_pos[1]:.3f})"
                    )
                    pick_place_state["state"] = "navigate_pick"
                    pick_place_state["state_enter_t"] = sim_t
                    pick_place_state["nav_dispatched"] = False
                    pick_place_state["nav_goal_x"] = float(obj_pos[0])
                    pick_place_state["nav_goal_y"] = float(obj_pos[1])
                    state = "navigate_pick"

                if state == "navigate_pick":
                    if not bool(pick_place_state.get("nav_dispatched", False)):
                        gx = float(pick_place_state.get("nav_goal_x", obj_pos[0]))
                        gy = float(pick_place_state.get("nav_goal_y", obj_pos[1]))
                        ok_nav, msg_nav = _dispatch_pick_place_goto(gx, gy)
                        if ok_nav:
                            pick_place_state["nav_dispatched"] = True
                            print(f"[PICK_GOTO] dispatched to_pick target=({gx:.3f},{gy:.3f})")
                        else:
                            print(f"[PICK_GOTO_WARN] to_pick dispatch failed: {msg_nav}")

                    if dist_pick < ARM_PICKUP_RANGE:
                        _set_cmd_from_control({"action": "idle"})
                        pick_place_state["state"] = "reach_pick"
                        pick_place_state["state_enter_t"] = sim_t
                        pick_place_state["nav_dispatched"] = False
                        print("[PICK_PLACE_NAV] in pickup range, reaching")

                elif state == "reach_pick":
                    target_pick = np.array([obj_pos[0], obj_pos[1], obj_pos[2] + ARM_PICK_Z_BIAS], dtype=float)
                    gyaw, q2, q3 = _arm_target_for_world_point(car_pos, car_yaw, target_pick)
                    pick_place_state["grasp_yaw"] = gyaw
                    pick_place_state["arm_target"][0] = gyaw
                    pick_place_state["arm_target"][1] = q2
                    pick_place_state["arm_target"][2] = q3
                    if ee_touch_obj:
                        pick_place_state["picked"] = True
                        pick_place_state["dropped"] = False
                        pick_place_state["state"] = "grasp"
                        pick_place_state["state_enter_t"] = sim_t
                        print(f"[PICK_PLACE_GRASP] contact success, ee_dist={ee_dist_pick:.3f}")

                elif state == "grasp":
                    gyaw = float(pick_place_state.get("grasp_yaw", 0.0))
                    pick_place_state["arm_target"][0] = gyaw
                    if (sim_t - float(pick_place_state["state_enter_t"])) > 0.25:
                        pick_place_state["state"] = "lift_pick"
                        pick_place_state["state_enter_t"] = sim_t
                        print("[PICK_PLACE_LIFT] lifting before transport")

                elif state == "lift_pick":
                    gyaw = float(pick_place_state.get("grasp_yaw", 0.0))
                    pick_place_state["arm_target"][0] = gyaw
                    pick_place_state["arm_target"][1] = float(ARM_CARRY_POSE[1])
                    pick_place_state["arm_target"][2] = float(ARM_CARRY_POSE[2])
                    if (sim_t - float(pick_place_state["state_enter_t"])) > 0.70:
                        pick_place_state["state"] = "navigate_place"
                        pick_place_state["state_enter_t"] = sim_t
                        pick_place_state["nav_dispatched"] = False
                        pick_place_state["nav_goal_x"] = float(place_pos[0])
                        pick_place_state["nav_goal_y"] = float(place_pos[1])
                        print("[PICK_PLACE_NAV] going to target region")

                elif state == "navigate_place":
                    gyaw = float(pick_place_state.get("grasp_yaw", 0.0))
                    pick_place_state["arm_target"][0] = gyaw
                    pick_place_state["arm_target"][1] = float(ARM_CARRY_POSE[1])
                    pick_place_state["arm_target"][2] = float(ARM_CARRY_POSE[2])

                    if not bool(pick_place_state.get("nav_dispatched", False)):
                        gx = float(pick_place_state.get("nav_goal_x", place_pos[0]))
                        gy = float(pick_place_state.get("nav_goal_y", place_pos[1]))
                        ok_nav, msg_nav = _dispatch_pick_place_goto(gx, gy)
                        if ok_nav:
                            pick_place_state["nav_dispatched"] = True
                            print(f"[PICK_GOTO] dispatched to_place target=({gx:.3f},{gy:.3f})")
                        else:
                            print(f"[PICK_GOTO_WARN] to_place dispatch failed: {msg_nav}")

                    if dist_place < ARM_PLACE_RANGE:
                        _set_cmd_from_control({"action": "idle"})
                        pick_place_state["state"] = "reach_place"
                        pick_place_state["state_enter_t"] = sim_t
                        pick_place_state["nav_dispatched"] = False
                        print("[PICK_PLACE_PLACE] in place range, lowering")

                elif state == "reach_place":
                    half_h = float(model.geom_size[obj_gid][2]) if obj_gid >= 0 else 0.03
                    target_place = np.array([place_pos[0], place_pos[1], half_h + abs(ARM_HOLD_Z_OFFSET)], dtype=float)
                    pyaw, q2, q3 = _arm_target_for_world_point(car_pos, car_yaw, target_place)
                    pick_place_state["arm_target"][0] = pyaw
                    pick_place_state["arm_target"][1] = q2
                    pick_place_state["arm_target"][2] = q3
                    if obj_in_place_region and obj_touch_floor:
                        pick_place_state["state"] = "release"
                        pick_place_state["state_enter_t"] = sim_t
                        print("[PICK_PLACE_RELEASE] object in region and touching floor")
                    elif (sim_t - float(pick_place_state["state_enter_t"])) > 3.0:
                        print("[PICK_PLACE_WAIT] waiting floor contact")

                elif state == "release":
                    if not bool(pick_place_state.get("dropped", False)):
                        pick_place_state["picked"] = False
                        pick_place_state["dropped"] = True
                        if obj_dadr >= 0:
                            data.qvel[obj_dadr : obj_dadr + 6] = 0.0
                    pick_place_state["arm_target"] = np.array(ARM_REST_POSE, copy=True)
                    if (sim_t - float(pick_place_state["state_enter_t"])) > 0.8:
                        pick_place_state["active"] = False
                        pick_place_state["state"] = "idle"
                        pick_place_state["nav_dispatched"] = False
                        pick_place_state["nav_goal_x"] = 0.0
                        pick_place_state["nav_goal_y"] = 0.0
                        _set_cmd_from_control({"action": "idle"})
                        print("[PICK_PLACE_DONE] completed in current simulation")
                        override = False

                target = np.array(pick_place_state["arm_target"], dtype=float, copy=True)
                picked = bool(pick_place_state.get("picked", False))

    _apply_arm_target(dt, target)

    if picked and obj_qadr >= 0 and obj_dadr >= 0 and arm_ee_sid >= 0:
        ee_pos = np.array(data.site_xpos[arm_ee_sid], dtype=float)
        hold_pos = ee_pos + np.array([0.0, 0.0, ARM_HOLD_Z_OFFSET], dtype=float)
        data.qpos[obj_qadr : obj_qadr + 3] = hold_pos
        data.qpos[obj_qadr + 3 : obj_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        data.qvel[obj_dadr : obj_dadr + 6] = 0.0

    return override, float(clamp(fwd_cmd, -1.0, 1.0)), float(clamp(turn_cmd, -1.0, 1.0))


def _refresh_plugin_proc():
    global plugin_proc, plugin_name
    with plugin_lock:
        if plugin_proc is None:
            return
        if plugin_proc.poll() is None:
            return
        rc = plugin_proc.returncode
        print(f"[PLUGIN_EXIT] name={plugin_name} rc={rc}")
        plugin_proc = None
        plugin_name = ""


def _start_plugin(name: str, params=None):
    global plugin_proc, plugin_name
    _refresh_plugin_proc()
    p = str(name or "").strip().lower()
    params = params if isinstance(params, dict) else {}
    if p == "pick_and_place":
        return _start_pick_and_place_in_sim(params=params)
    if _pick_place_is_active():
        return False, "plugin_busy:pick_and_place"
    if p == "arm_pick_demo":
        script = ARM_PICK_PLUGIN
        argv = [sys.executable, str(script)]
    else:
        return False, f"unknown_plugin:{p}"
    if not script.exists():
        return False, f"plugin_not_found:{script}"
    with plugin_lock:
        if plugin_proc is not None and plugin_proc.poll() is None:
            return False, f"plugin_busy:{plugin_name}"
        try:
            plugin_proc = subprocess.Popen(argv, cwd=str(BASE_DIR))
            plugin_name = p
            print(f"[PLUGIN_START] name={plugin_name} pid={plugin_proc.pid}")
        except Exception as e:
            plugin_proc = None
            plugin_name = ""
            return False, f"plugin_start_failed:{e}"
    return True, "ok"


def _stop_plugin(name: str = ""):
    global plugin_proc, plugin_name
    _refresh_plugin_proc()
    p = str(name or "").strip().lower()
    if p in ("", "pick_and_place"):
        if _pick_place_is_active():
            return _stop_pick_and_place_in_sim(reason="cmd_stop")
        if p == "pick_and_place":
            return True, "already_stopped"
    with plugin_lock:
        if plugin_proc is None or plugin_proc.poll() is not None:
            plugin_proc = None
            plugin_name = ""
            return True, "already_stopped"
        if p and p != plugin_name:
            return False, f"plugin_mismatch:running={plugin_name}"
        try:
            plugin_proc.terminate()
            print(f"[PLUGIN_STOP] name={plugin_name}")
        except Exception as e:
            return False, f"plugin_stop_failed:{e}"
    return True, "ok"


def pose_server():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, POSE_PORT))
    srv.listen(8)
    print(f"[PoseServer] listening on {POSE_PORT}")
    while True:
        conn, _ = srv.accept()
        try:
            msg = json.dumps(get_state(), separators=(",", ":")) + "\n"
            conn.sendall(msg.encode("utf-8"))
        finally:
            conn.close()


def _available_camera_names():
    names = []
    for i in range(model.ncam):
        n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)
        if n:
            names.append(n)
    return names


def _normalize_camera_name(cam_in: str) -> str:
    cam = (cam_in or "").strip()
    if not cam:
        cam = "front_cam"
    aliases = {
        "front": "front_cam",
        "frontcam": "front_cam",
        "front_camera": "front_cam",
        "camera_front": "front_cam",
    }
    return aliases.get(cam, cam)


def _set_cmd_from_control(control):
    if not isinstance(control, dict):
        return False, "bad_control"

    action = control.get("action", "goto")
    if action not in ("idle", "goto", "circle", "photo", "ctrl", "rotation", "plugin"):
        action = "goto"

    if action == "plugin":
        plugin = str(control.get("plugin", control.get("name", "")) or "").strip()
        op = str(control.get("op", "start") or "start").strip().lower()
        plugin_params = control.get("params", {})
        if op == "start":
            ok, msg = _start_plugin(plugin, params=plugin_params)
            if ok:
                # Keep base safe while plugin is running.
                st = get_state()
                x, y = st["pos"][0], st["pos"][1]
                with cmd_lock:
                    cmd_state["action"] = "idle"
                    cmd_state["dest_x"] = float(x)
                    cmd_state["dest_y"] = float(y)
                    cmd_state["dest_yaw"] = None
                    cmd_state["manual_until"] = float(data.time)
                    cmd_state["path_waypoints"] = []
                    cmd_state["path_idx"] = 0
            return ok, msg
        if op == "stop":
            return _stop_plugin(plugin)
        return False, f"bad_plugin_op:{op}"

    if action == "ctrl":
        fwd = float(control.get("forward", 0.0))
        trn = float(control.get("turn", 0.0))
        dur = float(control.get("duration", 0.2))
        dur = max(0.0, min(2.0, dur))
        with cmd_lock:
            cmd_state["action"] = "ctrl"
            cmd_state["manual_fwd"] = clamp(fwd, -max_forward, max_forward)
            cmd_state["manual_turn"] = clamp(trn, -max_turn, max_turn)
            cmd_state["manual_until"] = float(data.time) + dur
            cmd_state["path_waypoints"] = []
            cmd_state["path_idx"] = 0
        return True, "ok"

    if action == "photo":
        cam = _normalize_camera_name(str(control.get("camera", "front_cam")))
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        if cam_id < 0:
            return False, f"camera_not_found:{cam}; available={_available_camera_names()}"
        detect_prompt = str(control.get("detect_prompt", "") or "").strip()
        capture_only = bool(control.get("capture_only", False))
        reuse_last = bool(control.get("reuse_last", False))

        with photo_cond:
            photo_req["pending"] = True
            photo_req["done"] = False
            photo_req["error"] = ""
            photo_req["packet"] = None
            photo_req["camera"] = cam
            photo_req["detect_prompt"] = detect_prompt
            photo_req["capture_only"] = capture_only
            photo_req["reuse_last"] = reuse_last
            photo_req["req_id"] += 1
            rid = photo_req["req_id"]
            photo_cond.notify_all()
        return True, {"mode": "photo", "req_id": rid}
    
    if action == "idle":
        # idle: hard stop; clear manual window and pin goal to current pose
        st = get_state()
        x, y = st["pos"][0], st["pos"][1]
        with cmd_lock:
            cmd_state["action"] = "idle"
            cmd_state["dest_x"] = float(x)
            cmd_state["dest_y"] = float(y)
            cmd_state["dest_yaw"] = float(st["rpy"][2])
            cmd_state["start_sim"] = None
            cmd_state["phi"] = None
            cmd_state["last_sim"] = None
            cmd_state["manual_until"] = float(data.time)  # expire manual immediately
            cmd_state["manual_fwd"] = 0.0
            cmd_state["manual_turn"] = 0.0
            cmd_state["speed_lin"] = max_forward
            cmd_state["speed_ang"] = max_turn
            cmd_state["path_waypoints"] = []
            cmd_state["path_idx"] = 0
        return True, "ok"


    if action == "goto" or action == "rotation":
        # 鏂版牸寮忔敮鎸?target_position/target_pose/target_speed/trajectory_shape
        tp = control.get("target_position", None)
        pose = control.get("target_pose", None)
        spd = control.get("target_speed", None)

        st = get_state()
        cur_x, cur_y, cur_yaw = st["pos"][0], st["pos"][1], st["rpy"][2]

        dx = control.get("dest_x", None)
        dy = control.get("dest_y", None)
        if isinstance(tp, dict) and "x" in tp and "y" in tp:
            frame = tp.get("frame", "body")
            if frame == "body":
                bx, by = float(tp.get("x", 0.0)), float(tp.get("y", 0.0))
                dx = cur_x + bx * math.cos(cur_yaw) - by * math.sin(cur_yaw)
                dy = cur_y + bx * math.sin(cur_yaw) + by * math.cos(cur_yaw)
            else:
                dx = float(tp.get("x", 0.0))
                dy = float(tp.get("y", 0.0))
        if dx is None or dy is None:
            return False, "missing_dest"

        dest_yaw = None
        if isinstance(pose, dict) and "yaw_rad" in pose:
            frame_pose = pose.get("frame", "body")
            yaw_in = float(pose.get("yaw_rad", 0.0))
            dest_yaw = cur_yaw + yaw_in if frame_pose == "body" else yaw_in

        speed_lin = max_forward
        speed_ang = max_turn
        if isinstance(spd, dict):
            speed_lin = clamp(float(spd.get("linear", speed_lin)), -max_forward, max_forward)
            speed_ang = clamp(float(spd.get("angular", speed_ang)), -max_turn, max_turn)

        waypoints = []
        if action == "goto":
            if task_list is None:
                print("[A_STAR_WARN] Task_list import failed, fallback straight goto")
            else:
                try:
                    path = task_list.plan_path_xy(
                        (float(cur_x), float(cur_y)),
                        (float(dx), float(dy)),
                        grid_step=task_list.A_STAR_GRID_STEP,
                        safety_margin=task_list.A_STAR_SAFETY_MARGIN,
                    )
                    if len(path) > 1:
                        waypoints = [(float(px), float(py)) for px, py in path[1:]]
                        dx, dy = waypoints[0]
                        print(
                            f"[A_STAR] waypoints={len(waypoints)} "
                            f"start=({cur_x:.3f},{cur_y:.3f}) goal=({path[-1][0]:.3f},{path[-1][1]:.3f})"
                        )
                except Exception as e:
                    print(f"[A_STAR_WARN] fallback straight goto: {e}")

        with cmd_lock:
            cmd_state["action"] = action
            cmd_state["dest_x"] = float(dx)
            cmd_state["dest_y"] = float(dy)
            cmd_state["dest_yaw"] = dest_yaw
            cmd_state["start_sim"] = None
            cmd_state["phi"] = None
            cmd_state["last_sim"] = None
            cmd_state["speed_lin"] = speed_lin
            cmd_state["speed_ang"] = speed_ang
            cmd_state["path_waypoints"] = waypoints if action == "goto" else []
            cmd_state["path_idx"] = 0
        return True, "ok"

    cx = control.get("center_x", None)
    cy = control.get("center_y", None)
    r = control.get("radius", None)
    direction = control.get("direction", "ccw")
    speed = control.get("speed", 0.20)
    duration = control.get("duration", 20.0)

    if cx is None or cy is None or r is None:
        return False, "missing_center_or_radius"
    if direction not in ("ccw", "cw"):
        direction = "ccw"

    with cmd_lock:
        cmd_state["action"] = "circle"
        cmd_state["center_x"] = float(cx)
        cmd_state["center_y"] = float(cy)
        cmd_state["radius"] = max(1e-3, float(r))
        cmd_state["direction"] = direction
        cmd_state["speed"] = max(0.0, float(speed))
        cmd_state["duration"] = max(0.0, float(duration))
        cmd_state["start_sim"] = float(data.time)
        cmd_state["dest_yaw"] = None
        cmd_state["speed_lin"] = max_forward
        cmd_state["speed_ang"] = max_turn
        cmd_state["path_waypoints"] = []
        cmd_state["path_idx"] = 0
        st = get_state()
        x, y = st["pos"][0], st["pos"][1]
        cmd_state["phi"] = math.atan2(y - cmd_state["center_y"], x - cmd_state["center_x"])
        cmd_state["last_sim"] = float(data.time)
    return True, "ok"


def cmd_server():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, CMD_PORT))
    srv.listen(8)
    print(f"[CmdServer] listening on {CMD_PORT}")
    while True:
        conn, _ = srv.accept()
        try:
            line = conn.makefile("r", encoding="utf-8", newline="\n").readline().strip()
            obj = json.loads(line) if line else {}

            ok, msg = _set_cmd_from_control(obj)

            if ok and isinstance(msg, dict) and msg.get("mode") == "photo":
                rid = msg["req_id"]
                t0 = time.time()
                with photo_cond:
                    while True:
                        if photo_req["done"] and photo_req["req_id"] == rid:
                            if photo_req["error"]:
                                resp = {"status": "error", "message": photo_req["error"], "req_id": rid}
                            else:
                                resp = {"status": "ok", "packet": photo_req["packet"], "req_id": rid}
                            break
                        if time.time() - t0 > 10.0:
                            resp = {"status": "error", "message": "photo_timeout", "req_id": rid}
                            break
                        photo_cond.wait(timeout=0.1)

                conn.sendall((json.dumps(resp, separators=(",", ":")) + "\n").encode("utf-8"))
                print(f"[PHOTO_REQ] t_sim={data.time:7.3f}  req_id={rid}  status={resp.get('status')}")
                continue

            if ok:
                conn.sendall(b'{"status":"ok"}\n')
            else:
                conn.sendall((json.dumps({"status": "error", "message": msg}, separators=(",", ":")) + "\n").encode("utf-8"))
        except Exception as e:
            try:
                conn.sendall((json.dumps({"status": "error", "message": str(e)}, separators=(",", ":")) + "\n").encode("utf-8"))
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass


threading.Thread(target=pose_server, daemon=True).start()
threading.Thread(target=cmd_server, daemon=True).start()

renderer = mujoco.Renderer(model, width=640, height=480)
try:
    renderer.scene.option.geomgroup[3] = 0
except Exception:
    pass


def _circle_goal(st):
    x, y = st["pos"][0], st["pos"][1]
    with cmd_lock:
        cx = cmd_state["center_x"]
        cy = cmd_state["center_y"]
        r = cmd_state["radius"]
        direction = cmd_state["direction"]
        speed = cmd_state["speed"]
        duration = cmd_state["duration"]
        start_sim = cmd_state["start_sim"]
        phi = cmd_state["phi"]
        last_sim = cmd_state["last_sim"]

    if start_sim is not None and duration > 0.0:
        if float(st["sim_time"]) - float(start_sim) >= duration:
            with cmd_lock:
                cmd_state["action"] = "goto"
                cmd_state["dest_x"] = float(x)
                cmd_state["dest_y"] = float(y)
                cmd_state["start_sim"] = None
                cmd_state["phi"] = None
                cmd_state["last_sim"] = None
            return float(x), float(y)

    sgn = 1.0 if direction == "ccw" else -1.0
    if phi is None:
        phi = math.atan2(y - cy, x - cx)
        last_sim = float(st["sim_time"])

    dt = max(0.0, float(st["sim_time"]) - float(last_sim))
    omega = 0.0 if speed <= 0.0 else (speed / r)
    phi = phi + sgn * omega * dt

    delta = 0.35
    tg = phi + sgn * delta
    gx = cx + r * math.cos(tg)
    gy = cy + r * math.sin(tg)

    with cmd_lock:
        cmd_state["phi"] = float(phi)
        cmd_state["last_sim"] = float(st["sim_time"])

    return float(gx), float(gy)


def _img_png_data_url(img_uint8_rgb):
    buf = io.BytesIO()
    imageio.imwrite(buf, img_uint8_rgb, format="png")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/png;base64," + b64


def _depth_vis_png_data_url(depth_m):
    d = np.array(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0)
    if np.any(valid):
        lo = float(np.percentile(d[valid], 5))
        hi = float(np.percentile(d[valid], 95))
        if hi <= lo:
            hi = lo + 1e-3
    else:
        lo, hi = 0.0, 1.0
    x = (np.clip(d, lo, hi) - lo) / (hi - lo + 1e-12)
    vis = (255.0 * (1.0 - x)).astype(np.uint8)
    vis_rgb = np.stack([vis, vis, vis], axis=-1)
    return _img_png_data_url(vis_rgb)


def _depth_npy_data_url(depth_m):
    buf = io.BytesIO()
    np.save(buf, np.array(depth_m, dtype=np.float32), allow_pickle=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:application/octet-stream;base64," + b64


def _min_obstacle_ahead(max_ahead=1.0, lateral_tol=0.35):
    """
    绮楃暐閬块殰锛氶亶鍘嗘墍鏈?geom锛堥櫎鍦伴潰/杞﹁韩锛夛紝鍦ㄨ溅鍓嶆柟 max_ahead 鑼冨洿鍐呫€佸乏鍙宠宸?< lateral_tol 鏃惰繑鍥炴渶杩戝墠鍚戣窛绂汇€?    鑻ユ棤闅滅锛岃繑鍥?None锛涘惁鍒欒繑鍥?(dist, lat) 鍏朵腑 lat>0 琛ㄧず闅滅鍦ㄥ乏渚с€?    """
    car_pos = data.qpos[car_qpos_adr : car_qpos_adr + 3]
    car_yaw = get_state()["rpy"][2]
    fwd = np.array([math.cos(car_yaw), math.sin(car_yaw), 0.0])
    left = np.array([-math.sin(car_yaw), math.cos(car_yaw), 0.0])

    min_proj = None
    min_lat = 0.0
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if not name:
            continue
        if "floor" in name or "plane" in name:
            continue
        if "car" in name:
            continue
        pos = data.geom_xpos[gid]
        vec = np.array(pos) - np.array(car_pos)
        proj = float(np.dot(vec, fwd))
        lat = float(abs(np.dot(vec, left)))
        if proj <= 0.0 or proj > max_ahead:
            continue
        if lat > lateral_tol:
            continue
        if min_proj is None or proj < min_proj:
            min_proj = proj
            min_lat = np.dot(vec, left)
    if min_proj is None:
        return None
    return (float(min_proj), float(min_lat))


def _detect_color_objects(rgb, depth, detect_prompt=""):
    """
    GroundingDINO detection.
    返回:
      objects: List[{"name","u","v","dist_m"}]
      dino_detections: List[{"name","score","box_xyxy","center_uv","dist_m","label_raw"}]
    """
    global _gd_disable_reason, _gd_warned

    if rgb is None or depth is None:
        return [], []

    req = [GD_SCRIPT, GD_CONFIG, GD_WEIGHTS]
    missing = [str(p) for p in req if not p.exists()]
    if missing:
        _gd_disable_reason = "missing_files:" + ",".join(missing)
        if not _gd_warned:
            print(f"[GDINO_DISABLED] {_gd_disable_reason}")
            _gd_warned = True
        return [], []

    try:
        GD_DEMO_IMAGE.parent.mkdir(parents=True, exist_ok=True)
        GD_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(str(GD_DEMO_IMAGE), np.array(rgb, dtype=np.uint8))
    except Exception as e:
        if not _gd_warned:
            print(f"[GDINO_WRITE_ERROR] {e}")
            _gd_warned = True
        return [], []

    prompt_primary = str(detect_prompt or "").strip() or GD_ALL_ELEMENTS_PROMPT

    py_candidates = []
    py_env = str(os.environ.get("GROUNDING_DINO_PYTHON", "") or "").strip()
    if py_env:
        py_candidates.append(py_env)
    if GD_VENV_PYTHON.exists():
        py_candidates.append(str(GD_VENV_PYTHON))
    py_candidates.append(sys.executable)
    seen = set()
    py_candidates = [p for p in py_candidates if not (p in seen or seen.add(p))]

    def _run_once(prompt_txt: str, box_th: float, text_th: float):
        last_err = ""
        for pyexe in py_candidates:
            cmd = [
                pyexe,
                str(GD_SCRIPT),
                "-c",
                str(GD_CONFIG),
                "-p",
                str(GD_WEIGHTS),
                "-i",
                str(GD_DEMO_IMAGE),
                "-o",
                str(GD_OUTPUT_DIR),
                "-t",
                prompt_txt,
                "--box_threshold",
                str(box_th),
                "--text_threshold",
                str(text_th),
            ]
            if GD_CPU_ONLY:
                cmd.append("--cpu-only")
            try:
                env = os.environ.copy()
                gd_root = str(GD_DIR)
                pp = str(env.get("PYTHONPATH", "") or "").strip()
                env["PYTHONPATH"] = (gd_root + os.pathsep + pp) if pp else gd_root
                proc = subprocess.run(
                    cmd,
                    cwd=str(GD_DIR),
                    capture_output=True,
                    text=True,
                    timeout=GD_TIMEOUT_S,
                    check=False,
                    env=env,
                )
            except Exception as e:
                last_err = str(e)
                print(f"[GDINO_PY_FAIL] py={pyexe} err={e}")
                continue

            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                last_err = " | ".join(tail)
                print(f"[GDINO_PY_FAIL] py={pyexe} rc={proc.returncode} msg={last_err}")
                continue

            print(f"[GDINO_PY_OK] py={pyexe}")
            try:
                with open(GD_PRED_JSON, "r", encoding="utf-8") as f:
                    pred = json.load(f)
            except Exception as e:
                last_err = str(e)
                print(f"[GDINO_JSON_ERROR] py={pyexe} err={e}")
                continue
            dets = pred.get("detections", [])
            if not isinstance(dets, list):
                dets = []
            return dets

        if not _gd_warned:
            print(f"[GDINO_FAILED_ALL_PY] last_err={last_err}")
        return None

    attempts = [
        ("primary", prompt_primary, float(GD_BOX_THRESHOLD), float(GD_TEXT_THRESHOLD)),
    ]
    if prompt_primary != GD_ALL_ELEMENTS_PROMPT:
        attempts.append(
            (
                "merge_all",
                prompt_primary + " " + GD_ALL_ELEMENTS_PROMPT,
                min(0.20, float(GD_BOX_THRESHOLD)),
                min(0.15, float(GD_TEXT_THRESHOLD)),
            )
        )
    attempts.append(
        (
            "broad_low",
            "cube . box . object . obstacle . floor .",
            min(0.16, float(GD_BOX_THRESHOLD)),
            min(0.12, float(GD_TEXT_THRESHOLD)),
        )
    )

    detections = []
    picked = None
    for mode, ptxt, bth, tth in attempts:
        dets = _run_once(ptxt, bth, tth)
        if dets is None:
            _gd_warned = True
            return [], []
        print(
            f"[GDINO_TRY] mode={mode} det_count={len(dets)} "
            f"box_th={bth:.2f} text_th={tth:.2f} prompt={ptxt[:120]}"
        )
        if dets:
            detections = dets
            picked = mode
            break
    if not detections:
        print(f"[GDINO_EMPTY] prompt_primary={prompt_primary[:120]}")
    else:
        print(f"[GDINO_PICK] mode={picked} det_count={len(detections)}")

    d = np.array(depth, dtype=np.float32)
    h, w = d.shape if d.ndim == 2 else (0, 0)
    out = []
    raw_out = []

    for rec in detections:
        if not isinstance(rec, dict):
            continue
        label = str(rec.get("label", "")).strip()
        box = rec.get("box_xyxy", None)
        if not (isinstance(box, (list, tuple)) and len(box) == 4):
            continue
        try:
            x0, y0, x1, y1 = [float(v) for v in box]
        except Exception:
            continue

        u = 0.5 * (x0 + x1)
        v = 0.5 * (y0 + y1)

        dist = None
        if h > 0 and w > 0:
            ix0 = int(max(0, min(w - 1, math.floor(min(x0, x1)))))
            ix1 = int(max(0, min(w, math.ceil(max(x0, x1)))))
            iy0 = int(max(0, min(h - 1, math.floor(min(y0, y1)))))
            iy1 = int(max(0, min(h, math.ceil(max(y0, y1)))))
            if ix1 > ix0 and iy1 > iy0:
                patch = d[iy0:iy1, ix0:ix1]
                valid = patch[np.isfinite(patch) & (patch > 0)]
                if valid.size:
                    dist = float(np.median(valid))

        score = None
        m = re.search(r"\(([-+]?\d*\.?\d+)\)\s*$", label)
        if m:
            try:
                score = float(m.group(1))
            except Exception:
                score = None
        name = re.sub(r"\([^()]*\)\s*$", "", label).strip() or "object"
        out.append({"name": name, "u": float(u), "v": float(v), "dist_m": dist})
        raw_out.append(
            {
                "name": name,
                "score": score,
                "box_xyxy": [float(x0), float(y0), float(x1), float(y1)],
                "center_uv": [float(u), float(v)],
                "dist_m": dist,
                "label_raw": label,
            }
        )

    return out, raw_out


def _central_depth(depth_m):
    """
    鍙栨繁搴﹀浘涓績鍖哄煙锛堢害 5% 瑙嗗満锛夌殑涓綅鏁帮紝寰楀埌姝ｅ墠鏂硅窛绂讳及璁°€?    depth_m: HxW float32, NaN/inf 瑙嗕负鏃犳晥
    杩斿洖: float 鎴?None锛堟棤鏈夋晥娣卞害锛?    """
    if depth_m is None:
        return None
    d = np.array(depth_m, dtype=np.float32)
    if d.ndim != 2:
        return None
    h, w = d.shape
    if h == 0 or w == 0:
        return None
    dh = max(1, h // 20)  # 涓績 5% 鍖哄煙
    dw = max(1, w // 20)
    ys = slice(h // 2 - dh, h // 2 + dh)
    xs = slice(w // 2 - dw, w // 2 + dw)
    patch = d[ys, xs]
    mask = np.isfinite(patch) & (patch > 0)
    if not np.any(mask):
        return None
    return float(np.median(patch[mask]))


def _cam_packet(cam_name, w, h):
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
        return {}
    xpos = data.cam_xpos[cam_id].copy()
    xmat = data.cam_xmat[cam_id].copy()
    fovy = float(model.cam_fovy[cam_id]) * math.pi / 180.0
    return {
        "cam_name": cam_name,
        "cam_xpos": [float(xpos[0]), float(xpos[1]), float(xpos[2])],
        "cam_xmat": [float(v) for v in xmat.reshape(-1)],
        "width": int(w),
        "height": int(h),
        "fovy": float(fovy),
    }


def _maybe_take_photo():
    global photo_idx, last_frame
    with photo_cond:
        if not photo_req["pending"]:
            return
        cam = photo_req["camera"]
        detect_prompt = photo_req.get("detect_prompt", "")
        capture_only = bool(photo_req.get("capture_only", False))
        reuse_last = bool(photo_req.get("reuse_last", False))
        rid = photo_req["req_id"]
        photo_req["pending"] = False

    try:
        reused = False
        if (
            reuse_last
            and bool(last_frame.get("valid", False))
            and str(last_frame.get("camera", "")) == cam
            and last_frame.get("rgb") is not None
            and last_frame.get("depth") is not None
        ):
            rgb = np.array(last_frame["rgb"], copy=True)
            depth = np.array(last_frame["depth"], copy=True)
            st = dict(last_frame.get("state") or get_state())
            caminfo = dict(last_frame.get("caminfo") or _cam_packet(cam, rgb.shape[1], rgb.shape[0]))
            saved_path = str(last_frame.get("photo_path") or "")
            reused = True
        else:
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()

            depth = None
            try:
                depth = renderer.render(depth=True)
            except TypeError:
                try:
                    depth = renderer.render(depth=True, segmentation=False)
                except Exception:
                    depth = None
            except Exception:
                depth = None

            if depth is None:
                depth = np.full((rgb.shape[0], rgb.shape[1]), np.nan, dtype=np.float32)

            fname = photo_dir / f"photo_{photo_idx:04d}.png"
            try:
                imageio.imwrite(str(fname), rgb)
                saved_path = str(fname)
            except Exception:
                saved_path = ""

            photo_idx += 1
            try:
                photos = sorted(photo_dir.glob("photo_*.png"))
                while len(photos) > max_photos:
                    try:
                        os.remove(photos[0])
                    except Exception:
                        pass
                    photos.pop(0)
            except Exception:
                pass

            st = get_state()
            caminfo = _cam_packet(cam, rgb.shape[1], rgb.shape[0])
            last_frame = {
                "valid": True,
                "camera": cam,
                "rgb": np.array(rgb, copy=True),
                "depth": np.array(depth, copy=True),
                "state": dict(st),
                "caminfo": dict(caminfo),
                "photo_path": saved_path,
            }

        front_dist = _central_depth(depth)
        objs = []
        dino_dets = []
        if not capture_only:
            objs, dino_dets = _detect_color_objects(rgb, depth, detect_prompt=detect_prompt)
        dino_pred_copy = ""
        dino_raw_copy = ""
        if not capture_only:
            try:
                if GD_PRED_IMAGE.exists():
                    dst1 = photo_dir / f"dino_pred_req{rid:04d}.png"
                    shutil.copyfile(str(GD_PRED_IMAGE), str(dst1))
                    dino_pred_copy = str(dst1)
                    try:
                        shutil.copyfile(str(GD_PRED_IMAGE), str(photo_dir / "dino_pred_latest.png"))
                    except Exception:
                        pass
                if GD_RAW_IMAGE.exists():
                    dst2 = photo_dir / f"dino_raw_req{rid:04d}.png"
                    shutil.copyfile(str(GD_RAW_IMAGE), str(dst2))
                    dino_raw_copy = str(dst2)
                    try:
                        shutil.copyfile(str(GD_RAW_IMAGE), str(photo_dir / "dino_raw_latest.png"))
                    except Exception:
                        pass
            except Exception as e:
                print(f"[GDINO_COPY_WARN] req_id={rid} err={e}")
        rgb_b64 = _img_png_data_url(rgb)
        depth_b64 = _depth_vis_png_data_url(depth)
        depth_npy_b64 = _depth_npy_data_url(depth)
        packet = {
            "state": st,
            "camera": caminfo,
            "rgb_b64": rgb_b64,
            "depth_b64": depth_b64,
            "depth_npy_b64": depth_npy_b64,
            "photo_path": saved_path,
            "front_distance_m": front_dist,
            "objects": objs,
            "dino_detections": dino_dets,
            "dino_pred_path": str(GD_PRED_JSON),
            "dino_pred_image_path": dino_pred_copy,
            "dino_raw_image_path": dino_raw_copy,
        }

        with photo_cond:
            photo_req["done"] = True
            photo_req["packet"] = packet
            photo_req["error"] = ""
            photo_cond.notify_all()

        src = "reuse" if reused else "render"
        print(
            f"[PHOTO] t_sim={data.time:7.3f}  cam={cam}  req_id={rid}  "
            f"src={src}  saved={'yes' if saved_path else 'no'}  "
            f"dino_det={len(dino_dets)}  dino_png={'yes' if dino_pred_copy else 'no'}"
        )
    except Exception as e:
        with photo_cond:
            photo_req["done"] = True
            photo_req["packet"] = None
            photo_req["error"] = str(e)
            photo_cond.notify_all()
        print(f"[PHOTO_ERROR] t_sim={data.time:7.3f}  req_id={rid}  err={e}")


with mujoco.viewer.launch_passive(model, data) as viewer:
    if hasattr(viewer, "opt") and hasattr(viewer.opt, "geomgroup"):
        try:
            viewer.opt.geomgroup[3] = 1
        except Exception:
            pass
    if hasattr(viewer, "opt") and hasattr(viewer.opt, "label"):
        try:
            viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE
        except Exception:
            try:
                viewer.opt.label = int(getattr(mujoco.mjtLabel, "mjLABEL_SITE"))
            except Exception:
                pass

    start_wall = time.perf_counter()
    start_sim = float(data.time)
    next_print_wall = 0.0
    last_u_f = 0.0
    last_u_t = 0.0
    rho_i_acc = 0.0
    rho_i_cap = 0.8
    align_turning = False
    last_region_name = None

    while viewer.is_running():
        wall_elapsed = time.perf_counter() - start_wall
        target_sim = start_sim + wall_elapsed * realtime_rate

        while data.time < target_sim:
            _refresh_plugin_proc()
            st = get_state()
            x, y = st["pos"][0], st["pos"][1]
            yaw = st["rpy"][2]
            current_region = _region_name_at_xy(x, y)
            if current_region != last_region_name:
                print(
                    f"[REGION] t_sim={data.time:7.3f}  "
                    f"region={current_region}  pos=({x:.3f},{y:.3f})"
                )
                last_region_name = current_region

            with cmd_lock:
                manual_until = float(cmd_state["manual_until"])
                mf = float(cmd_state["manual_fwd"])
                mt = float(cmd_state["manual_turn"])
                action = cmd_state["action"]
                dest_x = cmd_state["dest_x"]
                dest_y = cmd_state["dest_y"]
                dest_yaw = cmd_state.get("dest_yaw", None)
                path_waypoints = list(cmd_state.get("path_waypoints", []))
                path_idx = int(cmd_state.get("path_idx", 0))
                cmd_speed_lin = float(cmd_state.get("speed_lin", max_forward))
                cmd_speed_ang = float(cmd_state.get("speed_ang", max_turn))
                # 鍙湁闈?rotation 鍔ㄤ綔鎵嶅洖閫€榛樿閫熷害锛況otation 淇濇寔绾块€熷害涓?0
                if action != "rotation":
                    if abs(cmd_speed_lin) < 1e-6:
                        cmd_speed_lin = max_forward
                if abs(cmd_speed_ang) < 1e-6:
                    cmd_speed_ang = max_turn

            if action == "idle":
                # hard stop
                u_f = 0.0
                u_t = 0.0
                rho_i_acc = 0.0
                align_turning = False
            elif float(st["sim_time"]) < manual_until:
                u_f = mf
                u_t = mt
                rho_i_acc = 0.0
                align_turning = False
            elif action == "ctrl":
                # manual ctrl window expired: never fall back to stale goto target
                u_f = 0.0
                u_t = 0.0
                rho_i_acc = 0.0
                align_turning = False
                with cmd_lock:
                    if cmd_state.get("action") == "ctrl":
                        cmd_state["action"] = "idle"
                        cmd_state["dest_x"] = float(x)
                        cmd_state["dest_y"] = float(y)
                        cmd_state["dest_yaw"] = None
                        cmd_state["manual_until"] = float(data.time)
                        cmd_state["path_waypoints"] = []
                        cmd_state["path_idx"] = 0
            else:
                if action == "circle":
                    gx, gy = _circle_goal(st)
                elif action == "rotation":
                    gx, gy = x, y
                else:
                    gx, gy = float(dest_x), float(dest_y)

                dx = gx - x
                dy = gy - y
                rho = math.hypot(dx, dy)
                psi_g = math.atan2(dy, dx)
                alpha = wrap_pi(psi_g - yaw)
                vx, vy = st["linvel"][0], st["linvel"][1]
                yaw_rate = st["angvel"][2]
                vrho = (dx * vx + dy * vy) / rho if rho > 1e-6 else 0.0

                u_f = 0.0
                u_t = 0.0

                if action == "rotation":
                    rho_i_acc = 0.0
                    align_turning = False
                    if dest_yaw is not None:
                        yaw_err = wrap_pi(float(dest_yaw) - yaw)
                        if abs(yaw_err) > 0.05:
                            # PD on yaw: proportional to error, damped by current yaw rate
                            u_t = clamp(
                                k_alpha * yaw_err - k_alpha_d * yaw_rate,
                                -cmd_speed_ang,
                                cmd_speed_ang,
                            )
                            u_f = 0.0
                elif rho < goal_tol:
                    advanced = False
                    if action == "goto" and path_waypoints and (path_idx + 1) < len(path_waypoints):
                        nxt_idx = path_idx + 1
                        nx, ny = path_waypoints[nxt_idx]
                        with cmd_lock:
                            # Re-check under lock in case command changed.
                            if cmd_state.get("action") == "goto":
                                wps = list(cmd_state.get("path_waypoints", []))
                                idx_now = int(cmd_state.get("path_idx", 0))
                                if wps and (idx_now + 1) < len(wps):
                                    nx, ny = wps[idx_now + 1]
                                    cmd_state["path_idx"] = idx_now + 1
                                    cmd_state["dest_x"] = float(nx)
                                    cmd_state["dest_y"] = float(ny)
                                    advanced = True
                        if advanced:
                            print(
                                f"[A_STAR_NEXT] idx={nxt_idx + 1}/{len(path_waypoints)} "
                                f"target=({float(nx):.3f},{float(ny):.3f})"
                            )
                    if not advanced:
                        # 到达最终目标后立即刹停并锁定为 idle，防止继续漂移/绕圈
                        u_f = 0.0
                        u_t = 0.0
                        rho_i_acc = 0.0
                        align_turning = False
                        with cmd_lock:
                            cmd_state["action"] = "idle"
                            cmd_state["dest_x"] = float(x)
                            cmd_state["dest_y"] = float(y)
                            cmd_state["dest_yaw"] = None
                            cmd_state["manual_until"] = float(data.time)
                            cmd_state["path_waypoints"] = []
                            cmd_state["path_idx"] = 0
                elif rho >= goal_tol:
                    # 先原地对准目标，再直线前进（with hysteresis to avoid chatter）
                    if align_turning:
                        if abs(alpha) <= align_exit_tol:
                            align_turning = False
                    else:
                        if abs(alpha) >= align_enter_tol:
                            align_turning = True

                    if align_turning:
                        # 仅旋转，不前进
                        u_f = 0.0
                        rho_i_acc = 0.0
                        u_t = clamp(
                            k_alpha * alpha - k_alpha_d * yaw_rate,
                            -cmd_speed_ang,
                            cmd_speed_ang,
                        )
                    else:
                        # 朝目标直线前进，保持 u_t=0
                        # PID on distance + near-goal speed limiting.
                        slow_radius = 0.9
                        dt_pid = float(model.opt.timestep)
                        rho_i_acc += rho * dt_pid
                        rho_i_acc = clamp(rho_i_acc, -rho_i_cap, rho_i_cap)
                        scale = min(1.0, rho / slow_radius)
                        # Keep some minimum speed authority, but strongly slow down near target.
                        speed_cap = cmd_speed_lin * max(0.20, scale)
                        u_t = 0.0
                        g = 1.0
                        if not allow_reverse:
                            g = max(0.0, g)
                        # PID on distance: proportional + integral, damped by radial speed.
                        u_f = clamp(
                            (k_rho * rho + k_rho_i * rho_i_acc - k_rho_d * vrho) * g,
                            0.0,
                            speed_cap,
                        )
                else:
                    # 已到达且无额外姿态要求，保持静止
                    u_f = 0.0
                    u_t = 0.0
                    rho_i_acc = 0.0
                    align_turning = False

                # Obstacle avoidance disabled per request
                # obs = _min_obstacle_ahead(max_ahead=0.6, lateral_tol=0.35)
                # if obs is not None:
                #     dist, lat = obs
                #     if dist < 0.4 and u_f > 0:
                #         turn_dir = -1.0 if lat > 0 else 1.0  # obstacle on left -> steer right
                #         u_t = turn_dir * min(cmd_speed_ang, 0.6 * max_turn)
                #         u_f = min(u_f, 0.2)
                #         print(f"[AVOID] dist={dist:.2f} lat={lat:.2f} -> turn={u_t:.2f}, forward={u_f:.2f}")

            pick_override, pick_f, pick_t = _step_pick_and_place(st)
            if pick_override:
                # In-sim pick-and-place owns base motion while active.
                u_f = pick_f
                u_t = pick_t
                rho_i_acc = 0.0
                align_turning = False

            # Slew-rate limit: prevent sudden command jumps that can tip the car.
            dt_ctrl = float(model.opt.timestep)
            df_max = max(1e-6, ctrl_ramp_forward * dt_ctrl)
            dt_max = max(1e-6, ctrl_ramp_turn * dt_ctrl)
            u_f = clamp(u_f, last_u_f - df_max, last_u_f + df_max)
            u_t = clamp(u_t, last_u_t - dt_max, last_u_t + dt_max)

            data.ctrl[act_forward] = forward_sign * u_f
            data.ctrl[act_turn] = u_t
            last_u_f, last_u_t = u_f, u_t

            mujoco.mj_step(model, data)
            _maybe_take_photo()

        viewer.sync()
        _maybe_take_photo()

        wall_now = time.perf_counter() - start_wall
        if wall_now >= next_print_wall:
            st = get_state()
            x, y = st["pos"][0], st["pos"][1]
            yaw = st["rpy"][2]
            region_now = _region_name_at_xy(x, y)
            vx, vy = st["linvel"][0], st["linvel"][1]
            speed = math.hypot(vx, vy)
            with cmd_lock:
                action = cmd_state["action"]
                dest_x = cmd_state["dest_x"]
                dest_y = cmd_state["dest_y"]
            if action == "circle":
                gx, gy = _circle_goal(st)
            else:
                gx, gy = float(dest_x), float(dest_y)

            dx = gx - x
            dy = gy - y
            rho = math.hypot(dx, dy)
            psi_g = math.atan2(dy, dx)
            alpha = wrap_pi(psi_g - yaw)

            print(
                f"t_sim={data.time:7.3f}  mode={action}  region={region_now}  "
                f"p=({x: .3f},{y: .3f})  yaw={yaw: .3f}  "
                f"goal=({gx: .3f},{gy: .3f})  rho={rho: .3f}  alpha={alpha: .3f}  "
                f"speed={speed: .2f}  u=({last_u_f: .2f},{last_u_t: .2f})"
            )
            next_print_wall += print_every

            # If at goal, emit arrival log (rate limited by print_every)
            if action == "goto" and rho <= goal_tol:
                print(f"[ARRIVED] goal=({gx:.3f},{gy:.3f})  pos=({x:.3f},{y:.3f})")

        time.sleep(0.001)
