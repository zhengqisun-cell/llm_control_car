from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import re
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
STAGE_XML = BASE_DIR / "stage.xml"
OBSTACLE_XML = BASE_DIR / "obstacles_autogen.xml"
A_STAR_GRID_STEP = 0.05
A_STAR_SAFETY_MARGIN = 0.12
DISTANCE_MOVE_MODE = "open_loop"  # "open_loop" | "closed_loop"
OPEN_LOOP_MAX_CHUNK_S = 1.8


# -----------------------------------------------------------------------------
# Generic static task list storage (optional)
# -----------------------------------------------------------------------------

TASK_LIST: Dict[str, List[dict]] = {}


def list_task_names() -> List[str]:
    return sorted(TASK_LIST.keys())


def get_task(name: str) -> List[dict]:
    if name not in TASK_LIST:
        raise KeyError(f"task not found: {name}")
    return deepcopy(TASK_LIST[name])


def register_task(name: str, steps: List[dict], *, overwrite: bool = False) -> None:
    if not overwrite and name in TASK_LIST:
        raise ValueError(f"task already exists: {name}")
    TASK_LIST[name] = deepcopy(list(steps))


# -----------------------------------------------------------------------------
# Preset task builders
# -----------------------------------------------------------------------------

PRESET_TASKS = (
    "forward_x",
    "backward_x",
    "turn_left_deg",
    "turn_right_deg",
    "stop",
    "goto_xy_auto",
    "goto_region",
    "pick_demo",
    "pick_and_place",
)


def list_preset_task_names() -> List[str]:
    return list(PRESET_TASKS)


@dataclass(frozen=True)
class Rect:
    x1: float
    x2: float
    y1: float
    y2: float


def _load_floor_bounds(stage_xml: Path = STAGE_XML) -> Tuple[float, float, float, float]:
    root = ET.parse(stage_xml).getroot()
    for geom in root.findall(".//worldbody/geom"):
        if geom.get("name") == "floor" and geom.get("type") == "plane":
            sx, sy, _ = [float(v) for v in geom.get("size", "").split()]
            return -sx, sx, -sy, sy
    raise RuntimeError("cannot find floor plane in stage.xml")


def _normalize_region_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name or "").strip().lower())


def _load_region_centers(stage_xml: Path = STAGE_XML) -> Dict[str, Tuple[str, float, float, float, float]]:
    """
    Return mapping key -> (region_name, center_x, center_y), where key is normalized alias.
    Example aliases for region_living_room:
      living_room, living room, livingroom
    """
    root = ET.parse(stage_xml).getroot()
    out: Dict[str, Tuple[str, float, float, float, float]] = {}
    for geom in root.findall(".//worldbody/geom"):
        name = str(geom.get("name", "") or "")
        if not name.startswith("region_"):
            continue
        if geom.get("type") != "box":
            continue
        pos = geom.get("pos", "")
        size = geom.get("size", "")
        if not pos or not size:
            continue
        px, py, _ = [float(v) for v in pos.split()]
        sx, sy, _ = [float(v) for v in size.split()]
        short = name[len("region_") :]
        display = short.replace("_", " ")
        aliases = {name, short, display}
        for a in aliases:
            k = _normalize_region_key(a)
            if k and k not in out:
                out[k] = (short, px, py, sx, sy)
    return out


def list_region_names(stage_xml: Path = STAGE_XML) -> List[str]:
    mp = _load_region_centers(stage_xml)
    names = sorted({v[0] for v in mp.values()})
    return names


def _find_region_entry(region: str, stage_xml: Path = STAGE_XML) -> Tuple[str, float, float, float, float]:
    mp = _load_region_centers(stage_xml)
    if not mp:
        raise RuntimeError("no region_* geoms found in stage.xml")

    key = _normalize_region_key(region)
    if not key:
        raise ValueError("region name is empty")
    if key in mp:
        return mp[key]

    # Fuzzy fallback: substring match on normalized aliases.
    candidates = []
    for k, v in mp.items():
        if key in k or k in key:
            candidates.append(v)
    uniq = {(v[0], v[1], v[2]) for v in candidates}
    if len(uniq) == 1:
        return next(iter(uniq))

    available = ", ".join(list_region_names(stage_xml))
    raise KeyError(f"unknown or ambiguous region '{region}', available: {available}")


def _resolve_region_center(region: str, stage_xml: Path = STAGE_XML) -> Tuple[str, float, float]:
    short, px, py, _, _ = _find_region_entry(region, stage_xml=stage_xml)
    return short, px, py


def _resolve_region_target_point(
    region: str,
    start_x: float,
    start_y: float,
    *,
    stage_xml: Path = STAGE_XML,
    center_ratio: float = 0.6,
    min_half_extent: float = 0.20,
) -> Tuple[str, float, float]:
    """
    Choose target as the nearest point to (start_x, start_y) inside a central
    sub-region around the region center, instead of always using exact center.
    """
    short, cx, cy, sx, sy = _find_region_entry(region, stage_xml=stage_xml)
    ratio = max(0.05, min(1.0, float(center_ratio)))
    hx = max(float(min_half_extent), sx * ratio)
    hy = max(float(min_half_extent), sy * ratio)
    tx = max(cx - hx, min(cx + hx, float(start_x)))
    ty = max(cy - hy, min(cy + hy, float(start_y)))
    return short, tx, ty


def _load_obstacle_rects(
    obstacle_xml: Path = OBSTACLE_XML,
    stage_xml: Path = STAGE_XML,
) -> List[Rect]:
    rects: List[Rect] = []

    # 1) Auto-generated blocking areas.
    if obstacle_xml.exists():
        root = ET.parse(obstacle_xml).getroot()
        for geom in root.findall(".//worldbody/geom"):
            if geom.get("type") != "box":
                continue
            pos = geom.get("pos", "")
            size = geom.get("size", "")
            if not pos or not size:
                continue
            px, py, _ = [float(v) for v in pos.split()]
            sx, sy, _ = [float(v) for v in size.split()]
            rects.append(Rect(px - sx, px + sx, py - sy, py + sy))

    # 2) Collidable static stage objects (e.g., named blocks).
    if stage_xml.exists():
        root = ET.parse(stage_xml).getroot()
        for geom in root.findall(".//worldbody/geom"):
            if geom.get("type") != "box":
                continue
            name = str(geom.get("name", "") or "")
            if name == "floor" or name.startswith("region_"):
                continue
            try:
                contype = int(float(geom.get("contype", "1")))
                conaffinity = int(float(geom.get("conaffinity", "1")))
            except Exception:
                contype, conaffinity = 1, 1
            if contype == 0 or conaffinity == 0:
                continue
            pos = geom.get("pos", "")
            size = geom.get("size", "")
            if not pos or not size:
                continue
            px, py, _ = [float(v) for v in pos.split()]
            sx, sy, _ = [float(v) for v in size.split()]
            rects.append(Rect(px - sx, px + sx, py - sy, py + sy))

    return rects


def _is_blocked(x: float, y: float, rects: List[Rect], margin: float) -> bool:
    for r in rects:
        if (r.x1 - margin) <= x <= (r.x2 + margin) and (r.y1 - margin) <= y <= (r.y2 + margin):
            return True
    return False


def _snap(v: float, lo: float, hi: float, step: float) -> int:
    idx = int(round((v - lo) / step))
    max_idx = int(round((hi - lo) / step))
    if idx < 0:
        return 0
    if idx > max_idx:
        return max_idx
    return idx


def _xy_of(ix: int, iy: int, x_min: float, y_min: float, step: float) -> Tuple[float, float]:
    return x_min + ix * step, y_min + iy * step


def _nearest_free(
    ix: int,
    iy: int,
    nx: int,
    ny: int,
    x_min: float,
    y_min: float,
    step: float,
    rects: List[Rect],
    margin: float,
) -> Tuple[int, int]:
    if 0 <= ix < nx and 0 <= iy < ny:
        x, y = _xy_of(ix, iy, x_min, y_min, step)
        if not _is_blocked(x, y, rects, margin):
            return ix, iy

    q = [(ix, iy)]
    seen = {(ix, iy)}
    while q:
        cx, cy = q.pop(0)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx_i, ny_i = cx + dx, cy + dy
            if (nx_i, ny_i) in seen:
                continue
            seen.add((nx_i, ny_i))
            if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                continue
            x, y = _xy_of(nx_i, ny_i, x_min, y_min, step)
            if not _is_blocked(x, y, rects, margin):
                return nx_i, ny_i
            q.append((nx_i, ny_i))

    raise ValueError("no free cell found for start/goal")


def _reconstruct_path(
    came_from: Dict[Tuple[int, int], Tuple[int, int]],
    end_node: Tuple[int, int],
    x_min: float,
    y_min: float,
    step: float,
) -> List[Tuple[float, float]]:
    nodes = [end_node]
    while nodes[-1] in came_from:
        nodes.append(came_from[nodes[-1]])
    nodes.reverse()
    return [_xy_of(ix, iy, x_min, y_min, step) for ix, iy in nodes]


def _simplify_path(points: List[Tuple[float, float]], eps: float = 1e-9) -> List[Tuple[float, float]]:
    if len(points) <= 2:
        return points
    out = [points[0]]
    for i in range(1, len(points) - 1):
        ax, ay = out[-1]
        bx, by = points[i]
        cx, cy = points[i + 1]
        abx, aby = bx - ax, by - ay
        bcx, bcy = cx - bx, cy - by
        cross = abx * bcy - aby * bcx
        if abs(cross) <= eps:
            continue
        out.append((bx, by))
    out.append(points[-1])
    return out


def _build_open_loop_drive(distance_m: float, *, linear_speed: float) -> List[dict]:
    """
    Open-loop distance execution using ctrl command chunks.
    distance_m > 0: forward, distance_m < 0: backward.
    """
    d = abs(float(distance_m))
    if d <= 1e-9:
        return []
    v = max(0.05, abs(float(linear_speed)))
    sign = 1.0 if float(distance_m) >= 0.0 else -1.0
    total_t = d / v
    steps: List[dict] = []
    remain = total_t
    while remain > 1e-9:
        dt = min(float(OPEN_LOOP_MAX_CHUNK_S), remain)
        steps.append(
            {
                "action": "ctrl",
                "forward": sign * v,
                "turn": 0.0,
                "duration": float(dt),
            }
        )
        remain -= dt
    # Force zero command after open-loop pulses.
    steps.append({"action": "idle"})
    return steps


def plan_path_xy(
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    *,
    grid_step: float = A_STAR_GRID_STEP,
    safety_margin: float = A_STAR_SAFETY_MARGIN,
    stage_xml: Path = STAGE_XML,
    obstacle_xml: Path = OBSTACLE_XML,
) -> List[Tuple[float, float]]:
    """
    A* path planning on a grid.
    Returns path points in world frame [start, ..., goal].
    """
    if grid_step <= 0:
        raise ValueError("grid_step must be > 0")
    if safety_margin < 0:
        raise ValueError("safety_margin must be >= 0")

    x_min, x_max, y_min, y_max = _load_floor_bounds(stage_xml)
    rects = _load_obstacle_rects(obstacle_xml=obstacle_xml, stage_xml=stage_xml)

    nx = int(round((x_max - x_min) / grid_step)) + 1
    ny = int(round((y_max - y_min) / grid_step)) + 1
    if nx <= 1 or ny <= 1:
        raise RuntimeError("invalid planning grid")

    sx = _snap(float(start_xy[0]), x_min, x_max, grid_step)
    sy = _snap(float(start_xy[1]), y_min, y_max, grid_step)
    gx = _snap(float(goal_xy[0]), x_min, x_max, grid_step)
    gy = _snap(float(goal_xy[1]), y_min, y_max, grid_step)

    s = _nearest_free(sx, sy, nx, ny, x_min, y_min, grid_step, rects, safety_margin)
    g = _nearest_free(gx, gy, nx, ny, x_min, y_min, grid_step, rects, safety_margin)

    if s == g:
        return [start_xy, goal_xy]

    moves = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    )

    def h(n: Tuple[int, int]) -> float:
        return math.hypot(n[0] - g[0], n[1] - g[1])

    open_heap: List[Tuple[float, float, Tuple[int, int]]] = []
    heapq.heappush(open_heap, (h(s), 0.0, s))
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    best_g: Dict[Tuple[int, int], float] = {s: 0.0}
    visited = set()

    while open_heap:
        _, g_cost, cur = heapq.heappop(open_heap)
        if cur in visited:
            continue
        visited.add(cur)
        if cur == g:
            coarse = _reconstruct_path(came_from, cur, x_min, y_min, grid_step)
            coarse = _simplify_path(coarse)
            coarse[0] = (float(start_xy[0]), float(start_xy[1]))
            coarse[-1] = (float(goal_xy[0]), float(goal_xy[1]))
            return coarse

        for dx, dy, step_cost in moves:
            nx_i = cur[0] + dx
            ny_i = cur[1] + dy
            nxt = (nx_i, ny_i)
            if not (0 <= nx_i < nx and 0 <= ny_i < ny):
                continue

            # Prevent diagonal corner cutting:
            # when moving diagonally, both adjacent orthogonal cells must be free.
            if dx != 0 and dy != 0:
                side1 = (cur[0] + dx, cur[1])
                side2 = (cur[0], cur[1] + dy)
                if not (0 <= side1[0] < nx and 0 <= side1[1] < ny):
                    continue
                if not (0 <= side2[0] < nx and 0 <= side2[1] < ny):
                    continue
                s1x, s1y = _xy_of(side1[0], side1[1], x_min, y_min, grid_step)
                s2x, s2y = _xy_of(side2[0], side2[1], x_min, y_min, grid_step)
                if _is_blocked(s1x, s1y, rects, safety_margin) or _is_blocked(
                    s2x, s2y, rects, safety_margin
                ):
                    continue

            wx, wy = _xy_of(nx_i, ny_i, x_min, y_min, grid_step)
            if _is_blocked(wx, wy, rects, safety_margin):
                continue

            new_cost = g_cost + step_cost
            if new_cost >= best_g.get(nxt, float("inf")):
                continue
            best_g[nxt] = new_cost
            came_from[nxt] = cur
            heapq.heappush(open_heap, (new_cost + h(nxt), new_cost, nxt))

    raise ValueError("path planning failed: no feasible path")


def build_forward_x(distance_m: float, *, linear_speed: float = 0.6, angular_speed: float = 1.0) -> List[dict]:
    d = abs(float(distance_m))
    if DISTANCE_MOVE_MODE == "open_loop":
        return _build_open_loop_drive(d, linear_speed=linear_speed)
    return [
        {
            "action": "goto",
            "target_position": {"frame": "body", "x": d, "y": 0.0},
            "target_speed": {"linear": abs(float(linear_speed)), "angular": abs(float(angular_speed))},
            "trajectory_shape": "line",
        }
    ]


def build_turn_left_deg(angle_deg: float, *, angular_speed: float = 1.0) -> List[dict]:
    rad = math.radians(abs(float(angle_deg)))
    return [
        {
            "action": "rotation",
            "target_position": {"frame": "body", "x": 0.0, "y": 0.0},
            "target_pose": {"frame": "body", "yaw_rad": rad},
            "target_speed": {"linear": 0.0, "angular": abs(float(angular_speed))},
        }
    ]


def build_turn_right_deg(angle_deg: float, *, angular_speed: float = 1.0) -> List[dict]:
    rad = math.radians(abs(float(angle_deg)))
    return [
        {
            "action": "rotation",
            "target_position": {"frame": "body", "x": 0.0, "y": 0.0},
            "target_pose": {"frame": "body", "yaw_rad": -rad},
            "target_speed": {"linear": 0.0, "angular": abs(float(angular_speed))},
        }
    ]


def build_stop() -> List[dict]:
    return [{"action": "idle"}]


def build_pick_demo() -> List[dict]:
    """
    Launch pickup demo plugin from car_control.
    """
    return [{"action": "plugin", "plugin": "arm_pick_demo", "op": "start"}]


def build_pick_and_place(*, object_name: str, region: str) -> List[dict]:
    """
    Launch pick-and-place plugin with custom object/region params.
    """
    obj = str(object_name or "").strip()
    reg = str(region or "").strip()
    if not obj:
        raise ValueError("object_name is empty")
    if not reg:
        raise ValueError("region is empty")
    return [
        {
            "action": "plugin",
            "plugin": "pick_and_place",
            "op": "start",
            "params": {"object": obj, "region": reg},
        }
    ]


def build_backward_x(distance_m: float, *, linear_speed: float = 0.6, angular_speed: float = 1.0) -> List[dict]:
    """
    Backward x meters while keeping final heading:
    turn 180 deg -> forward x -> turn back 180 deg.
    """
    d = abs(float(distance_m))
    if DISTANCE_MOVE_MODE == "open_loop":
        return _build_open_loop_drive(-d, linear_speed=linear_speed)
    steps: List[dict] = []
    steps.extend(build_turn_left_deg(180.0, angular_speed=angular_speed))
    steps.extend(build_forward_x(d, linear_speed=linear_speed, angular_speed=angular_speed))
    steps.extend(build_turn_right_deg(180.0, angular_speed=angular_speed))
    return steps


def build_goto_xy_auto(
    x: float,
    y: float,
    *,
    start_x: float,
    start_y: float,
    grid_step: float = A_STAR_GRID_STEP,
    safety_margin: float = A_STAR_SAFETY_MARGIN,
    linear_speed: float = 0.6,
    angular_speed: float = 1.0,
) -> List[dict]:
    """
    Plan a path to (x, y), then emit goto waypoints.
    """
    path = plan_path_xy(
        (float(start_x), float(start_y)),
        (float(x), float(y)),
        grid_step=grid_step,
        safety_margin=safety_margin,
    )
    steps: List[dict] = []
    for px, py in path[1:]:
        steps.append(
            {
                "action": "goto",
                "dest_x": float(px),
                "dest_y": float(py),
                "target_speed": {
                    "linear": abs(float(linear_speed)),
                    "angular": abs(float(angular_speed)),
                },
                "trajectory_shape": "line",
            }
        )
    return steps


def build_goto_region(
    region: str,
    *,
    start_x: float,
    start_y: float,
    grid_step: float = A_STAR_GRID_STEP,
    safety_margin: float = A_STAR_SAFETY_MARGIN,
    linear_speed: float = 1.6,
    angular_speed: float = 1.0,
    stage_xml: Path = STAGE_XML,
) -> List[dict]:
    """
    Go to a nearest point around named region center (not fixed center point),
    then auto-plan path.
    """
    _, gx, gy = _resolve_region_target_point(
        region,
        start_x=float(start_x),
        start_y=float(start_y),
        stage_xml=stage_xml,
    )
    return build_goto_xy_auto(
        gx,
        gy,
        start_x=start_x,
        start_y=start_y,
        grid_step=grid_step,
        safety_margin=safety_margin,
        linear_speed=linear_speed,
        angular_speed=angular_speed,
    )


def build_preset_task(name: str, **kwargs) -> List[dict]:
    """
    Unified entry for preset tasks.
    """
    key = str(name).strip().lower()
    if key == "forward_x":
        return build_forward_x(kwargs["x"], linear_speed=kwargs.get("linear_speed", 0.6))
    if key == "backward_x":
        return build_backward_x(
            kwargs["x"],
            linear_speed=kwargs.get("linear_speed", 0.6),
            angular_speed=kwargs.get("angular_speed", 1.0),
        )
    if key == "turn_left_deg":
        return build_turn_left_deg(kwargs["x"], angular_speed=kwargs.get("angular_speed", 1.0))
    if key == "turn_right_deg":
        return build_turn_right_deg(kwargs["x"], angular_speed=kwargs.get("angular_speed", 1.0))
    if key == "stop":
        return build_stop()
    if key == "goto_xy_auto":
        return build_goto_xy_auto(
            kwargs["x"],
            kwargs["y"],
            start_x=kwargs["start_x"],
            start_y=kwargs["start_y"],
            grid_step=kwargs.get("grid_step", A_STAR_GRID_STEP),
            safety_margin=kwargs.get("safety_margin", A_STAR_SAFETY_MARGIN),
            linear_speed=kwargs.get("linear_speed", 0.6),
            angular_speed=kwargs.get("angular_speed", 1.0),
        )
    if key == "goto_region":
        return build_goto_region(
            kwargs["region"],
            start_x=kwargs["start_x"],
            start_y=kwargs["start_y"],
            grid_step=kwargs.get("grid_step", A_STAR_GRID_STEP),
            safety_margin=kwargs.get("safety_margin", A_STAR_SAFETY_MARGIN),
            linear_speed=kwargs.get("linear_speed", 0.6),
            angular_speed=kwargs.get("angular_speed", 1.0),
            stage_xml=kwargs.get("stage_xml", STAGE_XML),
        )
    if key == "pick_demo":
        return build_pick_demo()
    if key == "pick_and_place":
        return build_pick_and_place(
            object_name=kwargs["object_name"],
            region=kwargs["region"],
        )
    raise KeyError(f"unsupported preset task: {name}")
