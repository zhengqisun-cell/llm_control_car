# voice_bridge.py
import json
import socket
import time
import math
import re
from pathlib import Path
import sys

import llm_control as llm

SIM_DIR = Path(__file__).resolve().parents[1] / "01_sim_control"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))
try:
    import Task_list as preset_task_list
except Exception:
    preset_task_list = None

HOST = "127.0.0.1"
POSE_PORT = 5005
CMD_PORT = 5006


def _pose_compact(pose_obj: dict) -> str:
    if not isinstance(pose_obj, dict):
        return "pose=NA"
    pos = pose_obj.get("pos", [0.0, 0.0, 0.0])
    rpy = pose_obj.get("rpy", [0.0, 0.0, 0.0])
    try:
        x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    except Exception:
        x, y, z = 0.0, 0.0, 0.0
    try:
        yaw = float(rpy[2])
    except Exception:
        yaw = 0.0
    return f"pos=({x:.3f},{y:.3f},{z:.3f}) yaw={yaw:.3f}"


def recv_one_line(host, port, timeout=2.0):
    with socket.create_connection((host, port), timeout=timeout) as s:
        f = s.makefile("r", encoding="utf-8", newline="\n")
        return f.readline().strip()


def send_one_line(host, port, obj, timeout=2.0):
    payload = json.dumps(obj, separators=(",", ":")) + "\n"
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(payload.encode("utf-8"))
        f = s.makefile("r", encoding="utf-8", newline="\n")
        return f.readline().strip()


def fetch_pose():
    line = recv_one_line(HOST, POSE_PORT, timeout=1.0)
    return json.loads(line) if line else {}


def request_photo(
    detect_prompt: str = "",
    capture_only: bool = False,
    reuse_last: bool = False,
):
    payload = {"action": "photo", "camera": "front_cam"}
    p = str(detect_prompt or "").strip()
    if p:
        payload["detect_prompt"] = p
    if capture_only:
        payload["capture_only"] = True
    if reuse_last:
        payload["reuse_last"] = True
    print(f"[PHOTO_REQ] {json.dumps(payload, ensure_ascii=False)}")
    ack = send_one_line(HOST, CMD_PORT, payload, timeout=12.0)
    obj = json.loads(ack) if ack else {}
    if isinstance(obj, dict):
        st = {}
        pkt = obj.get("packet", {}) if isinstance(obj.get("packet", {}), dict) else {}
        if isinstance(pkt, dict):
            st = pkt.get("state", {}) if isinstance(pkt.get("state", {}), dict) else {}
            det_n = len(pkt.get("dino_detections", []) or [])
            obj_n = len(pkt.get("objects", []) or [])
        else:
            det_n = 0
            obj_n = 0
        print(
            f"[PHOTO_ACK] status={obj.get('status')} req_id={obj.get('req_id')} "
            f"{_pose_compact(st)} objects={obj_n} dino={det_n}"
        )
    else:
        print(f"[PHOTO_ACK] raw={ack}")
    if obj.get("status") != "ok":
        return None, obj
    return obj.get("packet", None), obj


def resolve_detection_prompt(user_text: str):
    explicit = llm.build_detection_prompt(user_text)
    if explicit:
        return explicit, False

    seed_packet, raw = request_photo(capture_only=True)
    if seed_packet is None:
        print(f"[PHOTO_SEED_ERR] {raw}")
        return llm.ALL_ELEMENTS_PROMPT, False

    prompt = llm.build_detection_prompt_from_image(seed_packet, user_text=user_text)
    return (prompt if prompt else llm.ALL_ELEMENTS_PROMPT), True


def send_step(step):
    ack = send_one_line(HOST, CMD_PORT, step, timeout=3.0)
    try:
        return json.loads(ack)
    except Exception:
        return {"raw": ack}


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _pose_xy_yaw(pose_obj: dict):
    pos = pose_obj.get("pos", [0.0, 0.0, 0.0]) if isinstance(pose_obj, dict) else [0.0, 0.0, 0.0]
    rpy = pose_obj.get("rpy", [0.0, 0.0, 0.0]) if isinstance(pose_obj, dict) else [0.0, 0.0, 0.0]
    try:
        x = float(pos[0])
    except Exception:
        x = 0.0
    try:
        y = float(pos[1])
    except Exception:
        y = 0.0
    try:
        yaw = float(rpy[2])
    except Exception:
        yaw = 0.0
    return x, y, yaw


def _resolve_step_target(step: dict, pose_before: dict):
    """
    Resolve world-frame target for waiting logic.
    Returns:
      ("goto", (gx, gy), linear_speed) | ("rotation", yaw, angular_speed) | ("ctrl", duration_s) | None
    """
    if not isinstance(step, dict):
        return None
    action = str(step.get("action", "")).strip()
    tp = step.get("target_position", {}) if isinstance(step.get("target_position", {}), dict) else {}
    pose = step.get("target_pose", {}) if isinstance(step.get("target_pose", {}), dict) else {}
    spd = step.get("target_speed", {}) if isinstance(step.get("target_speed", {}), dict) else {}

    x0, y0, yaw0 = _pose_xy_yaw(pose_before)

    if action == "goto":
        frame = str(tp.get("frame", "world")).strip().lower()
        tx = float(tp.get("x", step.get("dest_x", 0.0)))
        ty = float(tp.get("y", step.get("dest_y", 0.0)))
        if frame == "body":
            gx = x0 + tx * math.cos(yaw0) - ty * math.sin(yaw0)
            gy = y0 + tx * math.sin(yaw0) + ty * math.cos(yaw0)
        else:
            gx, gy = tx, ty
        try:
            v = abs(float(spd.get("linear", 0.3)))
        except Exception:
            v = 0.3
        return ("goto", (gx, gy), max(0.05, v))

    if action == "rotation":
        frame = str(pose.get("frame", "body")).strip().lower()
        yaw_rel = float(pose.get("yaw_rad", 0.0))
        target = wrap_pi(yaw0 + yaw_rel) if frame == "body" else wrap_pi(yaw_rel)
        try:
            w = abs(float(spd.get("angular", 1.0)))
        except Exception:
            w = 1.0
        return ("rotation", target, max(0.1, w))

    if action == "ctrl":
        try:
            dur = float(step.get("duration", 0.2))
        except Exception:
            dur = 0.2
        return ("ctrl", max(0.0, min(2.0, dur)))

    return None


def _wait_step_done(step_target, timeout_s: float) -> bool:
    if step_target is None:
        return True
    goto_tol_m = 0.2
    rot_tol_rad = 0.10
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        kind = step_target[0]
        if kind == "ctrl":
            dur = float(step_target[1])
            if time.time() - t0 >= dur:
                return True
            time.sleep(0.02)
            continue
        pose = fetch_pose()
        x, y, yaw = _pose_xy_yaw(pose)
        if kind == "goto":
            gx, gy = step_target[1]
            if math.hypot(x - gx, y - gy) <= goto_tol_m:
                return True
        elif kind == "rotation":
            tyaw = float(step_target[1])
            if abs(wrap_pi(tyaw - yaw)) <= rot_tol_rad:
                return True
        time.sleep(0.05)
    return False


def _preset_timeout_s(step_target, pose_before: dict) -> float:
    if step_target is None:
        return 2.0
    x0, y0, yaw0 = _pose_xy_yaw(pose_before)
    kind = step_target[0]
    if kind == "goto":
        gx, gy = step_target[1]
        v = float(step_target[2])
        dist = math.hypot(gx - x0, gy - y0)
        return max(5.0, min(60.0, dist / max(v, 0.05) + 6.0))
    if kind == "rotation":
        tyaw = float(step_target[1])
        w = float(step_target[2])
        ang = abs(wrap_pi(tyaw - yaw0))
        return max(3.0, min(30.0, ang / max(w, 0.1) + 3.5))
    if kind == "ctrl":
        dur = float(step_target[1])
        return max(1.0, min(8.0, dur + 0.8))
    return 5.0


def _build_steps_from_preset_route(route_obj: dict, pose_now: dict):
    if preset_task_list is None:
        raise RuntimeError("Task_list import failed")
    if not isinstance(route_obj, dict):
        raise ValueError("bad preset route")
    task_name = str(route_obj.get("task_name", "")).strip()
    params = route_obj.get("params", {}) if isinstance(route_obj.get("params", {}), dict) else {}
    x = float(params.get("x", 0.0))
    y = float(params.get("y", 0.0))
    region = str(params.get("region", "") or "").strip()
    object_name = str(params.get("object", "") or "").strip()

    if task_name == "stop":
        return task_name, {}, preset_task_list.build_preset_task(task_name)
    if task_name in ("forward_x", "backward_x", "turn_left_deg", "turn_right_deg"):
        return task_name, {"x": x}, preset_task_list.build_preset_task(task_name, x=x)
    if task_name == "goto_region":
        px, py, _ = _pose_xy_yaw(pose_now)
        kwargs = {"region": region, "start_x": px, "start_y": py}
        return task_name, kwargs, preset_task_list.build_preset_task(task_name, **kwargs)
    if task_name == "goto_xy_auto":
        px, py, _ = _pose_xy_yaw(pose_now)
        kwargs = {"x": x, "y": y, "start_x": px, "start_y": py}
        return task_name, kwargs, preset_task_list.build_preset_task(task_name, **kwargs)
    if task_name == "pick_demo":
        return task_name, {}, preset_task_list.build_preset_task(task_name)
    if task_name == "pick_and_place":
        kwargs = {
            "object_name": object_name or "apple",
            "region": region or "fridge",
        }
        return task_name, kwargs, preset_task_list.build_preset_task(task_name, **kwargs)
    raise ValueError(f"unsupported preset task: {task_name}")


def execute_preset_route(route_obj: dict, pose_now: dict) -> bool:
    task_name, kwargs, steps = _build_steps_from_preset_route(route_obj, pose_now)
    print(f"[PRESET_MATCH] task={task_name} params={json.dumps(kwargs, ensure_ascii=False)} steps={len(steps)}")
    for idx, step in enumerate(steps, start=1):
        ok = False
        max_attempts = 2
        for attempt in range(1, max_attempts + 1):
            pose_before = fetch_pose()
            step_target = _resolve_step_target(step, pose_before)
            ack = send_step(step)
            print(
                f"[PRESET_SEND] {idx}/{len(steps)} attempt={attempt}/{max_attempts} "
                f"{json.dumps(step, ensure_ascii=False)} Ack:{ack}"
            )
            timeout_s = _preset_timeout_s(step_target, pose_before)
            ok = _wait_step_done(step_target, timeout_s=timeout_s)
            print(
                f"[PRESET_WAIT] {idx}/{len(steps)} attempt={attempt}/{max_attempts} "
                f"done={ok} timeout_s={timeout_s:.1f}"
            )
            if ok:
                break
            if attempt < max_attempts:
                print(f"[PRESET_RETRY] {idx}/{len(steps)} retrying same step once")
                time.sleep(0.05)
        if not ok:
            send_step({"action": "idle"})
            print("[PRESET_ABORT] step timeout after retry, forced idle")
            return False
    return True


def _norm_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", " ", s)
    return " ".join(s.split())


COLOR_TERMS = {
    "yellow": ["yellow", "gold", "amber", "黄色", "黄", "金色"],
    "red": ["red", "crimson", "scarlet", "红色", "红"],
    "green": ["green", "绿色", "绿"],
    "blue": ["blue", "azure", "cyan", "蓝色", "蓝"],
    "white": ["white", "白色", "白"],
    "magenta": ["magenta", "purple", "violet", "pink", "紫色", "紫", "粉色", "粉红"],
    "black": ["black", "黑色", "黑"],
}

TYPE_TERMS = {
    "cube": ["cube", "block", "box", "方块", "立方体", "方体", "块"],
    "object": ["object", "thing", "item", "target", "物体", "东西", "目标"],
    "obstacle": ["obstacle", "障碍", "障碍物"],
    "person": ["person", "human", "people", "行人", "人"],
}


def _has_term(norm_text: str, term: str) -> bool:
    t = _norm_text(term)
    if not t:
        return False
    padded = f" {norm_text} "
    if re.fullmatch(r"[0-9a-z]+", t):
        return f" {t} " in padded
    return t in norm_text


def _extract_semantic_tags(text: str):
    n = _norm_text(text)
    if not n:
        return set()
    tags = set()
    for c, terms in COLOR_TERMS.items():
        if any(_has_term(n, t) for t in terms):
            tags.add(f"color:{c}")
    for k, terms in TYPE_TERMS.items():
        if any(_has_term(n, t) for t in terms):
            tags.add(f"type:{k}")
    return tags


def _is_generic_target_name(target_name: str) -> bool:
    tags = _extract_semantic_tags(target_name)
    has_color = any(t.startswith("color:") for t in tags)
    types = {t for t in tags if t.startswith("type:")}
    if has_color:
        return False
    if not types:
        return True
    return types == {"type:object"}


def _name_match_score(det_name: str, target_name: str) -> float:
    dn = _norm_text(det_name)
    tn = _norm_text(target_name)
    if not dn or not tn:
        return 0.0
    if dn == tn:
        return 1.0
    if tn in dn or dn in tn:
        return 0.92
    ds = set(dn.split())
    ts = set(tn.split())
    base = 0.0
    if ds and ts:
        inter = len(ds & ts)
        union = len(ds | ts)
        base = (inter / union) if union > 0 else 0.0

    det_tags = _extract_semantic_tags(dn)
    tgt_tags = _extract_semantic_tags(tn)
    shared = det_tags & tgt_tags

    score = base
    if shared:
        score = max(score, 0.80)
    if any(t.startswith("color:") for t in shared):
        score = max(score, 0.93)
    if any(t.startswith("type:") for t in shared):
        score = max(score, 0.74)

    if "type:object" in tgt_tags and any(t.startswith("type:") for t in det_tags):
        score = max(score, 0.36)

    return score


def _pick_detection_for_target(detections, target_name: str):
    best = None
    best_s = -1.0
    for det in detections or []:
        if not isinstance(det, dict):
            continue
        name = str(det.get("name", "")).strip()
        ms = _name_match_score(name, target_name)
        if ms <= 0.05:
            continue
        conf = det.get("score", None)
        try:
            conf = float(conf) if conf is not None else 0.0
        except Exception:
            conf = 0.0
        dist = det.get("dist_m", None)
        try:
            dist = float(dist) if dist is not None else None
        except Exception:
            dist = None
        prox = (1.0 / (1.0 + dist)) if (dist is not None and dist > 0) else 0.0

        s = ms * 2.2 + 0.20 * conf + 0.10 * prox
        if s > best_s:
            best_s = s
            best = det

    if best is None and _is_generic_target_name(target_name):
        for det in detections or []:
            if not isinstance(det, dict):
                continue
            conf = det.get("score", None)
            try:
                conf = float(conf) if conf is not None else 0.0
            except Exception:
                conf = 0.0
            dist = det.get("dist_m", None)
            try:
                dist = float(dist) if dist is not None else None
            except Exception:
                dist = None
            prox = (1.0 / (1.0 + dist)) if (dist is not None and dist > 0) else 0.0
            s = 0.7 * conf + 0.3 * prox
            if s > best_s:
                best_s = s
                best = det

    return best


def _yaw_rel_from_detection(det: dict, cam: dict) -> float:
    w = int(cam.get("width", 0) or 0)
    h = int(cam.get("height", 0) or 0)
    fovy = float(cam.get("fovy", 0.0) or 0.0)  # radians
    if w <= 0 or h <= 0 or fovy <= 0:
        return 0.0

    cu = None
    center = det.get("center_uv", None)
    if isinstance(center, (list, tuple)) and len(center) >= 1:
        try:
            cu = float(center[0])
        except Exception:
            cu = None
    if cu is None:
        box = det.get("box_xyxy", None)
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                x0, _, x1, _ = [float(v) for v in box]
                cu = 0.5 * (x0 + x1)
            except Exception:
                cu = None
    if cu is None:
        return 0.0

    hfov = 2.0 * math.atan(math.tan(fovy / 2.0) * (float(w) / float(h)))
    x_norm = (cu - 0.5 * w) / (0.5 * w)  # right side positive
    yaw_rel = -x_norm * (hfov * 0.5)  # right side -> clockwise(negative yaw)
    return max(-1.2, min(1.2, yaw_rel))


def try_object_nav_with_dino(user_text: str, packet: dict) -> bool:
    req = llm.parse_object_nav_request(user_text)
    if not req.get("enabled", False):
        return False

    target_name = str(req.get("target_object", "") or "").strip()
    near_m = float(req.get("near_m", 0.8))
    dino = packet.get("dino_detections", []) or []
    cam = packet.get("camera", {}) or {}
    if not dino:
        print(f"Reply: I cannot find detections for '{target_name}' in current view.")
        return True

    det = _pick_detection_for_target(dino, target_name)
    if det is None:
        names = sorted({str(d.get("name", "")).strip() for d in dino if isinstance(d, dict)})
        print(f"Reply: Target '{target_name}' not found. Current detections: {names}")
        return True
    box_dbg = det.get("box_xyxy", None)
    cen_dbg = det.get("center_uv", None)
    print(
        f"[OBJ_DET] target_req={target_name} matched={det.get('name')} "
        f"score={det.get('score')} box_xyxy={box_dbg} center_uv={cen_dbg} dist_m={det.get('dist_m')}"
    )

    yaw_rel = _yaw_rel_from_detection(det, cam)
    dist = det.get("dist_m", None)
    try:
        dist = float(dist) if dist is not None else None
    except Exception:
        dist = None
    if dist is None or dist <= 0:
        dist = 1.2
    forward = max(0.0, min(3.0, dist - near_m))

    if abs(yaw_rel) > 0.04:
        pose = fetch_pose()
        yaw0 = get_yaw_from_pose(pose)
        target_yaw = wrap_pi(yaw0 + yaw_rel)
        rotate_to_yaw(target_yaw=target_yaw)
        send_step({"action": "idle"})
        time.sleep(0.05)

    if forward > 0.05:
        lin = max(0.12, min(0.35, forward * 0.7))
        cmd = {
            "action": "goto",
            "target_position": {"x": float(forward), "y": 0.0, "frame": "body"},
            "target_pose": {"yaw_rad": 0.0, "frame": "body"},
            "trajectory_shape": "line",
            "target_speed": {"linear": lin, "angular": 1.0},
        }
        ack = send_step(cmd)
        name = str(det.get("name", "")).strip() or target_name
        print(
            f"[OBJ_NAV] target={name} yaw_rel={yaw_rel:.3f}rad dist={dist:.2f}m "
            f"near={near_m:.2f}m forward={forward:.2f}m Ack:{ack}"
        )
        print(f"Reply: Approaching {name}, stopping about {near_m:.1f} meters away.")
    else:
        name = str(det.get("name", "")).strip() or target_name
        send_step({"action": "idle"})
        print(f"[OBJ_NAV] target={name} already_near dist={dist:.2f}m near={near_m:.2f}m")
        print(f"Reply: I am already near {name}.")
    return True


def get_yaw_from_pose(pose_obj: dict) -> float:
    rpy = pose_obj.get("rpy", [0.0, 0.0, 0.0])
    try:
        return float(rpy[2])
    except Exception:
        return 0.0


def is_surroundings_query(text: str) -> bool:
    if not text:
        return False
    t = text.strip().lower()
    keys = [
        "周围有什么", "附近有什么", "看看周围", "看看四周", "环顾", "环视", "周围情况", "四周有什么", "周围是啥", "看看周围有什么",
        "what's around", "what is around", "look around", "surroundings", "surround the car", "around the car",
        "scan around", "360 scan", "full circle", "look 360", "scan the surroundings"
    ]
    return any(k in t for k in keys)


def is_ch_or_en(text: str) -> bool:
    """
    仅允许中文/英文（含数字标点）。检测到其他字符时返回 False。
    """
    if not text:
        return False
    # 允许：中日韩统一表意文字、拉丁字母、数字、常见标点/空白
    pattern = r"[ \t\r\nA-Za-z0-9\u4e00-\u9fff，。！？；：“”‘’、,.!?;:'\"()\[\]\-_/+*=<>%@#\$&]*"
    return re.fullmatch(pattern, text) is not None

def parse_rotate_degrees_cmd(text: str):
    """
    解析“向右旋转30度/右转30度/左转30度/向左旋转45度/右转三十度”等，
    返回 (direction, degrees)，direction ∈ {"cw","ccw"}
    """
    if not text:
        return None
    t = (
        text.strip()
        .lower()
        .replace("°", "度")
        .replace("。", "")
        .replace("，", "")
        .replace(",", "")
    )

    # 方向
    direction = None
    if ("右" in t or "往右" in t or "向右" in t) and (("转" in t) or ("旋转" in t) or ("转动" in t)):
        direction = "cw"
    if ("左" in t or "往左" in t or "向左" in t) and (("转" in t) or ("旋转" in t) or ("转动" in t) or ("转弯" in t)):
        direction = "ccw"
    if direction is None:
        return None

    # 提取角度（优先阿拉伯数字，度字可选）
    m = re.search(r"(\d+(?:\.\d+)?)\s*度?", t)
    if m:
        deg = float(m.group(1))
        if deg <= 0:
            return None
        return direction, deg

    # 简单中文数字（覆盖十/二/三/四/五/六/七/八/九/零/两）
    cn_map = {"零": 0, "0": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if "十" in t:
        parts = t.split("十", 1)
        tens = cn_map.get(parts[0][-1], 1) if parts[0] else 1  # “十”=>10
        ones = 0
        tail = parts[1]
        for ch in tail:
            if ch in cn_map:
                ones = cn_map[ch]
                break
        deg = tens * 10 + ones
        return direction, float(deg)

    # 单个中文数字（没写十三但提到度数），或者单个数字：三度
    for ch, v in cn_map.items():
        if ch in t:
            return direction, float(v)

    return None


def parse_rotate_degrees_cmd_fuzzy(text: str):
    """
    宽松解析：只要句子里同时出现 左/右 和 “转/旋转”，并带有数字（阿拉伯或中文），就返回方向和角度。
    """
    if not text:
        return None
    t = (
        text.strip()
        .lower()
        .replace("°", "度")
        .replace("。", "")
        .replace("，", "")
        .replace(",", "")
        .replace("“", "")
        .replace("”", "")
        .replace("\"", "")
        .replace("'", "")
    )
    has_left = "左" in t or "向左" in t or "往左" in t
    has_right = "右" in t or "向右" in t or "往右" in t
    if not (has_left or has_right):
        return None
    if ("转" not in t) and ("旋转" not in t) and ("转动" not in t):
        return None

    # 先阿拉伯数字
    m = re.search(r"(\\d+(?:\\.\\d+)?)\\s*度?", t)
    if m:
        deg = float(m.group(1))
        if deg > 0:
            return ("ccw" if has_left else "cw"), deg

    # 再中文数字（粗略：匹配“零一二两三四五六七八九十百千〇”）
    cn_num_pat = r"([零〇一二两三四五六七八九十百千]+)度?"
    m = re.search(cn_num_pat, t)
    if m:
        s = m.group(1)
        # 简单转成数字：只处理到百，足够三十/四十五这种
        cn_map = {"零":0,"〇":0,"一":1,"二":2,"两":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9,"十":10,"百":100}
        total = 0
        last = 0
        for ch in s:
            v = cn_map.get(ch, None)
            if v is None:
                continue
            if v in (10,100):
                total = (total or 1) * v
            else:
                last = v
        if total == 0:
            total = last
        else:
            total += last
        if total > 0:
            return ("ccw" if has_left else "cw"), float(total)
    return None


def rotate_to_yaw(
    target_yaw: float,
    yaw_tol: float = 0.06,
    max_iters: int = 200,
    step_dur: float = 0.12,
    turn_mag: float = 0.30,
    kp: float = 0.9,
    settle_s: float = 0.08,
):
    """
    闭环原地转向到 target_yaw（世界 yaw），通过 PoseServer 读 yaw，使用 ctrl(turn) 旋转。
    yaw_tol: 允许误差（弧度），0.08rad≈4.6°
    """
    for _ in range(max_iters):
        pose = fetch_pose()
        yaw = get_yaw_from_pose(pose)
        err = wrap_pi(target_yaw - yaw)
        if abs(err) <= yaw_tol:
            break
        # yaw_dot 与 turn 同号（观测 turn>0 使 yaw 增大）
        trn_raw = kp * err
        # 在小误差区降低幅度，避免过冲
        if abs(err) < 0.20:
            trn_raw *= 0.5
        trn = max(-turn_mag, min(turn_mag, trn_raw))
        ack = send_step({"action": "ctrl", "forward": 0.0, "turn": trn, "duration": step_dur})
        print(
            f"[ROTATE_SEND] yaw={yaw:.3f} target={target_yaw:.3f} err={err:.3f} "
            f"turn={trn:.2f} dur={step_dur:.2f} Ack:{ack}"
        )
        time.sleep(0.01)
    time.sleep(settle_s)


def rotate_by_degrees(direction: str, deg: float):
    """
    根据 yaw 闭环旋转指定角度
    direction: "cw"(右转) 或 "ccw"(左转)
    deg: 角度（度）
    """
    pose = fetch_pose()
    yaw0 = get_yaw_from_pose(pose)
    rad = float(deg) * math.pi / 180.0
    # turn>0 观测使 yaw 增大（朝正方向）；左转需减 yaw，右转需加 yaw
    sgn = 1.0 if direction == "cw" else -1.0
    target = wrap_pi(yaw0 + sgn * rad)
    rotate_to_yaw(target_yaw=target)


def scan_360(n_photos: int = 8, detect_prompt: str = "", first_packet=None):
    """
    原地 360° 环视：每 360/n_photos 停一次拍照。
    返回 scans: List[{"index","angle_deg","yaw","packet"}]
    """
    pose0 = fetch_pose()
    yaw0 = get_yaw_from_pose(pose0)
    # 确保先停住再开始扫描
    send_step({"action": "idle"})
    time.sleep(0.05)

    scans = []
    step = 2.0 * math.pi / float(n_photos)
    start_idx = 0

    if isinstance(first_packet, dict):
        st = first_packet.get("state", {})
        yaw_now = get_yaw_from_pose(st)
        scans.append(
            {
                "index": 0,
                "angle_deg": 0.0,
                "yaw": float(yaw_now),
                "packet": first_packet,
            }
        )
        start_idx = 1
        send_step({"action": "idle"})
        time.sleep(0.02)

    for i in range(start_idx, n_photos):
        target = wrap_pi(yaw0 + i * step)
        rotate_to_yaw(target_yaw=target)

        packet, raw = request_photo(detect_prompt=detect_prompt)
        if packet is None:
            scans.append(
                {
                    "index": i,
                    "angle_deg": float(i * 360.0 / n_photos),
                    "yaw": float(target),
                    "packet": None,
                    "error": raw,
                }
            )
            continue

        st = packet.get("state", {})
        yaw_now = get_yaw_from_pose(st)
        scans.append(
            {
                "index": i,
                "angle_deg": float(i * 360.0 / n_photos),
                "yaw": float(yaw_now),
                "packet": packet,
            }
        )
        # 每张后小停并清零速度，防止惯性漂移
        send_step({"action": "idle"})
        time.sleep(0.05)
    # 转完一圈后回到初始朝向，避免停在扫描末姿态
    rotate_to_yaw(target_yaw=yaw0)
    send_step({"action": "idle"})
    return scans


def main():
    print("Bridge ready. Ctrl+C to exit.")
    while True:
        text = llm.listen_text()
        if not text:
            continue
        if not is_ch_or_en(text):
            print(f'[WARN] 非中英文输入被忽略: "{text}"')
            continue
        print(f'[USER_INPUT] "{text}"')
        pose_now = fetch_pose()
        print(f"[POSE_NOW] {_pose_compact(pose_now)}")

        preset_route = llm.route_preset_task(text)
        preset_raw = str(preset_route.get("llm_raw_output", "") or "").strip()
        if preset_raw:
            print(f"[LLM_PRESET_RAW] {preset_raw}")
        if preset_route.get("matched", False):
            try:
                ok = execute_preset_route(preset_route, pose_now=pose_now)
                if preset_route.get("user_reply"):
                    print(preset_route["user_reply"])
                if not ok:
                    print("Reply: Preset task execution timed out and was stopped.")
                continue
            except Exception as e:
                print(f"[PRESET_ERROR] {e}")
                # fallback to generic visual planning below

        detect_prompt, has_seed_packet = resolve_detection_prompt(text)

        # 360 环视：用户问“周围有什么/看看四周/环顾一下/”等
        if is_surroundings_query(text):
            first_packet = None
            if has_seed_packet:
                first_packet, raw = request_photo(
                    detect_prompt=detect_prompt, reuse_last=True
                )
                if first_packet is None:
                    print(f"[PHOTO_REUSE_ERR] {raw}")
            scans = scan_360(
                n_photos=8, detect_prompt=detect_prompt, first_packet=first_packet
            )
            reply = llm.surroundings_report(text, scans)
            if reply:
                print(reply)
            continue

        # 默认：单张照片 + LLM 规划（仅传递目标位置/姿态/轨迹形态/速度）
        if has_seed_packet:
            packet, raw = request_photo(detect_prompt=detect_prompt, reuse_last=True)
        else:
            packet, raw = request_photo(detect_prompt=detect_prompt)
        if packet is None:
            print(f"[PHOTO_ERR] {raw}")
            continue

        if try_object_nav_with_dino(text, packet):
            continue

        obj = llm.llm_plan_with_vision(text, packet)
        plan = obj.get("plan", [])

        print(f'Heard: "{text}"')
        raw = str(obj.get("llm_raw_output", "") or "").strip()
        if raw:
            print(f"[LLM_RAW] {raw}")
        if obj.get("user_reply"):
            print(obj["user_reply"])

        for step in plan:
            if not isinstance(step, dict):
                continue

            # 只保留四类参数 + action
            action = step.get("action", "goto")
            tp = step.get("target_position", {})
            pose = step.get("target_pose", {})
            traj = step.get("trajectory_shape", "line")
            spd = step.get("target_speed", {})
            td = step.get("target_detection", {}) or {}

            # 基于轨迹形态选择动作：stop->idle, circle->circle, 其他->goto
            if action == "rotation":
                act = "rotation"
            elif action == "scan360":
                scans = scan_360(n_photos=8, detect_prompt=detect_prompt)
                reply = llm.surroundings_report(text, scans)
                if reply:
                    print(reply)
                continue
            else:
                act = "idle" if traj == "stop" else ("circle" if traj == "circle" else "goto")

            frame = tp.get("frame", "world")
            tx = float(tp.get("x", 0.0))
            ty = float(tp.get("y", 0.0))
            # 限速：避免高速错过目标；提高上限但仍做保护
            max_lin = 0.40
            max_ang = 1.20
            spd_lin = float(spd.get("linear", max_lin))
            spd_ang = float(spd.get("angular", max_ang))
            spd_lin = max(-max_lin, min(max_lin, spd_lin))
            spd_ang = max(0.0, min(max_ang, spd_ang))

            cmd = {
                "action": act,
                "dest_x": tx,
                "dest_y": ty,
                "target_position": {"x": tx, "y": ty, "frame": frame},
                "target_pose": pose,
                "trajectory_shape": traj,
                "target_speed": {"linear": spd_lin, "angular": spd_ang},
                "target_detection": td,
            }

            ack = send_step(cmd)
            print(f"[SEND] {json.dumps(cmd, ensure_ascii=False)}  Ack: {ack}")

        if plan:
            time.sleep(0.05)


if __name__ == "__main__":
    main()
