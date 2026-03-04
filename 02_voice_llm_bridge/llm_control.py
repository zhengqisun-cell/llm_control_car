# llm_control.py
import json
import tempfile
import time
import numpy as np
import sounddevice as sd
from scipy.io import wavfile
from openai import OpenAI

MODEL_PLAN = "gpt-4.1-mini"
MODEL_STT = "gpt-4o-mini-transcribe"
MODEL_VQA = "gpt-4.1-mini"

# 说明：这里保持你原来的用法（未改动密钥策略），只新增功能函数。
client = OpenAI(
    api_key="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"
)

PLAN_ACTIONS = ("idle", "goto", "circle", "ctrl", "rotation", "scan360")
PLAN_TRAJ = ("line", "arc", "circle", "stop")
PLAN_FRAMES = ("body", "world")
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
DEFAULT_MOVE_M = 0.2
DEFAULT_TURN_DEG = 90.0
ALL_ELEMENTS_PROMPT = (
    "object . obstacle . cube . box . white cube . red cube . green cube . "
    "blue cube . yellow cube . magenta cube ."
)


def _labels_to_dino_prompt(labels):
    if not isinstance(labels, list):
        return ""
    out = []
    for it in labels:
        s = str(it).strip().lower()
        if not s:
            continue
        s = " ".join(s.replace(",", " ").replace(";", " ").split())
        if not s:
            continue
        if s not in out:
            out.append(s)
    if not out:
        return ""
    return " . ".join(out) + " ."


def build_detection_prompt(user_text: str) -> str:
    """
    仅在用户有明确检测目标时返回目标化 DINO prompt。
    若无明确目标，返回空串，由上层决定后续策略。
    """
    text = (user_text or "").strip()
    if not text:
        return ""

    sys = (
        "You extract visual detection targets for GroundingDINO.\n"
        "Return strict JSON: {\"has_requirement\": bool, \"labels\": string[]}.\n"
        "Rules:\n"
        "1) has_requirement=true only when user explicitly asks to check/find/identify specific objects.\n"
        "2) If command is general navigation or general surroundings request, has_requirement=false.\n"
        "3) labels must be short English object nouns (e.g., 'red cube', 'person', 'chair').\n"
        "4) No duplicates, no extra keys."
    )
    try:
        resp = client.responses.create(
            model=MODEL_PLAN,
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": sys + "\nUser text: " + text}],
                }
            ],
            text={"format": {"type": "json_object"}},
        )
        raw = (resp.output_text or "").strip()
        obj = json.loads(raw) if raw else {}
        has_req = bool(obj.get("has_requirement", False))
        labels = obj.get("labels", [])
        prompt = _labels_to_dino_prompt(labels)
        if has_req and prompt:
            return prompt
    except Exception:
        pass
    return ""


def build_detection_prompt_from_image(packet: dict, user_text: str = "") -> str:
    """
    从图像中提取主要元素，生成 GroundingDINO prompt。
    失败时回退全量提示词。
    """
    pkt = packet if isinstance(packet, dict) else {}
    rgb_b64 = str(pkt.get("rgb_b64", "") or "").strip()
    if not rgb_b64:
        return ALL_ELEMENTS_PROMPT

    sys = (
        "You are a visual tag extractor for GroundingDINO.\n"
        "Given one RGB image, output strict JSON: {\"labels\": string[]}.\n"
        "Rules:\n"
        "1) Extract 3-10 major visible object categories only.\n"
        "2) labels must be short English nouns or noun phrases.\n"
        "3) No verbs, no attributes-only words, no duplicates.\n"
        "4) Prefer categories useful for detection (e.g., cube, box, obstacle, person, chair)."
    )
    usr = (
        f"User text (context): {user_text}\n"
        "Please list major visible elements in this image."
    )
    try:
        resp = client.responses.create(
            model=MODEL_VQA,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": sys + "\n" + usr},
                        {"type": "input_image", "image_url": rgb_b64},
                    ],
                }
            ],
            text={"format": {"type": "json_object"}},
        )
        raw = (resp.output_text or "").strip()
        obj = json.loads(raw) if raw else {}
        labels = obj.get("labels", []) if isinstance(obj, dict) else []
        prompt = _labels_to_dino_prompt(labels)
        if prompt:
            return prompt
    except Exception:
        pass
    return ALL_ELEMENTS_PROMPT


def parse_object_nav_request(user_text: str) -> dict:
    """
    解析是否是“前往某个物体附近”的请求。
    返回:
      {
        "enabled": bool,
        "target_object": str,
        "near_m": float
      }
    """
    text = (user_text or "").strip()
    if not text:
        return {"enabled": False, "target_object": "", "near_m": 0.8}

    sys = (
        "You parse robot navigation intent.\n"
        "Return strict JSON: {\"enabled\": bool, \"target_object\": string, \"near_m\": number}.\n"
        "Rules:\n"
        "1) enabled=true only if user asks robot to go/approach/move to some object vicinity.\n"
        "2) target_object must be a short noun phrase in English; empty string if unknown.\n"
        "3) near_m is preferred stop distance in meters, default 0.8.\n"
        "4) If not a target-object navigation request, enabled=false."
    )
    try:
        resp = client.responses.create(
            model=MODEL_PLAN,
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": sys + "\nUser text: " + text}],
                }
            ],
            text={"format": {"type": "json_object"}},
        )
        raw = (resp.output_text or "").strip()
        obj = json.loads(raw) if raw else {}
        enabled = bool(obj.get("enabled", False))
        target = str(obj.get("target_object", "") or "").strip()
        try:
            near_m = float(obj.get("near_m", 0.8))
        except Exception:
            near_m = 0.8
        near_m = max(0.3, min(2.0, near_m))
        if not target:
            enabled = False
        return {"enabled": enabled, "target_object": target, "near_m": near_m}
    except Exception:
        return {"enabled": False, "target_object": "", "near_m": 0.8}


def route_preset_task(user_text: str) -> dict:
    """
    Route free-form text to preset tasks in Task_list.py.
    Return strict shape:
      {
        "matched": bool,
        "task_name": string,
        "params": {"x": number, "y": number, "region": string},
        "user_reply": string,
        "llm_raw_output": string
      }
    """
    text = (user_text or "").strip()
    out = {
        "matched": False,
        "task_name": "",
        "params": {"x": 0.0, "y": 0.0, "region": "", "object": ""},
        "user_reply": "",
        "llm_raw_output": "",
    }
    if not text:
        return out

    sys = (
        "You map user commands to robot preset tasks.\n"
        "Available tasks:\n"
        "- forward_x: move forward x meters\n"
        "- backward_x: move backward x meters\n"
        "- turn_left_deg: rotate left x degrees in place\n"
        "- turn_right_deg: rotate right x degrees in place\n"
        "- stop: stop immediately (idle)\n"
        "- goto_xy_auto: go to world coordinate (x,y) with auto path planning\n\n"
        "- goto_region: go to named region, e.g. living room / livingroom / kitchen\n\n"
        "- pick_demo: start pickup plugin demo (arm_pick_demo)\n\n"
        "- pick_and_place: pick a named block and place it into a named region\n\n"
        "Return strict JSON only:\n"
        "{\"matched\":bool,\"task_name\":string,"
        "\"params\":{\"x\":number,\"y\":number,\"region\":string,\"object\":string},\"user_reply\":string}\n"
        "Rules:\n"
        "1) If command clearly matches one preset, matched=true and choose one task_name.\n"
        "2) If not clear or not covered, matched=false and task_name=\"\".\n"
        "3) For scalar-only tasks, put value in params.x and keep params.y=0 and region=\"\".\n"
        "4) For goto_xy_auto, put target coordinate in params.x and params.y, region=\"\".\n"
        "5) For goto_region, put normalized region text in params.region (e.g., livingroom), x=y=0.\n"
        "6) Distances/angles must be positive magnitudes; direction is encoded by task_name.\n"
        "7) If scalar parameter is missing/unknown: use x=0.2 for forward/backward, x=90 for turns.\n"
        "8) For stop, set x=y=0 and region=\"\".\n"
        "9) For pick_demo, set x=y=0 and region=\"\" and object=\"\".\n"
        "10) For pick_and_place, set params.object and params.region; x=y=0.\n"
        "11) Do not invent unsupported task names."
    )
    try:
        resp = client.responses.create(
            model=MODEL_PLAN,
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": sys + "\nUser text: " + text}],
                }
            ],
            text={"format": {"type": "json_object"}},
        )
        raw = (resp.output_text or "").strip()
        out["llm_raw_output"] = raw
        obj = json.loads(raw) if raw else {}
        if not isinstance(obj, dict):
            return out

        matched = bool(obj.get("matched", False))
        task_name = str(obj.get("task_name", "") or "").strip()
        params = obj.get("params", {}) if isinstance(obj.get("params", {}), dict) else {}
        user_reply = str(obj.get("user_reply", "") or "").strip()

        try:
            x = float(params.get("x", 0.0))
        except Exception:
            x = 0.0
        try:
            y = float(params.get("y", 0.0))
        except Exception:
            y = 0.0
        region = str(params.get("region", "") or "").strip()
        object_name = str(params.get("object", "") or "").strip()

        if task_name not in PRESET_TASKS:
            matched = False
            task_name = ""

        # Enforce positive magnitude for scalar-only presets.
        # If parameter is missing/invalid, fill defaults:
        # move -> 0.2m, turn -> 90deg.
        if task_name in ("forward_x", "backward_x", "turn_left_deg", "turn_right_deg"):
            x = abs(x)
            y = 0.0
            if x <= 0.0:
                if task_name in ("forward_x", "backward_x"):
                    x = float(DEFAULT_MOVE_M)
                else:
                    x = float(DEFAULT_TURN_DEG)
        if task_name == "goto_xy_auto":
            # coordinates can be +/-.
            pass
        if task_name == "goto_region":
            x = 0.0
            y = 0.0
            if not region:
                matched = False
                task_name = ""
        if task_name == "stop":
            x = 0.0
            y = 0.0
            region = ""
        if task_name == "pick_demo":
            x = 0.0
            y = 0.0
            region = ""
            object_name = ""
        if task_name == "pick_and_place":
            x = 0.0
            y = 0.0
            if not object_name:
                object_name = "apple"
            if not region:
                region = "fridge"

        out.update(
            {
                "matched": matched,
                "task_name": task_name,
                "params": {"x": x, "y": y, "region": region, "object": object_name},
                "user_reply": user_reply,
            }
        )
        return out
    except Exception:
        return out


def _surroundings_prompt_contract():
    return (
        "You are a robot perception assistant. Follow the contract exactly.\n"
        "```python\n"
        "DIRECTIONS = ['front','front_left','left','back_left','back','back_right','right','front_right']\n"
        "def solve(user_request, views):\n"
        "    assert isinstance(user_request, str) and user_request.strip()\n"
        "    assert isinstance(views, list) and len(views) > 0\n"
        "    # Use ONLY provided images + metadata + object candidates.\n"
        "    # If evidence is weak, say uncertain explicitly.\n"
        "    # Group observations by direction labels from metadata.\n"
        "    # Mention obstacles/landmarks and rough distance when visible.\n"
        "    return concise_english_summary\n"
        "```\n"
        "Output format: concise English text grouped by direction; no JSON required."
    )


def _plan_prompt_contract():
    return (
        "You are a deterministic robot planner. Follow CONTRACT exactly.\n"
        "```python\n"
        "ACTIONS = {'idle','goto','circle','ctrl','rotation','scan360'}\n"
        "TRAJ = {'line','arc','circle','stop'}\n"
        "FRAMES = {'body','world'}\n"
        "STEP_KEYS = {'action','target_position','target_pose','trajectory_shape','target_speed','target_detection'}\n"
        "TP_KEYS = {'x','y','frame'}\n"
        "POSE_KEYS = {'yaw_rad','frame'}\n"
        "SPD_KEYS = {'linear','angular'}\n"
        "DET_KEYS = {'name','score','box_xyxy','center_uv','dist_m'}\n"
        "def valid_step(step):\n"
        "    assert set(step.keys()) == STEP_KEYS\n"
        "    assert step['action'] in ACTIONS\n"
        "    assert set(step['target_position'].keys()) == TP_KEYS\n"
        "    assert set(step['target_pose'].keys()) == POSE_KEYS\n"
        "    assert set(step['target_speed'].keys()) == SPD_KEYS\n"
        "    assert set(step['target_detection'].keys()) == DET_KEYS\n"
        "    assert len(step['target_detection']['box_xyxy']) == 4\n"
        "    assert len(step['target_detection']['center_uv']) == 2\n"
        "    assert step['target_position']['frame'] in FRAMES\n"
        "    assert step['target_pose']['frame'] == 'body'\n"
        "    assert step['trajectory_shape'] in TRAJ\n"
        "    assert all(v is not None for v in [\n"
        "        step['target_position']['x'], step['target_position']['y'],\n"
        "        step['target_pose']['yaw_rad'],\n"
        "        step['target_speed']['linear'], step['target_speed']['angular']\n"
        "    ])\n"
        "def policy(user_text):\n"
        "    # stop/pause -> idle + stop + zero speed\n"
        "    # rotate in place -> action='rotation', target_position=(0,0,'body'),\n"
        "    #                    trajectory_shape='stop', linear=0, angular>0\n"
        "    # scan request -> action='scan360' (other fields still present and valid)\n"
        "    # pure in-place tasks MUST NOT use goto/circle\n"
        "    pass\n"
        "```\n"
        "Return ONLY one-line valid JSON object with schema:\n"
        "{"
        "\"user_reply\":string,"
        "\"plan\":["
        "{"
        "\"action\":\"idle\"|\"goto\"|\"circle\"|\"ctrl\"|\"rotation\"|\"scan360\","
        "\"target_position\":{\"x\":number,\"y\":number,\"frame\":\"body\"|\"world\"},"
        "\"target_pose\":{\"yaw_rad\":number,\"frame\":\"body\"},"
        "\"trajectory_shape\":\"line\"|\"arc\"|\"circle\"|\"stop\","
        "\"target_speed\":{\"linear\":number,\"angular\":number},"
        "\"target_detection\":{"
        "\"name\":string,"
        "\"score\":number,"
        "\"box_xyxy\":[number,number,number,number],"
        "\"center_uv\":[number,number],"
        "\"dist_m\":number"
        "}"
        "}"
        "]"
        "}\n"
        "For every step, target_detection must be filled from provided DINO detections (pred.json info). "
        "Do not leave target_detection empty.\n"
        "Language policy: user_reply MUST be English."
    )


def record_audio(
    sr=16000,
    max_s=12.0,
    silence_s=1.6,
    thr=0.008,
    min_record_s=1.2,
    min_speech_s=0.25,
    calib_s=0.35,
):
    """
    More conservative VAD to avoid cutting users off mid-sentence.
    - dynamic threshold from initial noise floor
    - require minimum record/speech duration before allowing stop-on-silence
    """
    block = 512
    dt = block / float(sr)
    audio = []
    started = False
    silent_for = 0.0
    speech_for = 0.0
    noise_hist = []
    release_ratio = 0.85  # hysteresis: release threshold is slightly lower

    t0 = time.time()
    with sd.InputStream(channels=1, samplerate=sr, blocksize=block, dtype="float32") as stream:
        while True:
            elapsed = time.time() - t0
            if elapsed >= max_s:
                break

            chunk, _ = stream.read(block)
            x = chunk[:, 0]
            rms = float(np.sqrt(np.mean(x * x) + 1e-12))
            audio.append(x.copy())

            # Collect initial ambient noise estimate.
            if elapsed <= calib_s:
                noise_hist.append(rms)

            if noise_hist:
                # Use median-like robust value from sorted middle.
                srt = sorted(noise_hist)
                mid = srt[len(srt) // 2]
                dyn_thr = max(float(thr), 3.0 * float(mid))
            else:
                dyn_thr = float(thr)
            release_thr = max(float(thr) * 0.8, dyn_thr * release_ratio)

            if rms >= dyn_thr:
                started = True
                speech_for += dt
                silent_for = 0.0
            elif started:
                if rms >= release_thr:
                    speech_for += dt
                    silent_for = 0.0
                else:
                    silent_for += dt
                    if (
                        elapsed >= float(min_record_s)
                        and speech_for >= float(min_speech_s)
                        and silent_for >= float(silence_s)
                    ):
                        break
    y = np.concatenate(audio) if audio else np.zeros((0,), dtype=np.float32)
    y = np.clip(y, -1.0, 1.0)
    pcm16 = (y * 32767.0).astype(np.int16)
    return sr, pcm16


def transcribe(sr, pcm16):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wavfile.write(tmp.name, sr, pcm16)
        path = tmp.name
    try:
        with open(path, "rb") as f:
            out = client.audio.transcriptions.create(model=MODEL_STT, file=f)
        text = getattr(out, "text", None) or (
            out.get("text") if isinstance(out, dict) else ""
        )
        return (text or "").strip()
    finally:
        try:
            import os

            os.unlink(path)
        except Exception:
            pass


def listen_text(sr=16000):
    sr, pcm16 = record_audio(sr=sr)
    if pcm16.size < 8000:
        return None
    text = transcribe(sr, pcm16)
    return text if text else None


def surroundings_report(user_text, scans):
    """
    360° 环视总结：输入多视角图像（RGB）+ 元数据，让模型输出英文环境描述。
    scans: List[{"index","angle_deg","yaw","packet"}]
    packet 内含 state/camera/rgb_b64/depth_b64...
    返回：字符串（英文回复）
    """
    brief = []
    content = []
    object_candidates = set()

    def dir_label(ang):
        a = (float(ang) + 360.0) % 360.0  # 0..360
        # 定义：正角度为左侧方向（CCW），与车辆左转 yaw 增大一致
        bins = [
            (22.5, "正前方"),
            (67.5, "左前方"),
            (112.5, "左侧"),
            (157.5, "左后方"),
            (202.5, "正后方"),
            (247.5, "右后方"),
            (292.5, "右侧"),
            (337.5, "右前方"),
            (360.0, "正前方"),
        ]
        for th, lbl in bins:
            if a <= th:
                return lbl
        return "正前方"

    for item in scans or []:
        idx = int(item.get("index", 0))
        ang = float(item.get("angle_deg", 0.0))
        yaw = float(item.get("yaw", 0.0))
        pkt = item.get("packet", None)
        lbl = dir_label(ang)

        if not pkt:
            brief.append(f"[{idx}] {lbl} angle={ang:.1f}deg yaw={yaw:.3f} NO_IMAGE")
            continue

        st = pkt.get("state", {})
        pos = st.get("pos") or [0.0, 0.0, 0.0]
        try:
            px, py = float(pos[0]), float(pos[1])
        except Exception:
            px, py = 0.0, 0.0

        brief.append(f"[{idx}] {lbl} angle={ang:.1f}deg yaw={yaw:.3f} pos_xy=({px:.2f},{py:.2f})")

        rgb = pkt.get("rgb_b64", "")
        objs = pkt.get("objects", [])
        dino = pkt.get("dino_detections", []) or []
        if objs:
            for o in objs:
                name = str(o.get("name", "")).strip()
                if name:
                    object_candidates.add(name)
            obj_txt = "; ".join(
                f"{o.get('name')}@({o.get('u'):.0f},{o.get('v'):.0f}) dist={o.get('dist_m'):.2f}m"
                if o.get("dist_m") is not None
                else f"{o.get('name')}@({o.get('u'):.0f},{o.get('v'):.0f})"
                for o in objs
            )
            brief.append(f"   objects: {obj_txt}")

        if dino:
            for det in dino:
                name = str(det.get("name", "")).strip()
                if name:
                    object_candidates.add(name)
            det_items = []
            for det in dino[:8]:
                name = str(det.get("name", "")).strip() or "object"
                box = det.get("box_xyxy", [0, 0, 0, 0])
                score = det.get("score", None)
                dist = det.get("dist_m", None)
                try:
                    x0, y0, x1, y1 = [float(v) for v in box]
                except Exception:
                    x0, y0, x1, y1 = 0.0, 0.0, 0.0, 0.0
                s_txt = f"{float(score):.2f}" if score is not None else "na"
                d_txt = f"{float(dist):.2f}m" if dist is not None else "na"
                det_items.append(
                    f"{name}[{x0:.0f},{y0:.0f},{x1:.0f},{y1:.0f}] conf={s_txt} dist={d_txt}"
                )
            if len(dino) > 8:
                det_items.append(f"...(+{len(dino)-8} more)")
            brief.append("   dino_boxes: " + "; ".join(det_items))

        if rgb:
            dino_note = f", dino_count={len(dino)}" if dino else ""
            # 先给元数据，帮助模型将图像与方向对应起来
            content.append(
                {
                    "type": "input_text",
                    "text": f"View {idx}: dir={lbl}, angle_deg={ang:.1f}, yaw_rad={yaw:.3f}, pos_xy=({px:.2f},{py:.2f}){dino_note}",
                }
            )
            content.append({"type": "input_image", "image_url": rgb})

    sys = _surroundings_prompt_contract()
    cand_txt = json.dumps(sorted(object_candidates), ensure_ascii=False)

    usr = (
        f"User request: {user_text}\n"
        "Views summary:\n" + "\n".join(brief) + "\n"
        f"Object candidates from detector: {cand_txt}\n"
        "Angle convention: 0°=正前方，角度逆时针为左侧方向（左=正角度，右=负角度）。\n"
        "Use DINO bounding boxes (xyxy pixels), confidence and distances from summary as primary localization evidence.\n"
        "Now analyze the images and describe the surroundings.\n"
    )

    try:
        resp = client.responses.create(
            model=MODEL_VQA,
            input=[
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": sys + "\n\n" + usr}] + content,
                }
            ],
        )
        txt = (resp.output_text or "").strip()
        if txt:
            return txt
        return f"【环视完成】共 {len(scans)} 张视角，但模型未返回描述。"
    except Exception as e:
        return f"【环视失败】{e}"


def llm_plan_with_vision(user_text, packet):
    st = packet.get("state", {})
    cam = packet.get("camera", {})
    rgb_b64 = packet.get("rgb_b64", "")
    depth_b64 = packet.get("depth_b64", "")
    front_dist = packet.get("front_distance_m", None)
    objs = packet.get("objects", []) or []
    dino_dets = packet.get("dino_detections", []) or []
    dino_pred_path = str(packet.get("dino_pred_path", "") or "")

    names = set()
    for o in objs:
        if isinstance(o, dict):
            n = str(o.get("name", "")).strip()
            if n:
                names.add(n)
    dino_brief = []
    for det in dino_dets:
        if not isinstance(det, dict):
            continue
        n = str(det.get("name", "")).strip()
        if n:
            names.add(n)
        if len(dino_brief) < 20:
            dino_brief.append(
                {
                    "name": n or "object",
                    "score": det.get("score", None),
                    "box_xyxy": det.get("box_xyxy", None),
                    "center_uv": det.get("center_uv", None),
                    "dist_m": det.get("dist_m", None),
                }
            )
    obj_names = sorted(names)

    def _clean_target_detection(td, fallback):
        src = td if isinstance(td, dict) else {}
        box = src.get("box_xyxy", None)
        cen = src.get("center_uv", None)
        try:
            box_clean = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
        except Exception:
            box_clean = list(fallback["box_xyxy"])
        try:
            cen_clean = [float(cen[0]), float(cen[1])]
        except Exception:
            cen_clean = list(fallback["center_uv"])

        score = src.get("score", fallback["score"])
        dist_m = src.get("dist_m", fallback["dist_m"])
        try:
            score = float(score)
        except Exception:
            score = float(fallback["score"])
        try:
            dist_m = float(dist_m)
        except Exception:
            dist_m = float(fallback["dist_m"])

        name = str(src.get("name", "") or "").strip() or fallback["name"]
        return {
            "name": name,
            "score": score,
            "box_xyxy": box_clean,
            "center_uv": cen_clean,
            "dist_m": dist_m,
        }

    fallback_td = {
        "name": "object",
        "score": 0.0,
        "box_xyxy": [0.0, 0.0, 0.0, 0.0],
        "center_uv": [0.0, 0.0],
        "dist_m": -1.0,
    }
    if dino_dets:
        first = dino_dets[0] if isinstance(dino_dets[0], dict) else {}
        fallback_td = _clean_target_detection(first, fallback_td)

    sys = _plan_prompt_contract()

    log_txt = json.dumps({"state": st, "camera": cam, "front_distance_m": front_dist}, ensure_ascii=False)
    usr_txt = (
        f"User: {user_text}\n"
        f"Logs: {log_txt}\n"
        f"Detected object candidates: {json.dumps(obj_names, ensure_ascii=False)}\n"
        f"DINO detections from pred.json path {dino_pred_path}: {json.dumps(dino_brief, ensure_ascii=False)}\n"
        "When outputting each target_position, copy the matched DINO detection into target_detection.\n"
        "Use the RGB image and Depth image to decide actions.\n"
        "Return JSON now."
    )

    resp = client.responses.create(
        model=MODEL_PLAN,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": sys + "\n\n" + usr_txt},
                    {"type": "input_image", "image_url": rgb_b64}
                    if rgb_b64
                    else {"type": "input_text", "text": "RGB missing"},
                    {"type": "input_image", "image_url": depth_b64}
                    if depth_b64
                    else {"type": "input_text", "text": "Depth missing"},
                ],
            }
        ],
        text={"format": {"type": "json_object"}},
    )

    txt = (resp.output_text or "").strip()
    try:
        obj = json.loads(txt)
    except Exception:
        obj = {"user_reply": "", "plan": []}

    if not isinstance(obj, dict):
        obj = {"user_reply": "", "plan": []}
    if "plan" not in obj or not isinstance(obj["plan"], list):
        obj["plan"] = []
    if "user_reply" not in obj:
        obj["user_reply"] = ""
    obj["llm_raw_output"] = txt

    cleaned_plan = []
    for step in obj["plan"]:
        if not isinstance(step, dict):
            continue
        action = step.get("action", "goto")
        tp = step.get("target_position", {}) or {}
        pose = step.get("target_pose", {}) or {}
        traj = step.get("trajectory_shape", "line")
        spd = step.get("target_speed", {}) or {}
        td = step.get("target_detection", {}) or {}
        cleaned_plan.append(
            {
                "action": action if action in PLAN_ACTIONS else "goto",
                "target_position": {
                    "x": float(tp.get("x", 0.0)),
                    "y": float(tp.get("y", 0.0)),
                    "frame": tp.get("frame", "body") if tp.get("frame", "body") in PLAN_FRAMES else "body",
                },
                "target_pose": {
                    "yaw_rad": float(pose.get("yaw_rad", 0.0)),
                    "frame": "body",
                },
                "trajectory_shape": traj if traj in PLAN_TRAJ else "line",
                "target_speed": {
                    "linear": float(spd.get("linear", 0.0)),
                    "angular": float(spd.get("angular", 0.0)),
                },
                "target_detection": _clean_target_detection(td, fallback_td),
            }
        )
    obj["plan"] = cleaned_plan
    return obj
