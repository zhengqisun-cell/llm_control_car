from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_SCENE = BASE_DIR / "_runtime_pick_place_scene.xml"

OBJECT_PRESETS = {
    "apple": {"pos": (0.35, 1.55), "rgba": (0.95, 0.20, 0.20, 1.0)},
    "banana": {"pos": (2.80, 0.35), "rgba": (0.98, 0.88, 0.15, 1.0)},
    "hammer": {"pos": (-0.30, -0.25), "rgba": (0.20, 0.45, 0.95, 1.0)},
    "wrench": {"pos": (0.55, -2.05), "rgba": (0.60, 0.60, 0.65, 1.0)},
}


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def body_yaw_from_xmat(xmat_flat: np.ndarray) -> float:
    r = np.array(xmat_flat, dtype=float).reshape(3, 3)
    return math.atan2(float(r[1, 0]), float(r[0, 0]))


def solve_ik_elbow_up(r: float, dz: float, l2: float, l3: float) -> tuple[float, float]:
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


def geoms_in_contact(data: mujoco.MjData, gid_a: int, gid_b: int) -> bool:
    for i in range(int(data.ncon)):
        c = data.contact[i]
        if (int(c.geom1) == gid_a and int(c.geom2) == gid_b) or (int(c.geom1) == gid_b and int(c.geom2) == gid_a):
            return True
    return False


def point_in_region_geom_xy(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gid: int,
    x: float,
    y: float,
    eps: float = 1e-6,
) -> bool:
    if gid < 0:
        return False
    p_world = np.array([float(x), float(y), 0.0], dtype=float)
    center = np.array(data.geom_xpos[gid], dtype=float)
    rot = np.array(data.geom_xmat[gid], dtype=float).reshape(3, 3)
    p_local = rot.T @ (p_world - center)
    sx = float(model.geom_size[gid][0])
    sy = float(model.geom_size[gid][1])
    return abs(float(p_local[0])) <= sx + eps and abs(float(p_local[1])) <= sy + eps


def build_runtime_scene(
    cube_x: float = 1.10,
    cube_y: float = 0.30,
    cube_size: float = 0.03,
    cube_rgba: tuple[float, float, float, float] = (1.0, 0.15, 0.15, 1.0),
) -> None:
    r, g, b, a = [float(v) for v in cube_rgba]
    xml = f"""<mujoco>
  <include file="stage.xml"/>
  <include file="obstacles_autogen.xml"/>
  <include file="car.xml"/>

  <worldbody>
    <body name="pickup_cube" pos="{cube_x:.4f} {cube_y:.4f} {cube_size:.4f}">
      <freejoint name="pickup_cube_free"/>
      <geom name="pickup_cube_geom"
            type="box"
            size="{cube_size:.4f} {cube_size:.4f} {cube_size:.4f}"
            rgba="{r:.4f} {g:.4f} {b:.4f} {a:.4f}"
            mass="0.06"
            friction="1.0 0.02 0.001"
            contype="3"
            conaffinity="3"/>
      <site name="pickup_cube_label" type="sphere" pos="0 0 {cube_size:.4f}" size="0.005" rgba="1 1 1 1"/>
    </body>
  </worldbody>

  <option timestep="0.002"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
  </visual>
</mujoco>
"""
    RUNTIME_SCENE.write_text(xml, encoding="utf-8")


def _norm_name(s: str) -> str:
    return "_".join(str(s or "").strip().lower().replace("-", " ").split())


def _load_pick_task_from_tasklist(object_name: str, region_name: str) -> None:
    try:
        import Task_list as preset_task_list

        steps = preset_task_list.build_preset_task(
            "pick_and_place",
            object_name=object_name,
            region=region_name,
        )
        print(f"[TASKLIST] pick_and_place loaded, steps={len(steps)}")
    except Exception as e:
        print(f"[TASKLIST_WARN] cannot load pick_and_place from Task_list: {e}")


def _resolve_target_region_ids(model: mujoco.MjModel, region_name: str) -> tuple[int, int]:
    raw = str(region_name or "").strip()
    norm = _norm_name(raw)
    site_candidates = [raw, norm]
    geom_candidates = [raw, norm, f"region_{norm}"]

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
        place_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "fridge")
    if place_region_gid < 0:
        place_region_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fridge")
    if place_region_gid < 0:
        place_region_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "region_kitchen")
    return int(place_sid), int(place_region_gid)


def _arm_target_for_world_point(
    car_pos: np.ndarray,
    car_yaw: float,
    target_world: np.ndarray,
    shoulder_h: float,
    l2: float,
    l3: float,
) -> tuple[float, float, float]:
    dx = float(target_world[0] - car_pos[0])
    dy = float(target_world[1] - car_pos[1])
    c = math.cos(-car_yaw)
    s = math.sin(-car_yaw)
    rel_x = c * dx - s * dy
    rel_y = s * dx + c * dy
    yaw = math.atan2(rel_y, rel_x)

    shoulder_z = float(car_pos[2] + shoulder_h)
    target_z = clamp(float(target_world[2]), shoulder_z - 0.26, shoulder_z + 0.10)
    dz = target_z - shoulder_z
    r = clamp(math.hypot(rel_x, rel_y) - 0.010, 0.04, l2 + l3 - 0.015)
    q2, q3 = solve_ik_elbow_up(r, dz, l2, l3)
    q2 = clamp(q2, math.radians(-90.0), math.radians(90.0))
    q3 = clamp(q3, math.radians(-120.0), math.radians(120.0))
    return yaw, q2, q3


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick one object and place it into a target region.")
    parser.add_argument("--object", dest="object_name", default="apple", help="Object name, e.g. apple/banana/hammer/wrench")
    parser.add_argument("--region", dest="region_name", default="fridge", help="Target region/site name")
    args = parser.parse_args()

    obj_key = _norm_name(args.object_name)
    if obj_key not in OBJECT_PRESETS:
        print(f"[WARN] unknown object '{args.object_name}', fallback to apple")
        obj_key = "apple"
    region_name = str(args.region_name or "fridge").strip()

    _load_pick_task_from_tasklist(object_name=obj_key, region_name=region_name)
    ox, oy = OBJECT_PRESETS[obj_key]["pos"]
    rgba = OBJECT_PRESETS[obj_key]["rgba"]
    build_runtime_scene(cube_x=float(ox), cube_y=float(oy), cube_rgba=rgba)

    model = mujoco.MjModel.from_xml_path(str(RUNTIME_SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    act_forward = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "forward")
    act_turn = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "turn")
    car_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "car")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pickup_cube")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pickup_cube_geom")
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_ee")
    ee_pad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_ee_pad")
    place_sid, place_region_gid = _resolve_target_region_ids(model, region_name=region_name)
    if min(act_forward, act_turn, car_bid, cube_bid, cube_gid, floor_gid, ee_sid, ee_pad_gid, place_sid, place_region_gid) < 0:
        raise RuntimeError("required model ids not found")

    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pickup_cube_free")
    if cube_jid < 0:
        raise RuntimeError("joint pickup_cube_free not found")
    cube_qadr = int(model.jnt_qposadr[cube_jid])
    cube_dadr = int(model.jnt_dofadr[cube_jid])

    arm_joint_names = ["arm_joint1", "arm_joint2", "arm_joint3"]
    arm_qadr: list[int] = []
    arm_dadr: list[int] = []
    for n in arm_joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid < 0:
            raise RuntimeError(f"missing arm joint: {n}")
        arm_qadr.append(int(model.jnt_qposadr[jid]))
        arm_dadr.append(int(model.jnt_dofadr[jid]))

    link2_len = 0.17
    link3_len = 0.15
    shoulder_h = 0.12
    cube_size = 0.03
    arm_slew = np.radians(np.array([120.0, 120.0, 140.0], dtype=float))
    pickup_range = 0.24
    place_range = 0.28
    rest_pose = np.radians(np.array([0.0, 35.0, -70.0], dtype=float))
    carry_pose = np.radians(np.array([0.0, 22.0, -58.0], dtype=float))
    arm_target = rest_pose.copy()

    state = "locate"
    state_enter_t = 0.0
    forward_sign = 1.0
    probe_start_pos = np.zeros(3, dtype=float)
    probe_start_yaw = 0.0
    nav_prev_dist = float("inf")
    nav_prev_t = 0.0
    unstick_until = 0.0
    picked = False
    dropped = False
    grasp_yaw = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        if hasattr(viewer, "opt") and hasattr(viewer.opt, "label"):
            try:
                viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE
            except Exception:
                pass

        print(
            "[PICK_PLACE] "
            f"object={obj_key} target_region={region_name} "
            "states: locate -> probe -> navigate_pick -> reach_pick -> grasp -> lift_pick -> navigate_place -> reach_place(floor_contact) -> release"
        )
        while viewer.is_running():
            car_pos = np.array(data.xpos[car_bid], dtype=float)
            cube_pos = np.array(data.xpos[cube_bid], dtype=float)
            ee_pos = np.array(data.site_xpos[ee_sid], dtype=float)
            place_pos = np.array(data.site_xpos[place_sid], dtype=float)
            car_yaw = body_yaw_from_xmat(np.array(data.xmat[car_bid], dtype=float))

            dx_pick = float(cube_pos[0] - car_pos[0])
            dy_pick = float(cube_pos[1] - car_pos[1])
            dist_pick = math.hypot(dx_pick, dy_pick)

            dx_place = float(place_pos[0] - car_pos[0])
            dy_place = float(place_pos[1] - car_pos[1])
            dist_place = math.hypot(dx_place, dy_place)

            ee_dist_pick = float(np.linalg.norm(cube_pos - ee_pos))
            ee_touch_cube = geoms_in_contact(data, ee_pad_gid, cube_gid)
            cube_touch_floor = geoms_in_contact(data, cube_gid, floor_gid)
            cube_in_place_region = point_in_region_geom_xy(
                model, data, place_region_gid, float(cube_pos[0]), float(cube_pos[1])
            )
            cvel = np.array(data.cvel[car_bid], dtype=float)
            speed = math.hypot(float(cvel[3]), float(cvel[4]))
            sim_t = float(data.time)

            fwd_cmd = 0.0
            turn_cmd = 0.0

            if state == "locate":
                print(f"[LOCATE] cube=({cube_pos[0]:.3f},{cube_pos[1]:.3f}) place=({place_pos[0]:.3f},{place_pos[1]:.3f})")
                probe_start_pos = car_pos.copy()
                probe_start_yaw = car_yaw
                state = "probe"
                state_enter_t = sim_t

            elif state == "probe":
                if (sim_t - state_enter_t) < 0.60:
                    fwd_cmd = 0.95
                else:
                    disp = car_pos - probe_start_pos
                    proj = float(disp[0] * math.cos(probe_start_yaw) + disp[1] * math.sin(probe_start_yaw))
                    forward_sign = 1.0 if abs(proj) < 0.008 or proj > 0.0 else -1.0
                    print(f"[PROBE] proj={proj:.4f} -> forward_sign={forward_sign:+.0f}")
                    state = "navigate_pick"
                    state_enter_t = sim_t
                    nav_prev_dist = dist_pick
                    nav_prev_t = sim_t
                    unstick_until = 0.0

            elif state == "navigate_pick":
                heading = math.atan2(dy_pick, dx_pick)
                yaw_err = wrap_pi(heading - car_yaw)
                if sim_t < unstick_until:
                    turn_cmd = 0.90 if yaw_err >= 0.0 else -0.90
                    fwd_cmd = 0.35 * forward_sign
                else:
                    if abs(yaw_err) > 0.30:
                        fwd_cmd = 0.0
                        turn_cmd = clamp(2.4 * yaw_err, -1.0, 1.0)
                    else:
                        fwd_cmd = clamp(1.35 * dist_pick, 0.0, 1.0) * forward_sign
                        turn_cmd = clamp(1.30 * yaw_err, -0.80, 0.80)
                    if (sim_t - nav_prev_t) > 1.0:
                        progress = nav_prev_dist - dist_pick
                        if progress < 0.015 and speed < 0.04:
                            unstick_until = sim_t + 0.90
                        nav_prev_dist = dist_pick
                        nav_prev_t = sim_t

                if dist_pick < pickup_range:
                    fwd_cmd = 0.0
                    turn_cmd = 0.0
                    state = "reach_pick"
                    state_enter_t = sim_t
                    print("[NAV_PICK] in range, start arm reach")

            elif state == "reach_pick":
                target_pick = np.array([cube_pos[0], cube_pos[1], cube_pos[2] + 0.025], dtype=float)
                grasp_yaw, q2, q3 = _arm_target_for_world_point(
                    car_pos=car_pos,
                    car_yaw=car_yaw,
                    target_world=target_pick,
                    shoulder_h=shoulder_h,
                    l2=link2_len,
                    l3=link3_len,
                )
                arm_target[0] = grasp_yaw
                arm_target[1] = q2
                arm_target[2] = q3
                if ee_touch_cube:
                    picked = True
                    dropped = False
                    state = "grasp"
                    state_enter_t = sim_t
                    print(f"[GRASP] contact success, ee_dist={ee_dist_pick:.3f}")

            elif state == "grasp":
                arm_target[0] = grasp_yaw
                if (sim_t - state_enter_t) > 0.25:
                    state = "lift_pick"
                    state_enter_t = sim_t
                    print("[LIFT_PICK] lifting arm before transport")

            elif state == "lift_pick":
                fwd_cmd = 0.0
                turn_cmd = 0.0
                arm_target[0] = grasp_yaw
                arm_target[1] = carry_pose[1]
                arm_target[2] = carry_pose[2]
                if (sim_t - state_enter_t) > 0.70:
                    state = "navigate_place"
                    state_enter_t = sim_t
                    nav_prev_dist = dist_place
                    nav_prev_t = sim_t
                    unstick_until = 0.0
                    print("[NAV_PLACE] go to target subzone")

            elif state == "navigate_place":
                arm_target[0] = grasp_yaw
                arm_target[1] = carry_pose[1]
                arm_target[2] = carry_pose[2]
                heading = math.atan2(dy_place, dx_place)
                yaw_err = wrap_pi(heading - car_yaw)
                if sim_t < unstick_until:
                    turn_cmd = 0.85 if yaw_err >= 0.0 else -0.85
                    fwd_cmd = 0.30 * forward_sign
                else:
                    if abs(yaw_err) > 0.30:
                        fwd_cmd = 0.0
                        turn_cmd = clamp(2.2 * yaw_err, -1.0, 1.0)
                    else:
                        fwd_cmd = clamp(1.20 * dist_place, 0.0, 0.9) * forward_sign
                        turn_cmd = clamp(1.20 * yaw_err, -0.75, 0.75)
                    if (sim_t - nav_prev_t) > 1.0:
                        progress = nav_prev_dist - dist_place
                        if progress < 0.015 and speed < 0.04:
                            unstick_until = sim_t + 0.90
                        nav_prev_dist = dist_place
                        nav_prev_t = sim_t

                if dist_place < place_range:
                    fwd_cmd = 0.0
                    turn_cmd = 0.0
                    state = "reach_place"
                    state_enter_t = sim_t
                    print("[REACH_PLACE] near target subzone, lower arm")

            elif state == "reach_place":
                # Keep lowering until cube makes physical contact with floor.
                # held cube center ~= ee_z - 0.028, so ee target around cube_size+0.028 puts cube on floor.
                target_place = np.array([place_pos[0], place_pos[1], cube_size + 0.028], dtype=float)
                pyaw, q2, q3 = _arm_target_for_world_point(
                    car_pos=car_pos,
                    car_yaw=car_yaw,
                    target_world=target_place,
                    shoulder_h=shoulder_h,
                    l2=link2_len,
                    l3=link3_len,
                )
                arm_target[0] = pyaw
                arm_target[1] = q2
                arm_target[2] = q3
                if cube_in_place_region:
                    if cube_touch_floor:
                        state = "release"
                        state_enter_t = sim_t
                        print("[RELEASE] cube is in place region and touching floor, releasing now")
                    elif (sim_t - state_enter_t) > 3.0:
                        print("[REACH_PLACE] waiting floor contact...")

            elif state == "release":
                if not dropped:
                    picked = False
                    dropped = True
                    # Release at current physically contacted position (no teleport).
                    data.qvel[cube_dadr : cube_dadr + 6] = 0.0
                arm_target = rest_pose.copy()
                if (sim_t - state_enter_t) > 0.8:
                    state = "done"
                    print("[DONE] pick and place completed")

            elif state == "done":
                arm_target = rest_pose.copy()

            data.ctrl[act_forward] = float(clamp(fwd_cmd, -1.0, 1.0))
            data.ctrl[act_turn] = float(clamp(turn_cmd, -1.0, 1.0))

            dt = float(model.opt.timestep)
            for i in range(3):
                q_now = float(data.qpos[arm_qadr[i]])
                if i == 0:
                    q_err = wrap_pi(float(arm_target[i] - q_now))
                else:
                    q_err = float(arm_target[i] - q_now)
                dq = clamp(q_err, -arm_slew[i] * dt, arm_slew[i] * dt)
                data.qpos[arm_qadr[i]] = q_now + dq
                data.qvel[arm_dadr[i]] = 0.0

            if picked:
                ee_pos = np.array(data.site_xpos[ee_sid], dtype=float)
                hold_pos = ee_pos + np.array([0.0, 0.0, -0.028], dtype=float)
                data.qpos[cube_qadr : cube_qadr + 3] = hold_pos
                data.qpos[cube_qadr + 3 : cube_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                data.qvel[cube_dadr : cube_dadr + 6] = 0.0

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(0.001)


if __name__ == "__main__":
    main()
