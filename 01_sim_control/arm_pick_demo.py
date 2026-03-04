from __future__ import annotations

import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_SCENE = BASE_DIR / "_runtime_pick_scene.xml"


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def build_runtime_scene(cube_x: float = 1.1, cube_y: float = 0.30, cube_size: float = 0.03) -> None:
    xml = f"""<mujoco>
  <include file=\"stage.xml\"/>
  <include file=\"obstacles_autogen.xml\"/>
  <include file=\"car.xml\"/>

  <worldbody>
    <body name=\"pickup_cube\" pos=\"{cube_x:.4f} {cube_y:.4f} {cube_size:.4f}\">
      <freejoint name=\"pickup_cube_free\"/>
      <geom name=\"pickup_cube_geom\"
            type=\"box\"
            size=\"{cube_size:.4f} {cube_size:.4f} {cube_size:.4f}\"
            rgba=\"1 0.15 0.15 1\"
            mass=\"0.06\"
            friction=\"1.0 0.02 0.001\"
            contype=\"3\"
            conaffinity=\"3\"/>
      <site name=\"pickup_cube_label\" type=\"sphere\" pos=\"0 0 {cube_size:.4f}\" size=\"0.005\" rgba=\"1 1 1 1\"/>
    </body>
  </worldbody>

  <option timestep=\"0.002\"/>
  <visual>
    <global offwidth=\"1280\" offheight=\"720\"/>
  </visual>
</mujoco>
"""
    RUNTIME_SCENE.write_text(xml, encoding="utf-8")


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

    # Pick the branch with higher elbow point in shoulder r-z plane as elbow-up.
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


def main() -> None:
    build_runtime_scene()

    model = mujoco.MjModel.from_xml_path(str(RUNTIME_SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    act_forward = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "forward")
    act_turn = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "turn")
    car_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "car")
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pickup_cube")
    ee_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "arm_ee")
    cube_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pickup_cube_geom")
    ee_pad_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_ee_pad")
    if min(act_forward, act_turn, car_bid, cube_bid, ee_sid, cube_gid, ee_pad_gid) < 0:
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
    shoulder_h = 0.12  # arm_joint2 height in car frame after link1 shortened
    pickup_range = 0.24
    arm_slew = np.radians(np.array([120.0, 120.0, 140.0], dtype=float))
    rest_pose = np.radians(np.array([0.0, 35.0, -70.0], dtype=float))
    lift_pose = np.radians(np.array([0.0, 20.0, -60.0], dtype=float))
    arm_target = rest_pose.copy()

    state = "locate"
    state_enter_t = 0.0
    forward_sign = 1.0
    grasp_yaw = 0.0
    picked = False
    probe_start_pos = np.zeros(3, dtype=float)
    probe_start_yaw = 0.0
    nav_prev_dist = float("inf")
    nav_prev_t = 0.0
    unstick_until = 0.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        if hasattr(viewer, "opt") and hasattr(viewer.opt, "label"):
            try:
                viewer.opt.label = mujoco.mjtLabel.mjLABEL_SITE
            except Exception:
                pass

        print("[DEMO] started. states: locate -> probe -> navigate -> reach(contact) -> grasp -> lift")

        while viewer.is_running():
            car_pos = np.array(data.xpos[car_bid], dtype=float)
            cube_pos = np.array(data.xpos[cube_bid], dtype=float)
            ee_pos = np.array(data.site_xpos[ee_sid], dtype=float)
            car_yaw = body_yaw_from_xmat(np.array(data.xmat[car_bid], dtype=float))

            dx = float(cube_pos[0] - car_pos[0])
            dy = float(cube_pos[1] - car_pos[1])
            dist = math.hypot(dx, dy)
            ee_dist = float(np.linalg.norm(cube_pos - ee_pos))
            ee_touch_cube = geoms_in_contact(data, ee_pad_gid, cube_gid)
            heading = math.atan2(dy, dx)
            yaw_err = wrap_pi(heading - car_yaw)
            cvel = np.array(data.cvel[car_bid], dtype=float)
            speed = math.hypot(float(cvel[3]), float(cvel[4]))

            fwd_cmd = 0.0
            turn_cmd = 0.0

            sim_t = float(data.time)
            if state == "locate":
                print(f"[LOCATE] cube at ({cube_pos[0]:.3f}, {cube_pos[1]:.3f}, {cube_pos[2]:.3f})")
                probe_start_pos = car_pos.copy()
                probe_start_yaw = car_yaw
                state = "probe"
                state_enter_t = sim_t

            elif state == "probe":
                # Auto-detect base forward sign to avoid wrong actuator polarity assumptions.
                if (sim_t - state_enter_t) < 0.60:
                    fwd_cmd = 0.95
                    turn_cmd = 0.0
                else:
                    disp = car_pos - probe_start_pos
                    proj = float(disp[0] * math.cos(probe_start_yaw) + disp[1] * math.sin(probe_start_yaw))
                    if abs(proj) >= 0.008:
                        forward_sign = 1.0 if proj > 0.0 else -1.0
                    else:
                        forward_sign = 1.0
                        print("[PROBE] warning: tiny displacement, fallback forward_sign=+1")
                    print(f"[PROBE] proj={proj:.4f} -> forward_sign={forward_sign:+.0f}")
                    state = "navigate"
                    state_enter_t = sim_t
                    nav_prev_dist = dist
                    nav_prev_t = sim_t

            elif state == "navigate":
                # Small nonholonomic drive controller + anti-stuck recovery.
                if sim_t < unstick_until:
                    turn_cmd = 0.90 if yaw_err >= 0.0 else -0.90
                    fwd_cmd = 0.35 * forward_sign
                else:
                    if abs(yaw_err) > 0.30:
                        fwd_cmd = 0.0
                        turn_cmd = clamp(2.4 * yaw_err, -1.0, 1.0)
                    else:
                        fwd_cmd = clamp(1.35 * dist, 0.0, 1.0) * forward_sign
                        turn_cmd = clamp(1.30 * yaw_err, -0.80, 0.80)

                    # Detect and break out when the base is almost not moving.
                    if (sim_t - nav_prev_t) > 1.0:
                        progress = nav_prev_dist - dist
                        if progress < 0.015 and speed < 0.04:
                            unstick_until = sim_t + 0.90
                            print(
                                f"[NAV] stuck detected: progress={progress:.3f}, speed={speed:.3f}; "
                                f"recovery turn until t={unstick_until:.2f}"
                            )
                        nav_prev_dist = dist
                        nav_prev_t = sim_t

                # Stop when cube enters pickup radius, then switch to arm reach.
                if dist < pickup_range:
                    fwd_cmd = 0.0
                    turn_cmd = 0.0
                    state = "reach"
                    state_enter_t = sim_t
                    print("[NAV] cube in pickup range, start arm reach")

            elif state == "reach":
                fwd_cmd = 0.0
                turn_cmd = 0.0

                c = math.cos(-car_yaw)
                s = math.sin(-car_yaw)
                rel_x = c * dx - s * dy
                rel_y = s * dx + c * dy
                grasp_yaw = math.atan2(rel_y, rel_x)

                shoulder_z = float(car_pos[2] + shoulder_h)
                target_z = clamp(float(cube_pos[2] + 0.025), shoulder_z - 0.26, shoulder_z + 0.08)
                dz = target_z - shoulder_z
                r = clamp(math.hypot(rel_x, rel_y) - 0.010, 0.04, link2_len + link3_len - 0.015)
                q2, q3 = solve_ik_elbow_up(r, dz, link2_len, link3_len)

                arm_target[0] = grasp_yaw
                arm_target[1] = clamp(q2, math.radians(-90.0), math.radians(90.0))
                arm_target[2] = clamp(q3, math.radians(-120.0), math.radians(120.0))

                # Pick only after physical contact between end-effector pad and cube.
                if ee_touch_cube:
                    state = "grasp"
                    state_enter_t = sim_t
                    picked = True
                    print(f"[REACH] contact grasp trigger, ee_dist={ee_dist:.3f}")

            elif state == "grasp":
                fwd_cmd = 0.0
                turn_cmd = 0.0
                if (sim_t - state_enter_t) > 0.25:
                    state = "lift"
                    state_enter_t = sim_t
                    print("[GRASP] lifting")

            elif state == "lift":
                fwd_cmd = 0.0
                turn_cmd = 0.0
                arm_target[0] = grasp_yaw
                arm_target[1] = lift_pose[1]
                arm_target[2] = lift_pose[2]
                if (sim_t - state_enter_t) > 1.2:
                    state = "done"
                    print("[LIFT] done")

            elif state == "done":
                fwd_cmd = 0.0
                turn_cmd = 0.0
                arm_target[0] = grasp_yaw
                arm_target[1] = lift_pose[1]
                arm_target[2] = lift_pose[2]

            # Wheel commands.
            data.ctrl[act_forward] = float(clamp(fwd_cmd, -1.0, 1.0))
            data.ctrl[act_turn] = float(clamp(turn_cmd, -1.0, 1.0))

            # Kinematic arm motion (elbow-up branch) to avoid aggressive torque instability.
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

            # Attach cube to end-effector after grasp trigger.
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
