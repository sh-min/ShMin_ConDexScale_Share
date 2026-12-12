"""Two-Panda kinematic replay of the recorded tabletop and leg motions, in one fixed cell."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

PLANNING = Path(__file__).resolve().parents[1] / "planning"
sys.path.insert(0, str(PLANNING / "scripts"))
from s2_panda_reach import PandaReach, MAX_JAW_OPENING_M
from s2_gripper_clearance import EndpointClearance, _Geometry, _Placed
from grasp import load_mesh

ASSETS = PLANNING / "assets"
SIDES = ("left", "right")
XYZ_TOL_M = .001
AXIS_TOL_DEG = 2.
ROLLS_DEG = (0, 90, -90, 180)
SCOPE = (
    "Two Panda arms with native Robotiq 2F-85 geometry. Each segment starts already grasping, "
    "tracks the VR part frames from approach to the first frame at or after the recorded seat "
    "(or to release if seating was not recorded), and ends independently. Fixed rigid part-to-TCP "
    "transforms, first learned anchor with a geometrically admissible opposing pad on each part, "
    "one fixed cell and hand-to-arm mapping across segments. Sampled arm/arm and robot/identified-mesh "
    "interference, pad contact and per-joint velocity. Elevated mounts are represented by cylindrical pedestals. "
    "No arm self-collision, floor, fixtures, remaining desk parts, between-frame collision, "
    "handoff motion, contact dynamics, insertion forces, torque, release or weld simulation."
)


def _matrix(rotation, position):
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = position
    return out


def _pose(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (7,) or not np.all(np.isfinite(value)) or abs(np.linalg.norm(value[3:]) - 1) > .01:
        raise ValueError("Expected a finite RH metre position and unit xyzw quaternion")
    return _matrix(Rotation.from_quat(value[3:]).as_matrix(), value[:3])


def _packed(transform):
    return np.r_[transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat()].tolist()


def _cell(episode, calibration):
    if calibration is None:
        # One translation per episode. Neither the target socket nor the insertion outcome
        # enters the placement of the two pedestals.
        segment = episode["insertions"][0]
        start = _pose(segment["frames"][0]["poses"][segment["top_part"]])
        transform = _matrix(np.eye(3), np.array([0, 0, .50]) - start[:3, 3])
        spec = {"left": {"position_m": [0., .48, 0.], "yaw_deg": -90.},
                "right": {"position_m": [0., -.48, 0.], "yaw_deg": 90.}}
        mode = "virtual_fixture_first_approach_tabletop_at_0_0_0.50_m"
    else:
        transform = _pose(calibration["world_from_demo"])
        spec = calibration["mounts"]
        mode = "user_supplied_fixed_registration"
    if set(spec) != set(SIDES):
        raise ValueError("Provide exactly left and right Panda mounts")
    arms = {}
    for side, mount in spec.items():
        xyz = np.asarray(mount["position_m"], dtype=float)
        yaw = float(mount["yaw_deg"])
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not np.isfinite(yaw):
            raise ValueError(f"Invalid {side} Panda mount")
        arms[side] = {"base_xyz_m": xyz.tolist(), "base_yaw_rad": float(np.deg2rad(yaw))}
    return transform, arms, {"mode": mode, "world_from_demo": _packed(transform), "mounts": spec}


def _tcp_frames(grasp, world_from_part, mount):
    pads = np.asarray(grasp["pad_points_part_m"], dtype=float)
    width = float(grasp["jaw_width_m"])
    if pads.shape != (2, 3) or not 0 < width <= MAX_JAW_OPENING_M or not np.isclose(
            np.linalg.norm(pads[1] - pads[0]), width, atol=1e-7):
        raise ValueError("Inconsistent or out-of-range jaw geometry")
    mid = pads.mean(axis=0)
    axis = (pads[1] - pads[0]) / width
    base_local = world_from_part[:3, :3].T @ (np.asarray(mount["base_xyz_m"]) - world_from_part[:3, 3])
    toward = mid - base_local
    z0 = toward - np.dot(toward, axis) * axis
    if np.linalg.norm(z0) < 1e-8:
        fallback = np.eye(3)[np.argmin(abs(axis))]
        z0 = fallback - np.dot(fallback, axis) * axis
    z0 /= np.linalg.norm(z0)
    for roll in ROLLS_DEG:
        z = Rotation.from_rotvec(axis * np.deg2rad(roll)).apply(z0)
        for sign in (1, -1):
            y = sign * axis
            yield _matrix(np.column_stack((np.cross(y, z), y, z)), mid), roll, sign


def _solve(robot, mount, width, target, seed=None):
    return robot.solve(target[:3, 3], **mount, tool="G", width_m=width,
                       approach=target[:3, 2], closing_axis=target[:3, 1], q_seed=seed,
                       position_tol_m=XYZ_TOL_M, direction_tol_deg=AXIS_TOL_DEG)


def _achieved_part(ik, part_tcp):
    y = np.asarray(ik["actual_jaw_axis"])
    z = np.asarray(ik["actual_approach"])
    return _matrix(np.column_stack((np.cross(y, z), y, z)), ik["actual_tcp_m"]) @ np.linalg.inv(part_tcp)


@lru_cache(maxsize=16)
def _part_geometry(path, scale):
    return _Geometry(load_mesh(path, scale))


def _collision_geometry(episode, segment, reports, mesh_dir):
    parts = {part: _part_geometry(str(report["mesh_path"]), float(report["component_scale"]))
             for part, report in reports.items()}
    socket = segment["socket"]
    if mesh_dir is not None:
        meta = episode["parts"][socket]
        mesh = Path(mesh_dir) / (meta["mesh_name"] + ".obj")
        if mesh.is_file():
            parts[socket] = _part_geometry(str(mesh.resolve()), float(meta["scale"]))
    return parts


def _parts_at(checker, geometry, poses):
    checker.parts = {part: _Placed(part, model, poses[part]) for part, model in geometry.items()}


def _frame_poses(segment, frame, registration):
    return {p: registration @ _pose(frame["poses"][p])
            for p in (segment["top_part"], segment["leg"], segment["socket"])}


def _initial_configuration(robot, checker, side_to_part, grasp, poses):
    # Cache candidates per side. Check inter-arm collisions only once each arm has a
    # solution clear of the parts, and keep one fixed jaw orientation for the trajectory.
    cache = {side: [] for side in SIDES}
    reasons = Counter()

    def options(side):
        yield from cache[side]
        for tf, roll, sign in iterators[side]:
            part = side_to_part[side]
            width = grasp[part]["jaw_width_m"]
            ik = _solve(robot, checker.arms[side], width, poses[part] @ tf)
            if not ik["passed"]:
                reasons[side + ":" + ik["reason"]] += 1
                continue
            arm = checker.arm(side, ik, width)
            if not checker.check_arm(arm)["passed"]:
                reasons[side + ":robot_object_or_pad"] += 1
                continue
            item = (tf, roll, sign, ik, arm)
            cache[side].append(item)
            yield item

    iterators = {side: _tcp_frames(grasp[part], poses[part], checker.arms[side])
                 for side, part in side_to_part.items()}
    for left in options("left"):
        for right in options("right"):
            if checker.check(left[-1], right[-1])["passed"]:
                return {"left": left, "right": right}, dict(reasons)
            reasons["inter_arm_collision"] += 1
    return None, dict(reasons)


def _pair_geometry(leg, socket, leg_anchor, hole_anchor):
    peg = leg @ leg_anchor
    hole = socket @ hole_anchor
    # Unreal aligns the connector's forward axis (+X) with the opposite forward
    # axis on its mate, including when the UE transforms are reflected into RH.
    cosine = np.clip(peg[:3, 0] @ -hole[:3, 0], -1., 1.)
    hole_up = hole[:3, 2] - peg[:3, 0] * np.dot(peg[:3, 0], hole[:3, 2])
    length = np.linalg.norm(hole_up)
    roll = (float(np.rad2deg(np.arccos(np.clip(peg[:3, 2] @ hole_up / length, -1., 1.))))
            if length > 1e-8 else None)
    return {"distance_m": float(np.linalg.norm(peg[:3, 3] - hole[:3, 3])),
            "axis_deg": float(np.rad2deg(np.arccos(cosine))), "roll_deg": roll}


def _frames_to_seat(segment):
    unique = []
    previous = None
    seat_t = segment["seat_t_s"]
    for frame in segment["frames"]:
        st = frame["st_s"]
        if previous is not None and st < previous:
            raise ValueError("Recorded physics time moved backwards within an insertion")
        if previous == st:
            unique[-1] = frame
        else:
            unique.append(frame)
        previous = st
        if seat_t is not None and frame["t_s"] >= seat_t:
            break
    return unique


def _track_segment(robot, checker, episode, segment, reports, mesh_dir, registration, speed_limits):
    top, leg, socket = segment["top_part"], segment["leg"], segment["socket"]
    sides = {segment["holder_hand"]: top, segment["manipulator_hand"]: leg}
    if set(sides) != set(SIDES):
        raise ValueError("A tabletop and leg insertion must have two distinct observed hands")
    frames = _frames_to_seat(segment)
    result = {"number": segment["number"], "leg": leg, "socket": socket, "side_to_part": sides,
              "target_sample_count": len(frames), "samples": [], "seat": None}
    missing = {part: (reports.get(part) or {}).get("status", "missing_report")
               for part in (top, leg) if not (reports.get(part) or {}).get("selected")}
    if missing:
        return dict(result, status="no_grasp", reason=missing)
    grasp = {part: reports[part]["selected"] for part in (top, leg)}
    for side, part in sides.items():
        if grasp[part]["part"] != part or grasp[part]["hand"] != side:
            raise ValueError("Input grasp part or hand does not match its recorded insertion")
    result["learned_grasps"] = {part: {k: g[k] for k in ("anchor_point_index", "rank", "jaw_width_m")}
                                for part, g in grasp.items()}
    geometry = _collision_geometry(episode, segment, {p: reports[p] for p in grasp}, mesh_dir)
    result["collision_parts"] = list(geometry)
    start = _frame_poses(segment, frames[0], registration)
    top_socket = np.linalg.inv(start[top]) @ start[socket]
    leg_anchor = _pose(episode["parts"][leg]["anchors"]["PEG"])
    hole_anchor = _pose(episode["parts"][socket]["anchors"]["HOLE"])
    checker.grasp_targets = sides
    _parts_at(checker, geometry, start)
    configs, rejected = _initial_configuration(robot, checker, sides, grasp, start)
    if configs is None:
        return dict(result, status="initial_configuration_failed", reason=rejected)
    result["starting_orientation"] = {s: {"roll_deg": c[1], "pad_order_sign": c[2],
                                          "part_from_tcp": _packed(c[0])} for s, c in configs.items()}
    last = {}
    last_st = None
    max_speed = 0.
    for idx, frame in enumerate(frames):
        poses = _frame_poses(segment, frame, registration)
        state = {"t_s": frame["t_s"], "st_s": frame["st_s"], "arms": {},
                 "demo_pair_error": frame["pair_error"],
                 "demo_pair_from_recorded_poses": _pair_geometry(poses[leg], poses[socket], leg_anchor, hole_anchor)}
        result["samples"].append(state)
        arms, achieved, failures = {}, {}, []
        for side, part in sides.items():
            width = grasp[part]["jaw_width_m"]
            tf = configs[side][0]
            ik = (configs[side][3] if idx == 0 else
                  _solve(robot, checker.arms[side], width, poses[part] @ tf, last[side]))
            state["arms"][side] = {k: ik[k] for k in ("passed", "reason", "q_rad", "pos_err_m",
                                       "approach_err_deg", "jaw_axis_err_deg", "min_joint_margin_rad") if k in ik}
            state["arms"][side]["world_from_tcp_target"] = _packed(poses[part] @ tf)
            if not ik["passed"]:
                failures.append(side + ":" + ik["reason"])
                continue
            q = np.asarray(ik["q_rad"])
            if idx:
                ratio = float((np.abs(q - last[side]) / (frame["st_s"] - last_st) / speed_limits).max())
                state["arms"][side]["max_joint_speed_to_limit_ratio"] = ratio
                max_speed = max(max_speed, ratio)
                if ratio > 1.:
                    failures.append(side + ":joint_speed_exceeds_urdf_limit")
            last[side] = q
            arms[side] = checker.arm(side, ik, width)
            achieved[part] = _achieved_part(ik, tf)
            state["arms"][side]["fk_part_pose"] = _packed(achieved[part])
            state["arms"][side]["world_from_tcp_fk"] = _packed(achieved[part] @ tf)
        last_st = frame["st_s"]
        result["maximum_joint_speed_to_limit_ratio"] = max_speed
        if len(achieved) == 2:
            achieved[socket] = achieved[top] @ top_socket
            state["rigid_grasp_fk_pair"] = _pair_geometry(achieved[leg], achieved[socket], leg_anchor, hole_anchor)
            _parts_at(checker, geometry, achieved)
            clear = checker.check(arms["left"], arms["right"])
            state["collision_violations"] = clear["violations"]
            if not clear["passed"]:
                failures.append("robot_interference_or_pad_contact")
        if failures:
            return dict(result, status="trajectory_failed", reason=failures, first_failure_t_s=frame["t_s"])
    if segment["seat_t_s"] is None or frames[-1]["t_s"] < segment["seat_t_s"]:
        return dict(result, status="seat_reference_missing", reason="no_recorded_seat_frame_in_segment")
    pair = result["samples"][-1]["rigid_grasp_fk_pair"]
    limits = episode["seat_criteria"]
    distance_axis_ok = pair["distance_m"] <= limits["distance_m"] and pair["axis_deg"] <= limits["axis_deg"]
    roll_ok = not segment["roll_lock"] or (pair["roll_deg"] is not None and pair["roll_deg"] <= limits["roll_deg"])
    result["seat"] = {"demo_seat_t_s": segment["seat_t_s"], "sample_t_s": frames[-1]["t_s"],
                      "sample_delay_s": frames[-1]["t_s"] - segment["seat_t_s"],
                      "demo_pair_error": frames[-1]["pair_error"], "rigid_grasp_fk_pair": pair,
                      "distance_axis_within_seat_thresholds": distance_axis_ok,
                      "roll_lock": segment["roll_lock"],
                      "within_recorded_geometric_thresholds": distance_axis_ok and roll_ok}
    return dict(result, status="kinematically_feasible")


def plan_insertions(episode, grasps, cell=None, *, mesh_dir=None):
    """Run independent two-arm kinematic checks; the return value contains no physics success flag."""
    if not episode["insertions"]:
        raise ValueError("The episode has no insertion segments")
    transform, arms, registration = _cell(episode, cell)
    robot = PandaReach(ASSETS / "panda.urdf", ASSETS / "spherical_tip.urdf", ASSETS / "2f85.xml")
    limits = {j.get("name"): float(j.find("limit").get("velocity"))
              for j in ET.parse(ASSETS / "panda.urdf").findall("joint") if j.get("type") == "revolute"}
    velocity = np.array([limits[name] for name in robot.joint_names])
    checker = EndpointClearance(robot, {"arms": arms}, placed_parts={}, grasp_targets={})
    insertions = [_track_segment(robot, checker, episode, segment, grasps.get(str(segment["number"]), {}),
                                 mesh_dir, transform, velocity) for segment in episode["insertions"]]
    feasible = sum(s["status"] == "kinematically_feasible" for s in insertions)
    aligned = sum(bool(s["seat"] and s["seat"]["within_recorded_geometric_thresholds"]) for s in insertions)
    return {"status": "kinematic_replay_complete" if feasible == len(insertions) else "kinematic_replay_incomplete",
            "scope": SCOPE, "cell": registration, "seat_criteria_recorded": episode["seat_criteria"],
            "ik_position_tol_m": XYZ_TOL_M, "ik_direction_tol_deg": AXIS_TOL_DEG,
            "per_joint_velocity_limit_rad_s": velocity.tolist(), "candidate_rolls_deg": list(ROLLS_DEG),
            "summary": {"insertions_total": len(insertions), "insertions_kinematically_feasible": feasible,
                        "insertions_with_kinematic_seat_alignment": aligned}, "insertions": insertions}
