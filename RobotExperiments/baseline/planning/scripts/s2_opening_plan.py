"""Follow the recorded S2 hinge coordinates with both Robotiq grasps established."""

import json
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from locations import ASSETS, DATA
from s2_gripper_clearance import EndpointClearance, _Placed, _pose
from s2_panda_reach import PandaReach

ROLES = ("right_base", "left_lid")


def read_opening_frames():
    motion = json.loads((DATA / "opening_frames.json").read_text())
    return motion["frames"], motion["joint"]


def recorded_pose(row, part):
    p = np.asarray(row["parts"][part])
    return _pose(Rotation.from_quat(p[3:] * [-1, 1, -1, 1]).as_matrix(), p[:3]*[0.01, -0.01, 0.01])


def pose_json(matrix):
    return {"position_world_m": matrix[:3, 3].tolist(),
            "orientation_world_xyzw": Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()}


def make_plan(report):
    if report["status"] != "endpoint_clear":
        raise ValueError("Need two established gripper poses with a clear start")
    frames, joint = read_opening_frames()
    reg = report["registration"]
    align = _pose(Rotation.from_quat(reg["vr_world_to_robot_world_xyzw"]).as_matrix(),
                  reg["vr_world_to_robot_world_translation_m"])
    base = align @ recorded_pose(frames[0], "base")
    lid_start = align @ recorded_pose(frames[0], "lid")
    scale = report["observation"]["part_poses"]["base"]["component_scale"]
    pivot = base[:3, 3] + base[:3, :3] @ (np.asarray(joint["origin_cm"]) * scale * .01)
    axis = base[:3, :3] @ np.asarray(joint["axis"], float)
    axis /= np.linalg.norm(axis)
    robot = PandaReach(ASSETS/"panda.urdf", ASSETS/"spherical_tip.urdf", ASSETS/"2f85.xml")
    checker = EndpointClearance(robot, report)
    initial = {role: report["arms"][role]["jaw_test"] for role in ROLES}
    body = checker.arm("right_base", initial["right_base"]["selected_ik"], initial["right_base"]["width_m"])
    mount = {}
    for role in ROLES:
        arm = report["arms"][role]
        mount[role] = _pose(Rotation.from_euler("z", arm["base_yaw_rad"]).as_matrix(), arm["base_xyz_m"])
    lid = initial["left_lid"]
    previous = lid["selected_ik"]
    base_q = initial["right_base"]["selected_ik"]["q_rad"]
    samples = []
    for i, record in enumerate(frames):
        angle = record["joints"]["lid"]
        turn = Rotation.from_rotvec(axis * (angle - frames[0]["joints"]["lid"]))
        motion = _pose(turn.as_matrix(), pivot - turn.apply(pivot))
        lid_pose = motion @ lid_start
        # Remove real hand movement of the base before comparing the independent recorded lid pose.
        measured_lid = base @ np.linalg.inv(recorded_pose(record, "base")) @ recorded_pose(record, "lid")
        err = np.linalg.inv(lid_pose) @ measured_lid
        pads = turn.apply(np.asarray(lid["pads_robot_world_m"]) - pivot) + pivot
        if i:
            arm = report["arms"]["left_lid"]
            previous = robot.solve(pads.mean(axis=0), base_xyz_m=arm["base_xyz_m"], base_yaw_rad=arm["base_yaw_rad"],
                                   tool="G", approach=turn.apply(lid["selected_ik"]["actual_approach"]),
                                   closing_axis=turn.apply(lid["selected_ik"]["actual_jaw_axis"]),
                                   width_m=lid["width_m"], q_seed=previous["q_rad"])
        qs = {"right_base": base_q, "left_lid": previous["q_rad"]}
        flange = {role: pose_json(robot._fk(qs[role], mount[role], np.eye(4))[0]) for role in ROLES}
        if previous["passed"]:
            # The moving lid invalidates cached collision checks on the held body arm.
            checker.parts["lid"] = _Placed("lid", checker.parts["lid"].geometry, lid_pose)
            body.individual.clear()
            collision = checker.check(body, checker.arm("left_lid", previous, lid["width_m"]))
            violations = collision["violations"]
        else:
            violations = None
        sample = {"t_s": record["st"] - frames[0]["st"], "vr_st_s": record["st"], "vr_t_s": record["t"],
                  "hinge_angle_rad": angle, "q_rad": qs, "flange_poses": flange,
                  "part_poses": {"base": pose_json(base), "lid": pose_json(lid_pose)},
                  "pads_world_m": {"right_base": initial["right_base"]["pads_robot_world_m"], "left_lid": pads.tolist()},
                  "ik_passed": previous["passed"], "position_error_m": previous["pos_err_m"],
                  "direction_error_deg": max(previous["approach_err_deg"], previous["jaw_axis_err_deg"]),
                  "min_joint_margin_rad": previous["min_joint_margin_rad"],
                  "collision_violations": violations,
                  "registered_vr_pose_error_m": float(np.linalg.norm(err[:3, 3])),
                  "registered_vr_pose_error_deg": np.rad2deg(Rotation.from_matrix(err[:3, :3]).magnitude())}
        samples.append(sample)
    velocity_limits = {j.get("name"): float(j.find("limit").get("velocity"))
                       for j in ElementTree.parse(ASSETS/"panda.urdf").findall("joint") if j.get("type") == "revolute"}
    q = np.array([s["q_rad"]["left_lid"] for s in samples])
    dt = np.diff([s["t_s"] for s in samples])
    velocity_ratio = np.abs(np.diff(q, axis=0) / dt[:, None]) / [velocity_limits[n] for n in robot.joint_names]
    time_scale = max(1., float(velocity_ratio.max()))
    for s in samples:
        s["velocity_limited_t_s"] = s["t_s"] * time_scale
    summary = {"sample_count": len(samples), "num_ik_passed": sum(s["ik_passed"] for s in samples),
               "num_collision_clear": sum(s["collision_violations"] == [] for s in samples),
               "max_pos_error_m": max(s["position_error_m"] for s in samples),
               "max_axis_error_deg": max(s["direction_error_deg"] for s in samples),
               "max_registered_vr_pose_error_m": max(s["registered_vr_pose_error_m"] for s in samples),
               "max_registered_vr_pose_error_deg": max(s["registered_vr_pose_error_deg"] for s in samples),
               "max_sampled_joint_step_rad": float(abs(np.diff(q, axis=0)).max()),
               "max_sampled_joint_velocity_ratio_at_vr_speed": float(velocity_ratio.max()),
               "time_scale_for_joint_velocity_limits": time_scale, "duration_s": samples[-1]["t_s"]}
    return {"source": "S2 actual open_start to open_done frames", "frame": "registered right-handed robot world, meters",
            "body_mode": "fixed at open_start", "hinge_axis_world": axis.tolist(), "hinge_origin_world_m": pivot.tolist(),
            "hinge": joint, "summary": summary, "samples": samples}
