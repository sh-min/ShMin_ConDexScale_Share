"""Diagnostic contact dynamics of wrist tools driven from recorded part poses."""
from pathlib import Path

import numpy as np

from physics import CollisionInputError, _trial
from robot import SIDES, _cell, _frames_to_seat, _packed, _pose, _tcp_frames


TCP_REFERENCE = "world_from_tcp_reference"


def run_preview_trial(episode, segment, reports, mesh_dir, collision_dir, *, on_frame, cell=None, fps=24,
                      tabletop_tool="gripper"):
    """Use learned gripper grasps and recorded motion in a floating-wrist diagnostic."""
    if tabletop_tool not in ("gripper", "tip"):
        raise ValueError(f"Unknown tabletop tool {tabletop_tool!r}")
    holder, manipulator = segment["holder_hand"], segment["manipulator_hand"]
    tip_side = holder if tabletop_tool == "tip" else None
    result = {"baseline": False, "mode": "diagnostic_recorded_wrist_contact_dynamics",
              "number": segment["number"], "leg": segment["leg"], "socket": segment["socket"],
              "source_scenario_id": episode["source_scenario_id"], "passed": None, "steps_completed": 0,
              "panda_kinematics_evaluated": False, "panda_link_collisions_evaluated": False,
              "scope": "Two force-driven floating wrists, original gripper pads and passive parts. "
                       "Wrist targets follow VR part poses with the selected learned grasps. "
                       "The contact result describes this diagnostic only."}
    sides = {holder: segment["top_part"], manipulator: segment["leg"]}
    if set(sides) != set(SIDES):
        raise ValueError("Expected distinct left and right observed hands")
    result["tools"] = {side: {"part": part, "tool": "tip" if side == tip_side else "gripper"}
                       for side, part in sides.items()}
    gripper_sides = {side: part for side, part in sides.items() if side != tip_side}
    if tip_side:
        result.update(mode="diagnostic_tip_supported_tabletop",
                      scope="One force-driven floating wrist pinches the leg at its learned grasp. "
                            "A second wrist supports the passive tabletop through frictional sphere contact. "
                            "Wrist targets follow recorded part motion.")
    missing = {part: (reports.get(part) or {}).get("status", "missing_report") for part in gripper_sides.values()
               if not (reports.get(part) or {}).get("selected")}
    if missing:
        return {**result, "status": "no_grasp", "reason": missing}

    frames = _frames_to_seat(segment)
    if len(frames) < 2:
        return {**result, "status": "reference_too_short", "reason": "Need two distinct recorded physics steps"}
    times = np.array([frame["st_s"] for frame in frames], dtype=float)
    if not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError("Expected finite, strictly increasing reference times")
    world_from_demo, mounts, registration = _cell(episode, cell)
    part_from_tcp = {}
    selected = {}
    for side, part in gripper_sides.items():
        report = reports[part]
        grasp = report["selected"]
        if (not report.get("net1_forward_executed") or not report.get("net2_forward_executed")
                or grasp["part"] != part or grasp["hand"] != side):
            raise ValueError(f"Expected the recorded hand's learned grasp for {part}")
        source = report["source"]
        if (source["case_id"], source["source_scenario_id"], source["insertion_number"]) != (
                episode["case_id"], episode["source_scenario_id"], segment["number"]):
            raise ValueError(f"{part}: grasp belongs to a different episode or insertion")
        world_from_part = world_from_demo @ _pose(frames[0]["poses"][part])
        # The first canonical approach is reproducible. No IK test, candidate search
        # or contact-result feedback is used to choose this virtual wrist orientation.
        tf, roll, sign = next(_tcp_frames(grasp, world_from_part, mounts[side]))
        part_from_tcp[side] = tf
        selected[part] = {"hand": side, "anchor_point_index": grasp["anchor_point_index"],
                          "rank": grasp["rank"], "jaw_width_m": grasp["jaw_width_m"],
                          "approach_roll_deg": roll, "pad_order_sign": sign, "part_from_tcp": _packed(tf)}
    if tip_side:
        from tabletop_tip import SupportTipInputError, plan_tabletop_tip

        try:
            tip_targets, support = plan_tabletop_tip(episode, segment, frames, Path(mesh_dir),
                                                    Path(collision_dir) if collision_dir else None, world_from_demo)
        except (SupportTipInputError, FileNotFoundError) as exc:
            return {**result, "status": "support_input_unavailable", "reason": str(exc)}
        support = {**support, "side": tip_side}
        result["support_tip"] = support
    samples = []
    for index, frame in enumerate(frames):
        arms = {}
        for side, part in gripper_sides.items():
            target = world_from_demo @ _pose(frame["poses"][part]) @ part_from_tcp[side]
            arms[side] = {TCP_REFERENCE: _packed(target)}
        if tip_side:
            arms[tip_side] = {TCP_REFERENCE: _packed(tip_targets[index])}
        samples.append({"st_s": float(frame["st_s"]), "arms": arms})
    reference_complete = segment["seat_t_s"] is not None and frames[-1]["t_s"] >= segment["seat_t_s"]
    result.update(cell=registration, learned_grasps=selected, reference_samples=len(samples),
                  reference_duration_s=float(times[-1] - times[0]), recorded_seat_reached=reference_complete)
    plan = {"side_to_part": sides, "samples": samples, "learned_grasps": selected}
    if tip_side:
        plan["support_tip"] = support
    try:
        measured = _trial(episode, segment, plan, world_from_demo, reports, Path(mesh_dir),
                          Path(collision_dir) if collision_dir else None, tcp_key=TCP_REFERENCE,
                          on_frame=on_frame, fps=fps)
    except CollisionInputError as exc:
        return {**result, "status": "collision_input_unavailable", "reason": str(exc)}
    result.update(measured)
    if not reference_complete and measured["status"] in {"failed", "passed"}:
        result.update(status="reference_incomplete", passed=None,
                      reason="The reference ended before a recorded seating event")
    return result
