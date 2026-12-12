"""Export exact Net2 material points for a certified Panda assignment at one keyframe."""

import numpy as np


def select_targets(frame, rows, registration):
    """Select the first assignment attaining the largest certified disturbance margin."""
    candidates = (
        (float(assignment["certificate"]["rho"]), i, row, assignment)
        for i, row in enumerate(rows)
        for assignment in (row.get("robot") or {}).get("assignments", [])
        if assignment["feasible"]
    )
    best = max(candidates, key=lambda candidate: candidate[0], default=None)
    report = {"frame": frame["name"], "tested_candidates": len(rows), "arms": []}
    if best is None:
        return {**report, "status": "no_passing_static_robot_assignment"}

    rho, index, row, assignment = best
    proposal = row["proposal"]
    if proposal["proposal_source"] != "frozen_condex_net1_net2":
        raise ValueError("Net2 material targets require native Net1/Net2 predictions")
    report.update(status=assignment["status"], tested_index=index, pair_rank=proposal["pair_rank"], rho=rho)
    for role, anchor, contact, arm, posture in zip(
            proposal["tool_roles"], proposal["anchors"], row["refinement"]["contacts"],
            assignment["arms"], assignment["postures"], strict=True):
        link = anchor["link"]
        if (link, anchor["kind"], arm) != (contact["link"], contact["kind"], posture["arm"]):
            raise ValueError("Assigned arm, role and target contact disagree")
        workcell_from_link = np.asarray(registration) @ np.asarray(frame["world_from_link"][link])
        R, t = workcell_from_link[:3, :3], workcell_from_link[:3, 3]
        is_gripper = contact["kind"] == "G"
        samples = [("pad_A" if is_gripper else "tip", anchor["model_contact"], contact["point_index"],
                    contact["position_local_m"], contact["normal_local"])]
        if is_gripper:
            samples.append(("pad_B", anchor["opposite_model_contact"], contact["opposite_point_index"],
                            contact["opposite_pad_local_m"], anchor["opposite_normal_local"]))
        contacts = []
        for face, learned, point_id, local, normal in samples:
            if learned["point_index"] != point_id or learned["part"] != link:
                raise ValueError("A certified material contact differs from its Net2 surface sample")
            contacts.append({
                "contact": face, "net2_point_index": int(point_id),
                "position_part_m": local, "outward_normal_part": normal,
                "position_workcell_m": (R @ local + t).tolist(),
                "outward_normal_workcell": (R @ normal).tolist(),
            })
        report["arms"].append({"arm": arm, "role": role, "link": link, "material_contacts": contacts,
                               "tcp_pose_workcell": posture["tcp_world"]})
    return report
