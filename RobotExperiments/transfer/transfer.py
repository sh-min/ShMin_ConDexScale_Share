"""Uniform geometric transfer of a recorded S2 episode with independent target loads."""

from copy import deepcopy

import numpy as np


def target_scene(source, scale, masses):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Target/source length ratio must be positive and finite")
    if masses is not None and (len(masses) != 2 or not np.isfinite(masses).all() or min(masses) <= 0):
        raise ValueError("Target masses must be two positive finite numbers in kg, base then lid")
    if scale != 1. and masses is None:
        raise ValueError("Supply --target-masses BASE_KG LID_KG when changing the object scale")
    if scale == 1. and masses is None:
        return source
    scene = deepcopy(source)
    desk = scene.get("task") == "assembly"
    for i, name in enumerate(("top", "leg") if desk else ("base", "lid")):
        link = scene["links"][name]
        for field in ("vertices_m", "points_m"):
            link[field] = (scale * np.array(link[field])).tolist()
        link["component_scale"] *= scale
        if masses is not None:
            link["mass_kg"] = masses[i]
    if desk:
        from desk import scale_components
        scale_components(scene,scale,masses)
    else:
        scene["hinge"]["origin_parent_m"] = (scale * np.array(scene["hinge"]["origin_parent_m"])).tolist()
    origin = np.array(scene["registration_reference"]["world_from_base"])[:3, 3]
    for frame in scene["keyframes"]:
        for link, pose in frame["world_from_link"].items():
            pose = np.array(pose)
            pose[:3, 3] = origin + scale * (pose[:3, 3] - origin)
            frame["world_from_link"][link] = pose.tolist()
            if desk:
                continue
            motion = frame["motion"][link]
            motion["linear_velocity_world_m_s"] = (scale * np.array(motion["linear_velocity_world_m_s"])).tolist()
        if desk:
            continue
        rel = np.array(frame["base_from_lid"])
        rel[:3, 3] *= scale
        frame["base_from_lid"] = rel.tolist()
        for observation in [frame, *frame["history"]]:
            for unit in observation["units"]:
                unit["points_m"] = (scale * np.array(unit["points_m"])).tolist()
        for contact in frame["other_contacts"]:
            contact["point_m"] = (scale * np.array(contact["point_m"])).tolist()
    scene["mass_source"] = "User-specified target link masses in kg"
    scene["source_to_target_scale"] = scale
    return scene


def transfer_proposal(proposal, source_result, target):
    """Keep material indices and surface normals. Reaction witnesses stay with their solve."""
    adjusted = source_result["contacts"] if source_result["feasible"] else proposal["anchors"]
    anchors = []
    for original, contact in zip(proposal["anchors"], adjusted, strict=True):
        link = target["links"][contact["link"]]
        j = contact["point_index"]
        anchor = dict(original, point_index=j, position_local_m=link["points_m"][j], normal_local=link["normals"][j])
        if "opposite_point_index" in original:
            other = original["opposite_point_index"]
            anchor.update(opposite_position_local_m=link["points_m"][other], opposite_normal_local=link["normals"][other])
        anchors.append(anchor)
    return {**proposal, "anchors": anchors}
