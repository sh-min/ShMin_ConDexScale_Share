"""Add the reference Panda point tool to the existing, fixed S2 two-gripper opening path."""

import hashlib
import json
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from s2_gripper_clearance import EndpointClearance, _Geometry, _Placed, _distance, _intersects, _pose
from locations import MASSES
from s2_opening_plan import ASSETS, ROLES
from s2_panda_reach import PandaReach, _origin


def support_point(parts, grip, radius):
    base = parts["base"]
    centers = {name: p.origin + p.rotation @ p.geometry.mesh.center_mass for name, p in parts.items()}
    com = sum(MASSES[name] * center for name, center in centers.items()) / sum(MASSES.values())
    mesh = base.geometry.mesh
    bottom_z = mesh.bounds[0, 2]
    bottom = np.all(np.isclose(mesh.triangles[:, :, 2], bottom_z, atol=1e-8), axis=1) & (mesh.face_normals[:, 2] < -.99999)
    hull = ConvexHull(mesh.triangles[bottom, :, :2].reshape(-1, 2))
    if not np.isclose(hull.volume, mesh.area_faces[bottom].sum(), atol=1e-9):
        raise ValueError("The S2 underside is not a filled convex planar footprint")
    # Map a vertical force line through a robot-world XY position to the bottom plane.
    plane_origin = base.origin + base.rotation[:, 2] * bottom_z
    inward = base.rotation[:, 2]
    def project(xy):
        z = plane_origin[2] - np.dot(xy - plane_origin[:2], inward[:2]) / inward[2]
        return (np.r_[xy, z] - base.origin) @ base.rotation

    projected = project(com[:2])[:2]
    equal_load_xy = 2 * com[:2] - grip[:2]
    delta = project(equal_load_xy)[:2] - projected
    normal, offset = hull.equations[:, :2], hull.equations[:, 2]
    room = -(normal @ projected + offset) - radius
    if np.min(room) < 0:
        raise ValueError("Initial load projection lacks a tip-radius edge margin")
    slopes = normal @ delta
    t = min(1., np.min(room[slopes > 0] / slopes[slopes > 0])) if np.any(slopes > 0) else 1.
    interior = np.r_[projected + t * delta, bottom_z]
    target = base.rotation @ interior + base.origin
    # The first upward intersection must be the proposed point on a downward-facing CAD triangle.
    ray = np.r_[target[:2], base.lower[2] - radius]
    hits, _, triangles = mesh.ray.intersects_location([(ray - base.origin) @ base.rotation], [[0, 0, 1] @ base.rotation])
    hits_world = hits @ base.rotation.T + base.origin
    first = int(hits_world[:, 2].argmin())
    if not bottom[triangles[first]] or np.linalg.norm(hits_world[first] - target) > 1e-6:
        raise ValueError("Proposed point is not the first underside triangle hit")
    inward = -base.rotation @ mesh.face_normals[triangles[first]]
    return target, inward, {
        "contact_source": "Synthesized point on the S2 CAD underside. The VR trajectory supplies the gripper contacts and opening motion. The separate free_box_lid task supplies the physical point arm, tool, mount and nominal preload.",
        "method": "Use the open_start base+lid CoM and right-base jaw midpoint. Mirror that midpoint across the horizontal CoM for equal nominal vertical reactions. Clip the mirrored point along the same line to the planar underside footprint inset by one sphere radius; verify on original S2 triangles.",
        "assumptions": "Simple two-vertical-force balance at open_start. Ignores gripper moments, tilt/friction, force from the moving lid gripper, transient loads and contact compliance. Force sharing in replay must be measured.",
        "mass_source": "S2 scenario masses and uniform-density part CAD centroids, identical to s2_opening_physics.py",
        "part_masses_kg": MASSES, "part_com_world_m": {k: v.tolist() for k, v in centers.items()},
        "combined_com_world_m": com.tolist(), "right_base_grasp_world_m": grip.tolist(),
        "unconstrained_equal_load_xy_m": equal_load_xy.tolist(),
        "bottom_triangle_index_in_loaded_mesh": int(triangles[first]), "contact_part_m": interior.tolist(),
        "edge_clearance_m": float(np.min(-(normal @ interior[:2] + offset))),
        "nominal_point_vertical_load_fraction": float(1 / (1 + t))
    }


def tool_geometry():
    src = ET.parse(ASSETS / "spherical_tip.urdf")
    shaft = src.find(".//link[@name='extension']/collision")
    spec = shaft.find("geometry/cylinder")
    radius = float(src.find(".//link[@name='tool']/collision/geometry/sphere").get("radius"))
    return (radius, _origin(src.find(".//joint[@name='tool_mount']")), _origin(shaft),
            _Geometry(trimesh.creation.cylinder(radius=float(spec.get("radius")), height=float(spec.get("length")), sections=96)))


def point_arm(robot, arm, q, checker, shaft_frame, shaft):
    transform = _pose(Rotation.from_euler("z", arm["robot_yaw"]).as_matrix(), arm["robot_base"])
    links = [_Placed("arm1/link0", checker.link_geometry[0], transform)]
    for i, angle in enumerate(q):
        transform = transform @ robot.origins[i] @ _pose(Rotation.from_rotvec(angle * robot.axes[i]).as_matrix(), [0, 0, 0])
        links.append(_Placed(f"arm1/link{i+1}", checker.link_geometry[i+1], transform))
    flange = transform @ robot.fixed_tail
    links.append(_Placed("arm1/extension", shaft, flange @ shaft_frame))
    return flange, links


def sphere_gap(center, radius, placed):
    local_center = (center - placed.origin) @ placed.rotation
    _, distances, _ = placed.geometry.mesh.nearest.on_surface([local_center])
    if placed.geometry.closed and np.all(center > placed.lower) and np.all(center < placed.upper):
        if placed.geometry.mesh.contains([local_center])[0]:
            return -float(distances[0]) - radius
    return float(distances[0]) - radius


def nearest_pair(links, others, center=None, radius=None):
    # Bounds only prune pairs which cannot improve the current minimum.
    pairs = []
    for b in others:
        for a in links:
            gap = np.maximum(0., np.maximum(a.lower - b.upper, b.lower - a.upper))
            pairs.append((np.linalg.norm(gap), a, b))
        if center is not None:
            gap = np.maximum(0., np.maximum(center - b.upper, b.lower - center))
            pairs.append((max(0., np.linalg.norm(gap) - radius), None, b))
    best, names = np.inf, []
    for bound, a, b in sorted(pairs, key=lambda row: row[0]):
        if bound > max(0., best):
            break
        if a is None:
            distance = sphere_gap(center, radius, b)
        else:
            distance = 0. if _intersects(a, b) else _distance(a, b)
        if distance < best:
            best, names = distance, [a.name if a else "arm1/sphere", b.name]
    return {"gap_m": float(best), "pair": names}


def plan_support(directory, learned_contact=None):
    source = directory / "opening_plan.json"
    source_bytes = source.read_bytes()
    plan = json.loads(source_bytes)
    reach = json.loads((directory / "reach_two_grippers.json").read_text())
    arm, = (a for a in json.loads((ASSETS / "free_box_lid.json").read_text())["arms"] if a["group_id"] == "base_support")
    if arm["id"] in {a["physical_arm"] for a in reach["arms"].values()}:
        raise ValueError("The point arm is already assigned to a gripper")
    robot = PandaReach(ASSETS / "panda.urdf", ASSETS / "spherical_tip.urdf", ASSETS / "2f85.xml")
    checker = EndpointClearance(robot, reach)
    radius, center_frame, shaft_frame, shaft = tool_geometry()
    samples = plan["samples"]
    if learned_contact is None:
        grip = np.mean(samples[0]["pads_world_m"]["right_base"], axis=0)
        target, inward, selection = support_point(checker.parts, grip, radius)
    else:
        target = np.asarray(learned_contact["contact_world_m"])
        inward = np.asarray(learned_contact["inward_world"])
        selection = learned_contact
    ik = robot.solve(target, base_xyz_m=arm["robot_base"], base_yaw_rad=arm["robot_yaw"],
                     tool="P", approach=inward, q_seed=arm["q_seed"], position_tol_m=.00025, direction_tol_deg=.25)
    if not ik["passed"]:
        raise ValueError(f"No valid point-tool IK for the selected target: {ik}")
    flange, links = point_arm(robot, arm, ik["q_rad"], checker, shaft_frame, shaft)
    center = (flange @ center_frame)[:3, 3]
    static_base = checker.parts["base"]
    base_gap = sphere_gap(center, radius, static_base)
    structural_gap = nearest_pair(links, [static_base])
    # Adjacent joints and the rigid tool interfaces deliberately share volume.
    # Check every other pair on this stationary arm once, including sphere-to-link7.
    self_gaps = [nearest_pair([a], links[i + 2:]) for i, a in enumerate(links[:-2])]
    self_gaps += [nearest_pair([], links[:-1], center, radius)]
    self_clearance = min(self_gaps, key=lambda row: row["gap_m"])
    floor = min(float((p.geometry.mesh.vertices @ p.rotation.T + p.origin)[:, 2].min()) for p in links[1:])
    floor = min(floor, center[2] - radius)
    arm_width = {role: reach["arms"][role]["jaw_test"]["width_m"] for role in ROLES}
    fixed_grip_q = samples[0]["q_rad"]["right_base"]
    held_gripper = checker.arm("right_base", {"passed": True, "q_rad": fixed_grip_q}, arm_width["right_base"])
    right_gap = nearest_pair(links, held_gripper.collision_links(), center, radius)
    rows = []
    for s in samples:
        if (s["q_rad"]["right_base"] != fixed_grip_q or s["part_poses"]["base"] != samples[0]["part_poses"]["base"]):
            raise ValueError("This point-support plan assumes the right grasp and the planned base stay fixed")
        if not s["ik_passed"] or s["collision_violations"] != []:
            raise ValueError("Input two-gripper trajectory did not pass its independent checks")
        pose = s["part_poses"]["lid"]
        lid = _Placed("lid", checker.parts["lid"].geometry,
                      _pose(Rotation.from_quat(pose["orientation_world_xyzw"]).as_matrix(), pose["position_world_m"]))
        moving = checker.arm("left_lid", {"passed": True, "q_rad": s["q_rad"]["left_lid"]}, arm_width["left_lid"])
        lid_gap = nearest_pair(links, [lid], center, radius)
        left_gap = nearest_pair(links, moving.collision_links(), center, radius)
        clear = (abs(base_gap) <= .00025 and min(structural_gap["gap_m"], right_gap["gap_m"],
                                                   left_gap["gap_m"], lid_gap["gap_m"], self_clearance["gap_m"], floor) > 0.)
        rows.append({"t_s": s["t_s"], "passed": bool(clear), "lid": lid_gap, "left_lid_gripper_arm": left_gap})
    support = {
        "physical_arm": arm["id"], "group_id": arm["group_id"], "tool": "P",
        "base_xyz_m": arm["robot_base"], "base_yaw_rad": arm["robot_yaw"],
        "q_rad": ik["q_rad"], "contact_world_m": target.tolist(), "actual_tcp_world_m": ik["actual_tcp_m"],
        "sphere_center_world_m": center.tolist(), "sphere_radius_m": radius,
        "inward_world": inward.tolist(), "outward_world": (-inward).tolist(),
        "flange_position_world_m": flange[:3, 3].tolist(),
        "flange_orientation_world_xyzw": Rotation.from_matrix(flange[:3, :3]).as_quat().tolist(),
        "nominal_flange_to_tcp_m": float(np.linalg.norm(robot.sphere[:3, 3])),
        "reference_contact_preload_m": arm["contact_preload_m"],
        "schedule": {"mode": "hold this single joint configuration throughout opening and hold", "t_s": [samples[0]["t_s"], samples[-1]["t_s"]]},
        "ik": ik}
    return {"source_two_gripper_plan": source.name, "source_two_gripper_plan_sha256": hashlib.sha256(source_bytes).hexdigest(),
            "frame": "registered robot world, meters", "selection": selection, "support": support,
            "summary": {"passed": all(r["passed"] for r in rows), "sample_count": len(rows),
                        "clear_count": sum(r["passed"] for r in rows), "signed_sphere_base_gap_m": base_gap,
                        "intended_touch_tolerance_m": .00025, "point_arm_structure_to_base": structural_gap,
                        "point_arm_to_right_base_gripper_arm": right_gap, "point_arm_to_floor_excluding_mount_m": float(floor),
                        "nonadjacent_point_arm_self_clearance": self_clearance,
                        "min_point_arm_to_left_lid_gripper_arm_m": min(r["left_lid_gripper_arm"]["gap_m"] for r in rows),
                        "min_point_arm_to_lid_m": min(r["lid"]["gap_m"] for r in rows)},
            "scope": "Nominal FK at recorded samples. Native Panda link 0–7 STL and 96-sided URDF shaft versus original S2 mesh triangles and both complete gripper arms (including pads and raised stand). Exact sphere center to closest triangle minus radius. Checks all nonadjacent point-arm link pairs, shaft against links 0–6 and sphere against links 0–7. Floor check excludes mounted link 0. Does not test the two gripper arms for self-collision, approach, between-sample sweeps, deflected dynamic poses or controller forces.",
            "samples": rows}
