"""Transfer predicted S2 surface contacts to two 2F-85 jaws and a spherical Panda tool."""

import hashlib
import json
import tempfile
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from reach_geometry import approach_directions, wrist_distance_bound
from s2_gripper_clearance import EndpointClearance, _pose
from s2_opening_plan import ASSETS, DATA, ROLES, make_plan
from s2_panda_reach import MAX_JAW_OPENING_M, ROBOTIQ_MOUNT_ROTATION, PandaReach
from s2_point_support import nearest_pair, plan_support, point_arm, sphere_gap, tool_geometry


ALIGNMENT_DEG = 15.
SPHERE_TOL_M = .00025
MAX_TRAJECTORIES_PER_TARGET = 12
MAX_COMPATIBLE_TARGET_COMBINATIONS = 24


def dump(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def points_for(cand, part):
    p = np.array([t["position_part_m"] for t in cand["points"]], dtype=float)
    n = np.array([t["normal_part"] for t in cand["points"]], dtype=float)
    if p.shape != (3, 3) or n.shape != (3, 3) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(n)):
        raise ValueError("A ranked candidate must contain three finite surface points and normals")
    if not np.allclose(np.linalg.norm(n, axis=1), 1., atol=.001):
        raise ValueError("Predicted point cloud contains an invalid surface normal")
    _, gaps, _ = part.geometry.mesh.nearest.on_surface(p)
    if np.max(gaps) > 1e-5:
        raise ValueError(f"Point cloud and robot mesh frames disagree by {max(gaps):g} m")
    return p @ part.rotation.T + part.origin, n @ part.rotation.T


def jaw_test(a, b, normals):
    span = b - a
    width = float(np.linalg.norm(span))
    axis = span / width if width > 1e-8 else np.zeros(3)
    cosine = float(min(-axis @ normals[0], axis @ normals[1]))
    angle = float(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))))
    reasons = []
    if width <= 1e-8 or width > MAX_JAW_OPENING_M:
        reasons.append("jaw_width")
    if angle > ALIGNMENT_DEG:
        reasons.append("jaw_normals")
    return dict(pads_robot_world_m=[a.tolist(), b.tolist()], width_m=width,
                axis_robot_world=axis.tolist(), midpoint_robot_world_m=((a+b)/2).tolist(),
                worst_normal_error_deg=angle, reasons=reasons)


def prepare_options(candidates, part_name, checker, robot, point_arm, radius):
    part = checker.parts[part_name]
    records = []
    eligible = []
    for cand in candidates:
        xyz, normals = points_for(cand, part)
        choices = []
        for i, j in combinations(range(3), 2):
            k = 3-i-j
            jaw = jaw_test(xyz[i], xyz[j], normals[[i, j]])
            jaw.update(source="two_exact_Net2_selected_surface_samples",
                       learned_point_indices=[cand["points"][t]["point_index"] for t in (i, j)],
                       learned_triplet_slots=[i, j])
            reasons = list(jaw["reasons"])
            info = dict(jaw=jaw, rank=cand["rank"], partition_id=cand["partition_id"])
            if part_name == "base":
                inward = -normals[k]
                center = xyz[k] - radius*inward
                bound = wrist_distance_bound(robot, np.asarray(point_arm["robot_base"]), point_arm["robot_yaw"],
                                             xyz[k], inward)
                base_gap = sphere_gap(center, radius, part)
                lid_gap = sphere_gap(center, radius, checker.parts["lid"])
                if abs(base_gap) > SPHERE_TOL_M:
                    reasons.append("sphere_intersects_base_outside_contact")
                if lid_gap <= 0:
                    reasons.append("sphere_intersects_lid")
                if bound["excluded_even_with_tolerance"]:
                    reasons.append("point_wrist_unreachable_bound")
                info["point"] = dict(contact_source="exact_Net2_selected_base_surface_sample",
                                     triplet_slot=k, point_index=cand["points"][k]["point_index"],
                                     position_part_m=cand["points"][k]["position_part_m"],
                                     contact_world_m=xyz[k].tolist(), inward_world=inward.tolist(),
                                     nominal_sphere_base_gap_m=base_gap, nominal_sphere_lid_gap_m=lid_gap,
                                     wrist_distance_bound=bound)
            else:
                info["unused_lid_point_index"] = cand["points"][k]["point_index"]
            info["reasons"] = reasons
            choices.append(info)
            if not reasons:
                eligible.append(info)
        records.append(dict(rank=cand["rank"], partition_id=cand["partition_id"], tool_assignments=choices))
    return records, eligible


def mesh_pair(part, anchor, outward, point_index):
    """Keep the learned point and close the opposite pad on the first exit of the same solid."""
    mesh = part.geometry.mesh
    local = (anchor-part.origin) @ part.rotation
    inward = -outward @ part.rotation
    _, _, faces = mesh.nearest.on_surface([local])
    hits, _, hit_faces = mesh.ray.intersects_location([local + 1e-7*inward], [inward])
    if not len(hits):
        return {"reasons": ["no_opposing_surface"]}
    distance = (hits-local) @ inward
    good = np.where(distance > 1e-6)[0]
    if not len(good):
        return {"reasons": ["no_opposing_surface"]}
    hit = good[np.argmin(distance[good])]
    components = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
    if components[faces[0]] != components[hit_faces[hit]]:
        return {"reasons": ["different_mesh_component"]}
    other = part.rotation @ hits[hit] + part.origin
    jaw = jaw_test(anchor, other, [outward, part.rotation @ mesh.face_normals[hit_faces[hit]]])
    jaw.update(source="exact_Net2_anchor_and_first_mesh_opposing_face", learned_point_indices=[point_index],
               first_anchor_part_m=local.tolist(), opposing_point_part_m=hits[hit].tolist(),
               opposing_face_index=int(hit_faces[hit]))
    return jaw


def mesh_options(candidates, part_name, strict_records, checker):
    part = checker.parts[part_name]
    records, eligible, cache = [], [], {}
    for cand, strict in zip(candidates, strict_records, strict=True):
        xyz, normals = points_for(cand, part)
        choices = []
        ids = [x["point_index"] for x in cand["points"]]
        for j, idx in enumerate(ids):
            if idx not in cache:
                cache[idx] = mesh_pair(part, xyz[j], normals[j], idx)
            jaw = {**cache[idx], "learned_triplet_slots": [j]}
            dots = [opt["point"] for opt in strict["tool_assignments"] if opt["point"]["triplet_slot"] != j
                    ] if part_name == "base" else [None]
            for dot in dots:
                reasons = list(jaw["reasons"])
                option = {"rank":cand["rank"], "partition_id":cand["partition_id"], "jaw":jaw}
                if dot:
                    p = dot["triplet_slot"]
                    option["point"] = dot
                    strict_opt = next(t for t in strict["tool_assignments"] if t["point"] == dot)
                    reasons += [x for x in strict_opt["reasons"] if not x.startswith("jaw_")]
                    option["unused_base_point_indices"] = [ids[k] for k in range(3) if k not in (j,p)]
                else:
                    option["unused_lid_point_indices"] = [ids[k] for k in range(3) if k != j]
                option["reasons"] = reasons
                choices.append(option)
                if not reasons:
                    eligible.append(option)
        records.append({"rank":cand["rank"], "partition_id":cand["partition_id"], "tool_assignments":choices})
    return records, eligible


def configurations(robot, checker, role, jaw, placement, point_state, diagnostics, *,
                   roll_offsets=None, fixed_obstacles=()):
    axis = np.asarray(jaw["axis_robot_world"])
    center = np.asarray(jaw["midpoint_robot_world_m"])
    mount = placement["robot_base"]
    if role == "left_lid":
        start = -checker.parts["lid"].rotation[:, 2]
        first = start - axis*(axis @ start)
        if np.linalg.norm(first) > 1e-8:
            first /= np.linalg.norm(first)
        else:
            first = next(approach_directions(center, axis, np.asarray(mount)))[1]
    else:
        first = next(approach_directions(center, axis, np.asarray(mount)))[1]
    # Cover the whole roll range before refining the angular resolution.
    offsets = [0, 90, -90, 180, 45, -45, 135, -135, 75, -75, 105, -105] if roll_offsets is None else roll_offsets
    tool, _ = robot._pad_frame(jaw["width_m"])
    tcp_to_mount = np.linalg.inv(tool) @ _pose(ROBOTIQ_MOUNT_ROTATION, [0,0,0])
    for deg in offsets:
        direction = Rotation.from_rotvec(np.deg2rad(deg)*axis).apply(first)
        for sign in (1, -1):
            y = sign * axis
            tcp = _pose(np.column_stack([np.cross(y, direction), y, direction]), center)
            ideal = checker.place_gripper(role, tcp @ tcp_to_mount, jaw["width_m"])
            if not checker.check_arm(ideal)["passed"]:
                diagnostics["native_jaw_vs_object"] += 1
                continue
            if fixed_obstacles and nearest_pair(ideal.collision_links(), fixed_obstacles)["gap_m"] <= 0:
                diagnostics["native_jaw_vs_existing_arm_at_start"] += 1
                continue
            if point_state and nearest_pair(point_state[0], ideal.collision_links(),
                                            point_state[1], point_state[2])["gap_m"] <= 0:
                diagnostics["point_vs_native_jaw_at_start"] += 1
                continue
            ik = robot.solve(center, base_xyz_m=mount, base_yaw_rad=placement["robot_yaw"],
                             tool="G", approach=direction, closing_axis=sign*axis, width_m=jaw["width_m"],
                             q_seed=placement["q_seed"])
            if ik["passed"]:
                arm = checker.arm(role, ik, jaw["width_m"])
                if checker.check_arm(arm)["passed"]:
                    if point_state and nearest_pair(point_state[0], arm.collision_links(),
                                                    point_state[1], point_state[2])["gap_m"] <= 0:
                        diagnostics["point_vs_articulated_arm_at_start"] += 1
                        continue
                    yield dict(selected_ik=ik, approach_offset_deg=deg, pad_order_sign=sign), arm
                else:
                    diagnostics["articulated_arm_vs_object"] += 1
            else:
                diagnostics["IK_residual"] += 1


def replay_states(cache, key, create):
    if key not in cache:
        counts = Counter()
        cache[key] = ([], create(counts), counts)
    saved, generator, _ = cache[key]
    yield from saved
    for item in generator:
        saved.append(item)
        yield item


def execute_option(base, lid, original, robot, checker, placements, directory, point_state, two_only, cache):
    """Try the prescribed learned coordinates. Robot roll is free about the two jaw axes."""
    jaw_choices = (base["jaw"], lid["jaw"])
    p = None if two_only else base["point"]["point_index"]
    keys = [(r, tuple(j["learned_point_indices"]), p) for r, j in zip(ROLES, jaw_choices)]
    generators = [replay_states(cache,k,lambda counts, r=role, j=jaw, pl=placement:
                                configurations(robot, checker, r, j, pl, point_state, counts))
                  for k,role,jaw,placement in zip(keys, ROLES, jaw_choices, placements)]
    found = [[], []]
    active = {0, 1}
    rejections = Counter()
    trajectories = 0
    while active:
        for idx in (0, 1):
            if idx not in active:
                continue
            item = next(generators[idx], None)
            if item is None:
                active.remove(idx)
                if not found[idx]:
                    return None, {"stage": "no_clear_jaw_IK", "role": ROLES[idx],
                                  "rejected":dict(cache[keys[idx]][2])}
                continue
            found[idx].append(item)
            for partner in found[1-idx]:
                pair = (item, partner) if idx == 0 else (partner, item)
                result = checker.check(pair[0][1], pair[1][1])
                if not result["passed"]:
                    rejections["two_gripper_collision"] += 1
                    continue
                if trajectories >= MAX_TRAJECTORIES_PER_TARGET:
                    return None, {"stage":"trajectory_search_budget", "rejected":dict(rejections)}
                trajectories += 1
                report = {key: original[key] for key in ("observation", "registration", "arm_layout_source",
                          "jaw_geometry_source", "position_tolerance_m", "direction_tolerance_deg")}
                report.update(status="endpoint_clear", network_inference_executed=True, endpoint_check=result, arms={})
                for role, jaw, (conf, _) in zip(ROLES, jaw_choices, pair):
                    arm = original["arms"][role]
                    report["arms"][role] = {key: arm[key] for key in ("physical_arm", "base_xyz_m", "base_yaw_rad")}
                    report["arms"][role]["jaw_test"] = {**jaw, **conf}
                opening = make_plan(report)
                summ = opening["summary"]
                if (summ["num_collision_clear"] != summ["sample_count"] or summ["num_ik_passed"] != summ["sample_count"]
                        or summ["max_sampled_joint_velocity_ratio_at_vr_speed"] > 1.):
                    rejections["opening_path_or_speed"] += 1
                    continue
                with tempfile.TemporaryDirectory(dir=directory) as tmp_dir:
                    tmp = Path(tmp_dir)
                    dump(tmp/"reach_two_grippers.json", report)
                    dump(tmp/"opening_plan.json", opening)
                    if two_only:
                        for name in ("reach_two_grippers.json", "opening_plan.json"):
                            (tmp/name).replace(directory/name)
                        return {"opening_checks":summ}, None
                    try:
                        support = plan_support(tmp, learned_contact=base["point"])
                    except ValueError as exc:
                        if str(exc).startswith("No valid point-tool IK"):
                            return None, {"stage": "point_IK_failed"}
                        raise
                    if support["summary"]["passed"]:
                        dump(tmp/"point_support_plan.json", support)
                        for name in ("reach_two_grippers.json", "opening_plan.json", "point_support_plan.json"):
                            (tmp/name).replace(directory/name)
                        return {"point_support_checks": support["summary"], "opening_checks": summ}, None
                    rejections["three_arm_collision"] += 1
    return None, {"stage": "no_compatible_three_arm_path", "rejected": dict(rejections)}


def run(predictions, directory, mesh_opposing_pad=False, two_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    raw = predictions.read_bytes()
    predictions_json = json.loads(raw)
    original = json.loads((DATA / "reach.json").read_bytes())
    scene = json.loads((ASSETS/"free_box_lid.json").read_bytes())
    assets = {arm["group_id"]: arm for arm in scene["arms"]}
    robot = PandaReach(ASSETS/"panda.urdf", ASSETS/"spherical_tip.urdf", ASSETS/"2f85.xml")
    checker = EndpointClearance(robot, original)
    radius, *_ = tool_geometry()
    records, eligible = {}, {}
    for part in ("base", "lid"):
        prediction = predictions_json["parts"][part]
        # Rank 0 records the native sequential argmax irrespective of its separate beam rank.
        choices = [{**prediction["greedy"], "rank":0}, *prediction["candidates"]]
        records[part], eligible[part] = prepare_options(choices, part, checker, robot, assets["base_support"], radius)
        if mesh_opposing_pad or two_only:
            records[part], eligible[part] = mesh_options(choices, part, records[part], checker)
        if two_only and part == "base":
            eligible[part] = []
            for row in records[part]:
                anchors = {}
                for option in row["tool_assignments"]:
                    index = option["jaw"]["learned_triplet_slots"][0]
                    anchor = {k:v for k,v in option.items() if k not in ("point", "unused_base_point_indices")}
                    anchor["reasons"] = anchor["jaw"]["reasons"]
                    anchors[index] = anchor
                row["tool_assignments"] = list(anchors.values())
                eligible[part].extend(a for a in anchors.values() if not a["reasons"])
    output = dict(network_inference_executed=True, predictions_sha256=hashlib.sha256(raw).hexdigest(),
                  policy="Rank 0 denotes native sequential greedy inference. Try greedy/greedy first, then the summed independently ranked candidates. Within a triplet enumerate each assignment in slot order. Stop at the first accepted robot plan without consulting physics outcomes.",
                  adapter=("matching two-gripper diagnostic: one learned anchor and first mesh exit per gripper" if two_only
                           else "one learned anchor per gripper plus its first mesh exit; separate learned point for the sphere" if mesh_opposing_pad
                           else "two predicted points per gripper and the remaining base point for the sphere"),
                  jaw_width_limit_m=MAX_JAW_OPENING_M, jaw_normal_error_limit_deg=ALIGNMENT_DEG,
                  sphere_contact_tolerance_m=SPHERE_TOL_M, candidates=records,
                  eligible_assignments={p:len(a) for p,a in eligible.items()},
                  greedy_eligible_assignments={p:sum(a["rank"]==0 for a in es) for p,es in eligible.items()},
                  tried=[], selected=None, status="no_geometrically_compatible_assignment")
    if eligible["base"] and eligible["lid"]:
        placements = [assets[key] for key in ("base_grasp", "moving_manipulation")]
        # The same physical targets recur across alternative partitions.
        def unique(options):
            seen = set()
            for x in options:
                key = (tuple(sorted(x["jaw"]["learned_point_indices"])), x.get("point", {}).get("point_index"))
                if key not in seen:
                    seen.add(key)
                    yield x
        ordered = sorted(product(unique(eligible["base"]), unique(eligible["lid"])),
                         key=lambda pair: (pair[0]["rank"]+pair[1]["rank"], max(t["rank"] for t in pair), pair[0]["rank"]))
        point_geometry, jaw_state_cache = {}, {}
        radius, center_tf, shaft_tf, shaft = tool_geometry()
        point_mount = assets["base_support"]
        output["unique_target_combinations"] = len(ordered)
        output["kinematic_search"] = {"limit_combinations_with_both_individual_arms_feasible":MAX_COMPATIBLE_TARGET_COMBINATIONS,
                                      "limit_opening_trajectories_per_combination":MAX_TRAJECTORIES_PER_TARGET,
                                      "jaw_roll_offsets_deg":[0,90,-90,180,45,-45,135,-135,75,-75,105,-105],
                                      "pad_order_signs":[1,-1]}
        output["status"] = "no_feasible_robot_plan"
        compatible_combinations = 0
        for base, lid in ordered:
            if compatible_combinations >= MAX_COMPATIBLE_TARGET_COMBINATIONS:
                output["status"] = "no_feasible_plan_in_kinematic_search_budget"
                break
            dot = base.get("point")
            ids = tuple(sorted(base["jaw"]["learned_point_indices"])) + ((dot["point_index"],) if dot else ()) + tuple(
                sorted(lid["jaw"]["learned_point_indices"]))
            attempt = dict(base_rank=base["rank"], lid_rank=lid["rank"], body_pair_and_dot_then_lid_pair=list(ids))
            if dot and dot["point_index"] not in point_geometry:
                ik = robot.solve(dot["contact_world_m"], base_xyz_m=point_mount["robot_base"],
                                 base_yaw_rad=point_mount["robot_yaw"], tool="P", approach=dot["inward_world"],
                                 q_seed=point_mount["q_seed"], position_tol_m=SPHERE_TOL_M, direction_tol_deg=.25)
                geometry = None
                if ik["passed"]:
                    flange, links = point_arm(robot, point_mount, ik["q_rad"], checker, shaft_tf, shaft)
                    geometry = (links, (flange @ center_tf)[:3,3], radius)
                point_geometry[dot["point_index"]] = geometry
            point_state = point_geometry.get(dot["point_index"]) if dot else None
            if dot and point_state is None:
                result, failure = None, {"stage":"point_IK_failed"}
            else:
                result, failure = execute_option(base, lid, original, robot, checker, placements, directory,
                                                 point_state, two_only, jaw_state_cache)
            output["tried"].append({**attempt, "failure": failure})
            if failure is None or failure["stage"] not in ("point_IK_failed", "no_clear_jaw_IK"):
                compatible_combinations += 1
            if result is not None:
                output.update(status="feasible_robot_plan", selected={"base":base, "lid":lid, **result})
                break
    dump(directory/"robot_transfer.json", output)
    print(output["status"], output["eligible_assignments"], directory/"robot_transfer.json")
