"""Keep the same material contacts and physical arms across a recorded opening."""

from dataclasses import replace
from itertools import permutations

import numpy as np

from refine import RefinementSettings, refine_proposal


def represented_units(frame, proposal):
    if "unit_groups" in proposal:
        return [{(u["hand"], u["anatomy"]) for u in group} for group in proposal["unit_groups"]]
    return [{(frame["units"][j]["hand"], frame["units"][j]["anatomy"])
             for j in ids} for ids in proposal["groups"]]


def compatible_orders(frame, proposal, held, previous_units, settings):
    """Match unordered proposals to held sites without using decode order as an ID."""
    anchors = proposal["anchors"]
    if len(anchors) != len(held):
        return
    groups = represented_units(frame, proposal)
    for order in permutations(range(len(anchors))):
        matches = []
        for slot, j in enumerate(order):
            anchor, site = anchors[j], held[slot]
            if ((anchor["link"], anchor["kind"]) != (site["link"], site["kind"])
                    or anchor.get("opposite_point_index") != site.get("opposite_point_index")
                    or ("model_contact" in anchor and anchor["point_index"] != site["point_index"])
                    or not (previous_units[slot] & groups[j])):
                break
            distance = float(np.linalg.norm(np.subtract(anchor["position_local_m"], site["position_local_m"])))
            normal_match = float(np.dot(anchor["normal_local"], site["normal_local"]))
            if (distance > settings.position_radius_m + 1e-12
                    or normal_match < np.cos(np.deg2rad(settings.normal_radius_deg)) - 1e-10):
                break
            matches.append(distance)
        else:
            yield sum(matches), order, [groups[j] for j in order]


def held_step(scene, frame, records, held, previous, previous_units, workcell, settings, *, rejections=None):
    matches = []
    for index, record in enumerate(records):
        held_id = previous["proposal"].get("held_candidate")
        if held_id is not None and record["proposal"].get("held_candidate") != held_id:
            continue
        for distance, order, units in compatible_orders(frame, record["proposal"], held, previous_units, settings):
            matches.append((distance, index, order, units))
    prior = previous["assignment"]
    for distance, index, order, units in sorted(matches, key=lambda x: x[:3]):
        proposal = records[index]["proposal"]
        fixed = {**proposal, "groups": [proposal["groups"][j] for j in order],
                 "profile": [proposal["profile"][j] for j in order],
                 "anchors": [{**proposal["anchors"][j], **{k: c[k] for k in
                             ("link", "kind", "point_index", "position_local_m", "normal_local")}}
                             for j,c in zip(order, held, strict=True)]}
        if "unit_groups" in fixed:
            fixed["unit_groups"] = [proposal["unit_groups"][j] for j in order]
            fixed["tool_roles"] = [proposal["tool_roles"][j] for j in order]
        if fixed["profile"] != previous["proposal"]["profile"]:
            continue
        # The new prior must allow these sites. Re-certify the exact material contacts,
        # including their jaw geometry, under this frame's pose and load.
        frozen = replace(settings, position_radius_m=0., options_per_anchor=1)
        refined = refine_proposal(scene, frame, fixed, settings=frozen)
        if not refined["feasible"]:
            if rejections is not None:
                rejections.append(dict(frame=frame["name"],status=refined["status"]))
            continue
        robot = workcell.check(frame, fixed, refined, settings=frozen, previous_assignment=prior)
        if not robot["feasible"] and rejections is not None:
            rejections.append(dict(frame=frame["name"],status=robot["status"],assignments=robot["assignments"]))
        for allocation in robot["assignments"]:
            if allocation["feasible"] and allocation["arms"] == prior["arms"]:
                yield dict(frame=frame["name"], proposal=fixed, original_candidate=index,
                           original_group_order=list(order), total_prior_distance_m=distance,
                           refinement=refined, assignment=allocation), units


def endpoint_cost(step, records, workcell, policy):
    """Evaluate the reference target objective on an actually certified posture."""
    actual = step["refinement"]["contacts"]
    proposal = records[step["original_candidate"]]["proposal"]
    priors = proposal.get("transferred_priors", proposal["anchors"])
    order = step.get("original_group_order", range(len(actual)))
    cost = -float(step["assignment"]["certificate"]["rho"])
    for anchor_index, site, posture in zip(order, actual, step["assignment"]["postures"], strict=True):
        prior = priors[anchor_index]
        delta = np.subtract(site["position_local_m"], prior["position_local_m"])
        cost += (delta @ delta) / policy.characteristic_length_m**2
        cost += 1 - np.clip(np.dot(site["normal_local"], prior["normal_local"]), -1., 1.)
        arm = workcell.arms[posture["arm"]]
        span = np.maximum(arm["model"].upper[:7] - arm["model"].lower[:7], 1e-3)
        q_delta = (np.asarray(posture["q"]) - arm["spec"]["q_seed"]) / span
        cost += policy.posture_weight * (q_delta @ q_delta)
    return float(cost)


def replay_opening(scene, records, workcell, output, reference_root, *, max_plans=None):
    from contact_transfer.configuration import load_task_configuration
    from motion import plan_opening
    from replay import replay_sequence
    from common import write_json

    frames = scene["keyframes"]
    settings = (RefinementSettings(**scene["planner_settings"]) if "planner_settings" in scene
                else RefinementSettings())
    attempts = []
    best = None
    policy = load_task_configuration(scene.get("task","box")).target
    if not any(r["robot"] and r["robot"]["feasible"] for r in records[0]):
        return dict(status="no_certified_start_assignment", passed=False, motion_executed=False,
                    frame=frames[0]["name"], attempts=[])
    planned = 0
    for index, record in enumerate(records[0]):
        robot = record["robot"]
        if not robot or not robot["feasible"]:
            continue
        start_proposal = record["proposal"]
        held = record["refinement"]["contacts"]
        start_units = represented_units(frames[0], start_proposal)
        for allocation in robot["assignments"]:
            if not allocation["feasible"]:
                continue
            initial = dict(frame=frames[0]["name"], proposal=start_proposal, original_candidate=index,
                           refinement=record["refinement"], assignment=allocation)
            # Alternative annotations can yield the same physical state. Explore
            # each unique material/assignment/represented-unit path once.
            stack = [([initial], start_units, endpoint_cost(initial, records[0], workcell, policy))]
            visited = {}
            furthest = 1
            rejections = []
            while stack:
                path, units, key_cost = stack.pop()
                next_index = len(path)
                furthest = max(furthest, next_index)
                identity = (next_index, tuple(tuple(sorted(group)) for group in units),
                            tuple(tuple(tuple(np.round(p["q"], 9)) for p in step["assignment"]["postures"])
                                  for step in path))
                if visited.get(identity, np.inf) <= key_cost:
                    continue
                visited[identity] = key_cost
                if next_index == len(frames):
                    if max_plans is not None and planned >= max_plans:
                        attempts.append(dict(candidate=index, arms=allocation["arms"], status="motion_budget_exhausted"))
                        continue
                    planned += 1
                    target = output / f"replay-{len(attempts) + 1:03d}"
                    target.mkdir()
                    write_json(target / "keyframes.json", path)
                    trajectory = plan_opening(scene, path, workcell, target)
                    write_json(target / "motion.json", trajectory)
                    if not trajectory["accepted"]:
                        attempts.append(dict(candidate=index, arms=allocation["arms"], folder=target.name,
                                             status=trajectory["status"], motion_executed=False,
                                             reason=trajectory.get("reason")))
                        continue
                    preflight = replay_sequence(scene, path, workcell, reference_root=reference_root,
                                                trajectory=trajectory, preflight_only=True)
                    write_json(target / "preflight.json", preflight)
                    motion_cost = float(sum(interval["objective"] for interval in trajectory["intervals"]))
                    cost = key_cost + motion_cost
                    attempts.append(dict(candidate=index, arms=allocation["arms"], folder=target.name,
                                         status=preflight["status"], reason=preflight.get("reason"), keyframe_cost=key_cost,
                                         motion_cost=motion_cost, cost=cost))
                    if preflight["status"] == "preflight_accepted" and (best is None or cost < best[0]):
                        best = (cost, path, trajectory, target)
                    continue
                continuations = list(held_step(scene, frames[next_index], records[next_index], held, path[-1],
                                                units, workcell, settings, rejections=rejections))
                for step, next_units in reversed(continuations):
                    total = key_cost + endpoint_cost(step, records[next_index], workcell, policy)
                    stack.append(([*path, step], next_units, total))
            if furthest < len(frames):
                attempts.append(dict(candidate=index, arms=allocation["arms"],
                                     status="no_compatible_certified_continuation",
                                     next_frame=frames[furthest]["name"],rejections=rejections))
    if best is None:
        return dict(status=("no_preflight_accepted_insertion" if scene.get("task")=="assembly" else
                            "no_preflight_accepted_opening"), passed=False, motion_executed=False, attempts=attempts)
    cost, path, trajectory, target = best
    # Execute one plan, selected before any physics outcome is observed.
    choice = dict(selected=target.name, cost=cost, attempts=attempts)
    write_json(output / "selection.json", choice)
    if scene.get("defer_profile_selection"):
        return dict(**choice,status="profile_plan_accepted",motion_executed=False,passed=None)
    result = replay_sequence(scene, path, workcell, reference_root=reference_root, output_dir=target, trajectory=trajectory)
    write_json(target / "result.json", result)
    return dict(**choice, status=result["status"], passed=result["passed"], motion_executed=result["motion_executed"])
