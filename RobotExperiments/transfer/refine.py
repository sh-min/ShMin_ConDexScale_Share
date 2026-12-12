"""S2 static contact refinement with the upstream generalized conic solver.

The passive revolute joint has five constraint wrenches. Summing both link
wrenches about a common origin eliminates these internal reactions. Projecting
the lid wrench about the hinge onto the free axis supplies the seventh equation.
"""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class RefinementSettings:
    position_radius_m: float = 0.008
    normal_radius_deg: float = 15.0
    options_per_anchor: int = 2
    rho_min: float = 0.1
    base_disturbance_N: float = 1.0
    hinge_disturbance_Nm: float = 0.15
    friction: float = 0.8
    point_normal_max_N: float = 40.0
    closing_force_per_finger_N: float = 18.0
    aperture_max_m: float = 0.07996
    pad_half_width_m: float = 0.007875
    pad_half_height_m: float = 0.008325
    pad_depth_tolerance_m: float = 1e-5
    pad_normal_cosine: float = .999

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Refinement settings must be finite")
        if not 0 < self.pad_depth_tolerance_m < .001 or not .95 <= self.pad_normal_cosine <= 1.:
            raise ValueError("Invalid finite pad tolerances")
        if self.position_radius_m < 0 or not 0 <= self.normal_radius_deg < 90 or self.rho_min < 0:
            raise ValueError("Invalid prior bounds or required margin")
        if not isinstance(self.options_per_anchor, int) or self.options_per_anchor < 1:
            raise ValueError("options_per_anchor must be a positive integer")
        if min(self.base_disturbance_N, self.hinge_disturbance_Nm, self.friction,
               self.point_normal_max_N, self.closing_force_per_finger_N, self.aperture_max_m,
               self.pad_half_width_m, self.pad_half_height_m) <= 0:
            raise ValueError("Positive physical parameters required")


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-12:
        raise ValueError("Nonzero finite direction required")
    return vector / length


def _mesh_com(geometry):
    """Uniform-density solid COM, conditional on a closed consistently oriented boundary."""
    vertices = np.asarray(geometry["vertices_m"])
    faces = np.asarray(geometry["faces"])
    # UV seams in UE mesh descriptions may duplicate both vertices of a shared edge.
    _, welded = np.unique(vertices.round(7), axis=0, return_inverse=True)
    welded_faces = welded[faces]
    edges = np.concatenate([welded_faces[:, [0, 1]], welded_faces[:, [1, 2]], welded_faces[:, [2, 0]]])
    unique, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(unique[:, 0] == unique[:, 1]) or np.any(counts != 2) or np.any(
            np.bincount(inverse, weights=np.sign(edges[:, 1] - edges[:, 0]))):
        raise ValueError("Cannot infer a solid COM from an open or inconsistently oriented mesh")
    triangles = vertices[faces]
    centred = triangles - vertices.mean(axis=0)
    six_volume = np.einsum("ij,ij->i", centred[:, 0], np.cross(centred[:, 1], centred[:, 2]))
    if six_volume.sum() <= 1e-16:
        raise ValueError("Outward-oriented closed mesh required")
    return vertices.mean(axis=0) + (centred.sum(axis=1) * six_volume[:, None]).sum(axis=0) / (4 * six_volume.sum())


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def _joint_map(position, rotation, link, world_origin, hinge_point, hinge_axis):
    """World object force/moment in local axes -> 7 virtual-work coordinates."""
    mapping = np.zeros((7, 6))
    mapping[:3, :3] = rotation
    mapping[:3, 3:] = _skew(position - world_origin) @ rotation
    mapping[3:6, 3:] = rotation
    if link == "lid":
        mapping[6, :3] = hinge_axis @ rotation
        mapping[6, 3:] = hinge_axis @ _skew(position - hinge_point) @ rotation
    return mapping


def _load_model(scene, keyframe, settings):
    from contact_transfer.generalized_load import GeneralizedTaskLoad

    if scene.get("task") == "assembly":
        from desk import load_model
        return load_model(scene, keyframe)
    hinge = scene["hinge"]
    transforms = {k: np.asarray(v) for k, v in keyframe["world_from_link"].items()}
    base = transforms["base"]
    origin = base[:3, 3]
    hinge_point = origin + base[:3, :3] @ hinge["origin_parent_m"]
    axis = _unit(base[:3, :3] @ hinge["axis_parent"])
    gravity = np.asarray(scene["gravity_world_m_s2"])
    nominal = np.zeros(7)
    coms = {}
    for link, geo in scene["links"].items():
        centre = _mesh_com(geo)
        transform = transforms[link]
        world = transform[:3, 3] + transform[:3, :3] @ centre
        coms[link] = centre.tolist()
        mapped = _joint_map(world, np.eye(3), link, origin, hinge_point, axis)
        nominal -= mapped[:, 3:] @ (gravity * geo["mass_kg"])
    base_force_map = _joint_map(origin, base[:3, :3], "base", origin, hinge_point, axis)[:, 3:]
    directions = np.column_stack((base_force_map, np.eye(7)[:, 6]))
    diagonal = np.diag([settings.base_disturbance_N] * 3 + [settings.hinge_disturbance_Nm])
    if scene.get("load_stage") == "source":
        from contact_transfer.configuration import load_task_configuration
        diagonal = np.diag(load_task_configuration("box").disturbance.source_scales)
    task = GeneralizedTaskLoad(nominal, directions, diagonal)
    return task, transforms, (origin, hinge_point, axis), coms


def _ray_hits(triangles, start, direction):
    if hasattr(triangles, "near_ray"):
        triangles = triangles.near_ray(start, direction)
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    h = np.cross(direction, edge2)
    a = np.einsum("ij,ij->i", edge1, h)
    inv = np.divide(1., a, out=np.zeros_like(a), where=np.abs(a) > 1e-14)
    s = start - triangles[:, 0]
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, edge1)
    v = inv * (q @ direction)
    t = inv * np.einsum("ij,ij->i", edge2, q)
    hits = np.flatnonzero((inv != 0) & (t > 1e-7) & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7))
    return [(float(t[i]), _unit(np.cross(edge1[i], edge2[i]))) for i in hits[np.argsort(t[hits])]]


def _pad_geometry(triangles, point, normal, settings, aperture_max, opposite=None, opposite_normal=None):
    """Accept opposing planar patches only at actual finite CAD contact sites."""
    stand_off = 0.001
    normal = _unit(normal)
    depth, cosine = settings.pad_depth_tolerance_m, settings.pad_normal_cosine
    inward = -normal
    center = point
    if opposite is not None:
        if opposite_normal @ inward < .999:
            return None
        delta = opposite - point
        separation = delta @ inward
        if not 1e-5 < separation <= aperture_max:
            return None
        # Centre each physical pad between the tangential projections of the
        # two predicted material sites. Neither learned site moves.
        center = point + .5 * (delta - separation * inward)
    hits = _ray_hits(triangles, center, inward)
    if not hits:
        return None
    # Two predicted exterior pads can clamp across the hollow part. Intervening
    # interior walls do not become substitute contact targets.
    if opposite is not None:
        hits = [(t,n) for t,n in hits if abs(t - separation) <= 1e-5 and n @ inward >= .999]
        if not hits:
            return None
    width, exit_normal = hits[0]
    if width < 1e-5 or width > aperture_max or exit_normal @ inward < cosine:
        return None
    if opposite is not None and abs(separation - width) > 1e-5:
        return None
    tangent = _unit(np.cross(np.eye(3)[np.argmin(abs(normal))], normal))
    transverse = np.cross(tangent, normal)
    axes = [(tangent, transverse), (transverse, -tangent)]
    if opposite is not None and np.linalg.norm(center - point) > 1e-8:
        # A diagonal of the rectangular pad can accommodate the longest span.
        t = _unit(center - point)
        z = np.cross(t, normal)
        for sign in (-1, 1):
            x = _unit(settings.pad_half_width_m*t + sign*settings.pad_half_height_m*z)
            axes.append((x, np.cross(x, normal)))
    for x, z in axes:
        if opposite is not None and (abs((point-center) @ x) > settings.pad_half_width_m + 1e-8
                                     or abs((point-center) @ z) > settings.pad_half_height_m + 1e-8):
            continue
        valid = True
        for dx, dz in product((-1, 0, 1), repeat=2):
            offset = dx * x * settings.pad_half_width_m + dz * z * settings.pad_half_height_m
            ray = _ray_hits(triangles, center + offset + stand_off * normal, inward)
            first = next(iter(ray), None)
            second = next(((t, n) for t, n in ray if first and t > first[0] + 1e-7), None)
            if opposite is not None:
                far = center + offset + (width + stand_off) * inward
                reverse = _ray_hits(triangles, far, normal)
                if not reverse or abs(reverse[0][0] - stand_off) > 1e-5 or reverse[0][1] @ inward < .999:
                    valid = False
                    break
                second = (stand_off + width, reverse[0][1])
            if (first is None or second is None or abs(first[0] - stand_off) > depth
                    or abs(second[0] - stand_off - width) > depth or first[1] @ normal < cosine
                    or second[1] @ inward < cosine):
                valid = False
                break
        if valid:
            far_center = center + width * inward
            return {"aperture_m": width, "opposite_pad_local_m": (far_center if opposite is None else opposite).tolist(),
                    "pad_centers_local_m": [center.tolist(), far_center.tolist()],
                    "interface_local_m": (center + 0.5 * width * inward).tolist(),
                    "rotation_local": np.column_stack((x, normal, z)).tolist()}
    return None


def _anchor_options(geo, anchor, profile, settings):
    from contact_transfer.contacts import contact_basis

    points = np.asarray(geo["points_m"])
    normals = np.asarray(geo["normals"])
    prior = anchor["point_index"]
    if not isinstance(prior, (int, np.integer)) or not 0 <= prior < len(points):
        raise ValueError("Anchor point_index outside the declared link surface")
    p0, n0 = points[prior], normals[prior]
    distances = np.linalg.norm(points - p0, axis=1)
    eligible = np.flatnonzero((distances <= settings.position_radius_m + 1e-12) &
                              (normals @ n0 >= np.cos(np.deg2rad(settings.normal_radius_deg)) - 1e-10))
    # Try the learned anchor first, then deterministic coverage within its local trust region.
    selected = [prior]
    other = anchor.get("opposite_point_index")
    if other is not None and (not isinstance(other, (int, np.integer)) or not 0 <= other < len(points)):
        raise ValueError("Opposing material point outside the declared link surface")
    remaining = eligible[eligible != prior] if other is None else []
    if "full_cad" in geo:
        from desk import full_surface
        triangles = full_surface(geo["full_cad"],geo.get("cad_scale",1.))
    else:
        triangles = np.asarray(geo["vertices_m"])[np.asarray(geo["faces"])]
    options = []
    while selected:
        i = int(selected[-1])
        if anchor["kind"] == "G":
            tool = _pad_geometry(triangles, points[i], normals[i], settings,
                                 min(settings.aperture_max_m, profile.get("aperture_m", settings.aperture_max_m)),
                                 points[other] if other is not None else None,
                                 normals[other] if other is not None else None)
            if other is not None and tool is not None:
                tool["opposite_point_index"] = int(other)
        else:
            tool = {"interface_local_m": points[i].tolist(),
                    "rotation_local": contact_basis(normals[i].copy()).tolist()}
        if tool is not None:
            options.append({"link": anchor["link"], "kind": anchor["kind"], "prior_point_index": int(prior),
                            "point_index": i, "displacement_m": float(distances[i]),
                            "position_local_m": points[i].tolist(), "normal_local": normals[i].tolist(), **tool})
        if len(options) >= settings.options_per_anchor or not len(remaining):
            return options
        min_dist = np.min(np.linalg.norm(points[remaining, None] - points[selected], axis=2), axis=1)
        j = int(min_dist.argmax())
        selected.append(remaining[j])
        remaining = np.delete(remaining, j)


def _capability(contact, profile, settings):
    from contact_transfer.contacts import Capability
    from contact_transfer.finger_grasp import FingerGrasp

    mu = min(float(profile.get("friction", settings.friction)), settings.friction)
    if contact["kind"] == "P":
        return Capability("P", mu=mu, normal_max=min(float(profile.get("force_limit_n", settings.point_normal_max_N)), settings.point_normal_max_N))
    return FingerGrasp(aperture_required=contact["aperture_m"], half_width=settings.pad_half_width_m,
                       half_height=settings.pad_half_height_m, mu=mu,
                       closing_force_per_finger=min(float(profile.get("force_limit_n", settings.closing_force_per_finger_N)), settings.closing_force_per_finger_N),
                       aperture_max=min(settings.aperture_max_m, profile.get("aperture_m", settings.aperture_max_m)))


def _solve_at_geometry(task, transforms, joint, contacts, profile, settings, **torque_constraints):
    from contact_transfer.generalized_conic import fixed_generalized_margin

    caps, maps = [], []
    for contact, capability in zip(contacts, profile):
        T = transforms[contact["link"]]
        pos = T[:3, 3] + T[:3, :3] @ contact["interface_local_m"]
        rot = T[:3, :3] @ contact["rotation_local"]
        # Upstream local forces point OUT of the object (object on agent).
        if joint is None:
            from desk import reaction_map
            maps.append(-reaction_map(transforms, contact["link"], pos, rot))
        else:
            maps.append(-_joint_map(pos, rot, contact["link"], *joint))
        caps.append(_capability(contact, capability, settings))
    return fixed_generalized_margin(maps, task, caps, **torque_constraints)


def certify_at_posture(scene, keyframe, proposal, contacts, *, torque_gravity, torque_maps, effort, settings=None):
    """Re-solve all joint and object constraints with one common reaction per vertex.

    torque_maps[i] maps a local object-on-arm wrench at the same interface used
    in refinement into all stacked robot joints; tau = gravity - sum(map_i @ w_i).
    """
    settings = settings or RefinementSettings()
    anchors = proposal["anchors"]
    profile = proposal.get("profile", [{} for _ in anchors])
    if len(contacts) != len(anchors) or len(contacts) != len(profile) or any(
            a["link"] != c["link"] or a["kind"] != c["kind"] or a["point_index"] != c["prior_point_index"]
            or a.get("opposite_point_index") != c.get("opposite_point_index")
            for a, c in zip(anchors, contacts)):
        raise ValueError("Posture certification requires the refined contacts from the same proposal")
    gravity = np.asarray(torque_gravity)
    limits = np.asarray(effort)
    matrices = [np.asarray(T) for T in torque_maps]
    if (gravity.ndim != 1 or limits.shape != gravity.shape or not np.isfinite([gravity, limits]).all()
            or np.any(limits <= 0) or len(matrices) != len(contacts)
            or any(T.shape != (len(gravity), 6) or not np.isfinite(T).all() for T in matrices)):
        raise ValueError("One finite stacked joint torque map per contact and positive effort bounds required")
    task, transforms, joint, _ = _load_model(scene, keyframe, settings)
    solved = _solve_at_geometry(task, transforms, joint, contacts, profile, settings,
                                torque_gravity=gravity, torque_maps=matrices, effort=limits)
    rho = max(0., solved["rho"]) if solved["certificate"] else None
    result = {"status": solved["status"], "rho": rho, "certificate": solved["certificate"],
              "primal_residual": solved["primal_residual"], "feasible": rho is not None and rho + 1e-8 >= settings.rho_min}
    if rho is not None:
        result["torques_Nm"] = [(gravity - sum(T @ w for T, w in zip(matrices, row))).tolist() for row in solved["reactions"]]
        result["reaction_witnesses_local_angular_first"] = solved["reactions"].tolist()
    return result


def refine_proposal(scene, keyframe, proposal, *, settings=None):
    """Certify candidate contacts at one recorded pose. Output is JSON-serializable."""
    from contact_transfer.optimization import SolverUnavailableError
    settings = settings or RefinementSettings()
    anchors = proposal["anchors"]
    profile = proposal.get("profile", [{} for _ in anchors])
    if not anchors or len(anchors) != len(profile):
        raise ValueError("Supply a nonempty one-to-one anchor and capability profile")
    for anchor, capability in zip(anchors, profile):
        if anchor["link"] not in scene["links"] or anchor["kind"] not in ("G", "P"):
            raise ValueError("Unknown scene link or contact family")
        if "type" in capability and capability["type"] != {"G": "gripper", "P": "point"}[anchor["kind"]]:
            raise ValueError("Capability profile and anchor kind disagree")

    report = {"frame": keyframe["name"], "rho": None, "nominal_feasible": None, "feasible": False,
              "contacts": [], "tested_geometries": 0, "prior": None, "settings": asdict(settings),
              "scope": "Coupled quasi-static contact equilibrium at one free-space keyframe, no robot realization."}
    if any("pedestal" in c["other"] and c["normal_force_N"] > 0 for c in keyframe.get("other_contacts", [])):
        return {**report, "status": "not_assessed_pedestal_contact"}
    choices = []
    for i, (anchor, capability) in enumerate(zip(anchors, profile)):
        options = _anchor_options(scene["links"][anchor["link"]], anchor, capability, settings)
        if not options:
            return {**report, "status": "no_admissible_grasp_patch", "rejected_anchor": i,
                    "prior": {"status": "no_admissible_grasp_patch", "rho": None}}
        choices.append(options)

    task, transforms, joint, coms = _load_model(scene, keyframe, settings)
    report.update(com_local_m=coms, com_source="Uniform-density solid integration over closed S2 CAD.",
                  load_convention="World-frame required support, about base origin; last row is lid torque about passive hinge.",
                  nominal_required=task.nominal.tolist(), disturbance_E=task.E.tolist(), disturbance_D=task.D.tolist(),
                  hinge_model="Ideal passive pin, no recorded assist, friction, joint stop, or dynamic load.")
    if scene.get("task") == "assembly":
        report.update(com_source="Mass-weighted CAD including attached components",
                      load_convention="Two independent local 6D balances, angular then linear",
                      hinge_model=None)
    best = None
    statuses = {}
    for contacts in product(*choices):
        physical_points = set()
        overlaps = False
        for c in contacts:
            sites = [c["position_local_m"]]
            if c["kind"] == "G":
                sites.append(c["opposite_pad_local_m"])
            for point in sites:
                site = (c["link"], *np.round(point, 6))
                if site in physical_points:
                    overlaps = True
                physical_points.add(site)
        is_prior = all(c["point_index"] == c["prior_point_index"] for c in contacts)
        if overlaps:
            statuses["coincident_contacts"] = 1 + statuses.get("coincident_contacts", 0)
            if is_prior:
                report["prior"] = {"status": "coincident_contacts", "rho": None}
            continue
        try:
            solved = _solve_at_geometry(task, transforms, joint, contacts, profile, settings)
        except SolverUnavailableError:
            raise
        except RuntimeError as error:
            statuses["solver_error"] = statuses.get("solver_error", 0) + 1
            report["tested_geometries"] += 1
            report.setdefault("numerical_errors", []).append(str(error))
            if is_prior:
                report["prior"] = {"status": "solver_error", "rho": None, "error": str(error)}
            continue
        status = solved["status"]
        statuses[status] = 1 + statuses.get(status, 0)
        report["tested_geometries"] += 1
        rho = max(0., solved["rho"]) if solved["certificate"] else None
        if is_prior:
            report["prior"] = {"status": status, "rho": rho, "primal_residual": solved["primal_residual"],
                               "nominal_feasible": (True if rho is not None else False if status == "PrimalInfeasible" else None),
                               "feasible": rho is not None and rho + 1e-8 >= settings.rho_min}
        if rho is not None:
            displacement = sum(c["displacement_m"] for c in contacts)
            if best is None or rho > best[0] + 1e-8 or (abs(rho - best[0]) <= 1e-8 and displacement < best[1]):
                best = rho, displacement, contacts, solved
    if report["prior"] is None:
        report["prior"] = {"status": "no_admissible_grasp_patch", "rho": None}
    report["status_counts"] = statuses
    if best is None:
        nominal = False if set(statuses) <= {"PrimalInfeasible", "coincident_contacts"} else None
        return {**report, "status": "no_certified_geometry", "nominal_feasible": nominal}
    rho, _, contacts, solved = best
    return {**report, "status": "margin_certified" if rho + 1e-8 >= settings.rho_min else "below_required_margin",
            "rho": rho, "nominal_feasible": True, "feasible": rho + 1e-8 >= settings.rho_min,
            "contacts": list(contacts), "solver_status": solved["status"],
            "primal_residual": solved["primal_residual"], "disturbance_vertices": task.vertices.tolist(),
            "reaction_witnesses_local_angular_first": solved["reactions"].tolist()}
