"""Find a gravity-side support for the recorded tabletop trajectory."""
from pathlib import Path

import numpy as np
import trimesh

from robot import _matrix, _pose


class SupportTipInputError(ValueError):
    """No suitable spherical support could be aligned with the input geometry."""


# A small initial clearance lets the passive tabletop settle onto the tip.
START_CLEARANCE_M = .00015
MIN_NORMAL_UP = .25


def _proxy_meshes(geometry):
    for kind, *shape in geometry:
        if kind == "mesh":
            yield shape[0]
        else:
            center, half = shape
            yield trimesh.creation.box(extents=2 * half,
                                       transform=_matrix(np.eye(3), center))


def _first_hit(meshes, origins, direction):
    """Return the first surface hit for each parallel ray through a shape union."""
    depths = np.full(len(origins), np.inf)
    points = np.full(origins.shape, np.nan)
    normals = points.copy()
    for mesh in meshes:
        hits, rays, faces = mesh.ray.intersects_location(
            origins, np.broadcast_to(direction, origins.shape), multiple_hits=False)
        depth = np.einsum("ij,j->i", hits - origins[rays], direction)
        first = depth < depths[rays]
        indices = rays[first]
        depths[indices] = depth[first]
        points[indices] = hits[first]
        normals[indices] = mesh.face_normals[faces[first]]
    return points, normals


def _local_points(poses, points):
    return np.einsum("nij,ni->nj", poses[:, :3, :3], points - poses[:, :3, 3])


def _obstacle_distance(meshes, points, radius):
    """Lower bound over poses, using exact meshes where a sphere might overlap."""
    minimum = np.inf
    for mesh in meshes:
        lo, hi = mesh.bounds
        offsets = np.maximum(np.maximum(lo - points, points - hi), 0.)
        distances = np.linalg.norm(offsets, axis=1)
        near = distances < radius + START_CLEARANCE_M
        if np.any(near):
            near_points = points[near]
            exact = mesh.nearest.on_surface(near_points)[1]
            exact[mesh.contains(near_points)] *= -1
            distances[near] = exact
            if np.min(exact) < radius:
                return float(np.min(exact))
        minimum = min(minimum, float(np.min(distances)))
    return minimum


def _tip_pose(point, outward, radius):
    inward = -outward
    axis = np.eye(3)[np.argmin(np.abs(inward))]
    x = np.cross(axis, inward)
    x /= np.linalg.norm(x)
    return _matrix(np.column_stack([x, np.cross(inward, x), inward]),
                   point + (radius + START_CLEARANCE_M) * outward)


def plan_tabletop_tip(episode, segment, frames, mesh_dir, collision_dir, world_from_demo):
    """Build world-from-sphere-center targets with a fixed contact on the tabletop underside."""
    from physics import CollisionInputError, _attached, _collision, _support_tip_radius

    top, leg = segment["top_part"], segment["leg"]
    mesh_dir = Path(mesh_dir).resolve()
    collision_dir = Path(collision_dir).resolve() if collision_dir is not None else None
    if not frames:
        raise SupportTipInputError("The tabletop support needs at least one recorded pose")
    try:
        attached = _attached(segment, episode)
        sources, shapes, modes = {}, {}, {}
        initial_poses = {}
        for part in [*attached, leg]:
            meta = episode["parts"][part]
            source, pieces, mode = _collision(mesh_dir / (meta["mesh_name"] + ".obj"),
                                              meta["scale"], collision_dir)
            sources[part], shapes[part], modes[part] = source, list(_proxy_meshes(pieces)), mode
            initial_poses[part] = world_from_demo @ _pose(segment["initial_poses"][part])
        radius = _support_tip_radius()
    except (CollisionInputError, FileNotFoundError) as exc:
        raise SupportTipInputError(str(exc)) from exc

    if not np.allclose(initial_poses[top], world_from_demo @ _pose(frames[0]["poses"][top])):
        raise SupportTipInputError("The first tabletop reference pose and the simulated start pose disagree")
    initial_top = initial_poses[top]
    top_from_world = np.linalg.inv(initial_top)
    top_poses = np.array([world_from_demo @ _pose(frame["poses"][top]) for frame in frames])
    fixed_to_top = {part: top_from_world @ initial_poses[part] for part in attached if part != top}
    obstacles = {part: top_poses @ tf for part, tf in fixed_to_top.items()}
    obstacles[leg] = np.array([world_from_demo @ _pose(frame["poses"][leg]) for frame in frames])

    weights = np.array([episode["parts"][part]["mass_kg"] for part in attached])
    centers = np.array([initial_poses[part][:3, :3] @ sources[part].center_mass
                        + initial_poses[part][:3, 3] for part in attached])
    combined_com = np.average(centers, axis=0, weights=weights)
    source_top = sources[top]
    # Search nearby vertical lines in gravity coordinates. The first hit from
    # below identifies the load-bearing underside even when the board is tilted.
    xy = np.array(list(np.ndindex(5, 5))) - 2
    origins = np.column_stack((combined_com[:2] + .01 * xy,
                               np.full(len(xy), combined_com[2] - np.linalg.norm(source_top.extents) - radius)))
    local_origins = (origins - initial_top[:3, 3]) @ initial_top[:3, :3]
    local_up = initial_top[2, :3]
    points, normals = _first_hit(shapes[top], local_origins, local_up)
    source_points, source_normals = _first_hit([source_top], local_origins, local_up)
    for idx in np.argsort(np.sum(xy**2, axis=1), kind="stable"):
        point, outward = points[idx], normals[idx]
        source_point, source_outward = source_points[idx], source_normals[idx]
        if not np.isfinite(point).all() or not np.isfinite(source_point).all():
            continue
        # The sphere can push up only through an exterior downward-facing
        # surface. Keep that orientation over the recorded reference poses.
        up = float(np.min(-(top_poses[:, 2, :3] @ outward)))
        if up < MIN_NORMAL_UP or -local_up @ source_outward < MIN_NORMAL_UP:
            continue
        local_tip = _tip_pose(point, outward, radius)
        center = local_tip[:3, 3]
        if _obstacle_distance(shapes[top], center[None, :], radius) < radius - 1e-8:
            continue
        targets = top_poses @ local_tip
        centers_world = targets[:, :3, 3]
        distances = {
            part: _obstacle_distance(shapes[part], _local_points(poses, centers_world), radius)
            for part, poses in obstacles.items()
        }
        if min(distances.values()) < radius:
            continue
        return list(targets), {
            "method": "Closest clear sampled gravity ray to the attached assembly centre of mass",
            "frame": "Tabletop-local and registered simulation world in metres",
            "radius_m": radius,
            "part_local_contact_m": point.tolist(),
            "part_local_outward_normal": outward.tolist(),
            "source_mesh_ray_hit_part_m": source_point.tolist(),
            "proxy_to_source_ray_hit_distance_m": float(np.linalg.norm(point - source_point)),
            "initial_sphere_center_world_m": centers_world[0].tolist(),
            "combined_com_world_m": combined_com.tolist(),
            "horizontal_contact_to_com_distance_m": float(.01 * np.linalg.norm(xy[idx])),
            "minimum_trajectory_upward_normal_component": up,
            "obstacle_surface_clearance_lower_bounds_m": {
                part: distance - radius for part, distance in distances.items()
            },
            "initial_design_clearance_m": START_CLEARANCE_M,
            "tabletop_collision_model": modes[top],
            "attached_parts": attached,
            "reference_sample_count": len(frames),
        }
    raise SupportTipInputError("No clear downward-facing tabletop support near the assembly's centre of mass")
