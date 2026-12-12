"""Geometry, collision proxies and recorded frames used by the S1 adapter."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation
import trimesh

from grasp import load_mesh, sha


class CollisionInputError(ValueError):
    """The source geometry does not have a usable collision representation."""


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


def required_meshes(episode, mesh_dir):
    needed = {part for seg in episode["insertions"] for part in (seg["top_part"], seg["leg"])}
    meshes = {}
    for part in sorted(needed):
        name = episode["parts"][part]["mesh_name"]
        if name != Path(name).name or not name or name in {".", ".."}:
            raise ValueError(f"Invalid mesh name for {part}: {name!r}")
        meshes[part] = mesh_dir / f"{name}.obj"
    missing = sorted({str(path) for path in meshes.values() if not path.is_file()})
    if missing:
        raise FileNotFoundError("책상 시연의 원본 OBJ 메시가 필요합니다. 시연 폴더의 meshes 디렉터리를 확인하세요.\n" +
                                "\n".join(missing))
    return meshes


def _orthogonal_boxes(mesh):
    """For rectilinear CAD all faces lie on grid planes, so each open cell is uniform."""
    if not np.all(np.max(np.abs(mesh.face_normals), axis=1) > 1 - 1e-10):
        return None
    axes = [np.unique(np.round(vertices, 9)) for vertices in mesh.vertices.T]
    if np.prod([len(x)-1 for x in axes]) > 120000:
        return None
    mids = [(x[:-1] + x[1:])/2 for x in axes]
    centers = np.stack(np.meshgrid(*mids, indexing="ij"), axis=-1)
    flat = centers.reshape(-1, 3)
    occupied = np.concatenate([mesh.contains(flat[i:i+512]) for i in range(0, len(flat), 512)])
    occupied = occupied.reshape(centers.shape[:3])
    boxes = []
    for j, k in zip(*np.nonzero(occupied.any(axis=0))):
        # Merge occupied neighbours along X while preserving holes in the grid.
        changes = np.flatnonzero(np.diff(np.r_[False, occupied[:, j, k], False]))
        for low, high in changes.reshape(-1, 2):
            lo = np.array([axes[0][low], axes[1][j], axes[2][k]])
            hi = np.array([axes[0][high], axes[1][j+1], axes[2][k+1]])
            boxes.append(("box", (lo+hi)/2, (hi-lo)/2))
    volume = sum(8 * np.prod(half) for _, _, half in boxes)
    return boxes if boxes and np.isclose(volume, mesh.volume, rtol=1e-6, atol=1e-14) else None


def _s1_proxies(path, folder, spec, scale):
    methods = {"SM_KitTopClean": "approx_authored_unreal_ucx", "SM_KitLeg": "approx_authored_unreal_ucx",
               "SM_KitSocket22": "approx_bore_preserving_source_partitions"}
    method = methods.get(path.stem)
    payload = folder/"hull_vertices.json"
    if (not method or spec.get("method") != method or spec.get("source_sha256") != sha(path)
            or not payload.is_file() or spec.get("vertices_sha256") != sha(payload)):
        raise CollisionInputError(f"{folder}: S1 proxy source, hull digest or method does not match")
    clouds = json.loads(payload.read_bytes())
    if not isinstance(clouds, list) or not clouds or len(clouds) != spec.get("piece_count"):
        raise CollisionInputError(f"{folder}: invalid proxy piece count")
    metrics = spec.get("validation", {})
    if method == "approx_bore_preserving_source_partitions":
        if (not np.allclose(metrics.get("square_bore_m_unscaled", 0), [.022, .022], atol=1e-6)
                or not 0 <= metrics.get("bore_intrusion_m3_unscaled", np.inf) <= 1e-14
                or not 0 <= metrics.get("excess_solid_volume_fraction", np.inf) <= .008
                or not np.isclose(metrics.get("source_volume_fraction_covered", 0), 1., atol=1e-7, rtol=0)):
            raise CollisionInputError(f"{folder}: missing or failed socket solid / through-hole validation")
    chunks = []
    for cloud in clouds:
        points = np.asarray(cloud, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
            raise CollisionInputError(f"{folder}: invalid hull coordinates")
        try:
            chunk = trimesh.convex.convex_hull(points)
        except QhullError as exc:
            raise CollisionInputError(f"{folder}: degenerate hull vertices") from exc
        chunk.apply_scale(scale)
        chunks.append(("mesh", chunk))
    return chunks, method


@lru_cache(maxsize=32)
def _collision(path, scale, collision_dir):
    mesh = load_mesh(path, scale)
    if mesh.is_convex and np.isclose(mesh.convex_hull.volume, mesh.volume, rtol=1e-6, atol=1e-14):
        return mesh, [("mesh", mesh)], "convex_source"
    boxes = _orthogonal_boxes(mesh)
    if boxes is not None:
        return mesh, boxes, "source_rectilinear_cells"
    folder = Path(collision_dir)/path.stem if collision_dir else None
    if folder is None or not (folder/"manifest.json").is_file():
        raise CollisionInputError(f"{path.name}: need convex pieces verified against this concave source; "
                                  f"check the episode collision folder for {path.stem}/manifest.json")
    try:
        spec = json.loads((folder/"manifest.json").read_bytes())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CollisionInputError(f"{folder}: could not parse manifest.json") from exc
    if isinstance(spec, dict) and spec.get("format") == "s1-vr-convex-proxy-v1":
        chunks, method = _s1_proxies(path, folder, spec, scale)
        return mesh, chunks, method
    if (not isinstance(spec, dict) or spec.get("source_sha256") != sha(path)
            or not isinstance(spec.get("pieces"), list) or not spec["pieces"]
            or not all(isinstance(piece, str) for piece in spec["pieces"])):
        raise CollisionInputError(f"{folder}: need matching source_sha256 and nonempty pieces")
    chunks = []
    for filename in spec["pieces"]:
        part = (folder/filename).resolve()
        if part.parent != folder.resolve() or part.suffix.lower() != ".obj" or not part.is_file():
            raise CollisionInputError(f"Invalid convex piece {filename!r} in {folder}")
        chunk = load_mesh(part, scale)
        if not chunk.is_convex:
            raise CollisionInputError(f"Non-convex piece: {part}")
        chunks.append(chunk.convex_hull)
    try:
        import manifold3d  # noqa: F401  Boolean validation dependency for supplied pieces.
        union = trimesh.boolean.union(chunks, engine="manifold")
        missing = trimesh.boolean.difference([mesh, union], engine="manifold")
        extra = trimesh.boolean.difference([union, mesh], engine="manifold")
    except (ImportError, ValueError, RuntimeError) as exc:
        raise CollisionInputError(f"Cannot verify union of {path.name} with manifold3d: {exc}") from exc
    error = abs(missing.volume) + abs(extra.volume)
    if not np.isfinite(error) or error > max(1e-14, 1e-5 * mesh.volume):
        raise CollisionInputError(f"{path.name}: collision solid differs from CAD by {error:g} m³")
    return mesh, [("mesh", chunk) for chunk in chunks], "source_verified_convex_pieces"


def _check_bore(mesh, pieces, anchor):
    """Require open space on the recorded centerline *inside* the socket's outer convex envelope."""
    hull = mesh.convex_hull
    axis = anchor[:3, 0]
    along = (mesh.vertices - anchor[:3, 3]) @ axis
    probes = anchor[:3, 3] + np.linspace(along.min(), along.max(), 259)[1:-1,None] * axis
    bore = probes[hull.contains(probes) & ~mesh.contains(probes)]
    if not len(bore):
        raise CollisionInputError("The HOLE centerline finds no open bore inside the source socket envelope")
    for kind, *shape in pieces:
        if kind == "box":
            center, half = shape
            blocked = np.all(np.abs(bore - center) < half - 1e-8, axis=1)
        else:
            blocked = shape[0].contains(bore)
        if np.any(blocked):
            raise CollisionInputError("Collision representation fills the CAD bore along the recorded HOLE axis")
    return len(bore)


def _attached(segment, episode):
    top = segment["top_part"]
    out = {top}
    for p, meta in episode["parts"].items():
        if meta.get("glue_to") == top:
            out.add(p)
    if episode["weld_on_seat"]:
        for pair in segment["initial_seated_pairs"]:
            leg, socket = (k.strip().split("/")[0] for k in pair.split("<->"))
            if socket in out:
                out.add(leg)
    if segment["socket"] not in out or segment["leg"] in out:
        raise CollisionInputError("Expected a free moving leg and target socket already attached to the tabletop")
    return sorted(out)
