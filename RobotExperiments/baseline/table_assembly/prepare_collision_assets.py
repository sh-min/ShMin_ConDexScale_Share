"""Prepare opt-in collision proxies from the released S1 analysis meshes and Unreal FBX assets.

The learned models still see the original analysis surface. Only MuJoCo uses
these explicitly approximate solids. Requires assimp_py and manifold3d during preparation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import assimp_py
import manifold3d as m3d
import numpy as np
from scipy.spatial import cKDTree
import trimesh


FORMAT = "s1-vr-convex-proxy-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def authored_pieces(source, fbx, info):
    scene = assimp_py.import_file(str(fbx), assimp_py.Process_Triangulate)
    meshes = {m.name: m for m in scene.meshes}
    visual = meshes[info["name"]]
    nodes = {node.name: node for node in scene.root_node.children}
    transform = nodes[visual.name].transformation
    # Raw FBX node-local vertices are in cm. Test both directions against the
    # distributed PLY/OBJ to reject FBX files with a different local convention.
    vertices = np.unique(np.asarray(visual.vertices).reshape(-1, 3), axis=0) * .01
    max_gap = max(cKDTree(source.vertices).query(vertices)[0].max(),
                  cKDTree(vertices).query(source.vertices)[0].max())
    if max_gap > 1e-5:
        raise ValueError(f"{fbx.name}: FBX/analysis local frames differ ({max_gap:g} m)")
    pieces = []
    for name, model in sorted(meshes.items()):
        if not name.startswith("UCX_" + visual.name + "_"):
            continue
        if not np.allclose(nodes[name].transformation, transform, atol=1e-6):
            raise ValueError(f"{name}: collision node transform differs from the visual node")
        local_m = np.asarray(model.vertices).reshape(-1, 3).astype(float) * .01
        pieces.append(np.asarray(trimesh.convex.convex_hull(local_m).vertices))
    if len(pieces) != info["collision_hulls"] or not pieces:
        raise ValueError(f"{fbx.name}: unexpected UCX hull count")
    validation = {"fbx_file": fbx.name, "fbx_sha256": digest(fbx),
                  "visual_vertex_max_difference_m_unscaled": float(max_gap),
                  "source_reported_surface_to_hull_mm_unscaled": info["surface_to_hull_mm"]}
    return pieces, validation


def bore_geometry(source, marked):
    anchor = np.array(marked["pos_cm"]) * .01
    if not np.allclose(marked["axis"], [0, 0, 1]) or not np.isclose(anchor[2], source.bounds[1,2]):
        raise ValueError("This partition expects the released vertical square through-hole")
    mid = (source.bounds[0, 2] + source.bounds[1, 2]) * .5
    origin = np.array([anchor[0], anchor[1], mid])
    bounds = []
    for axis in (0, 1):
        wall = []
        for sign in (-1, 1):
            direction = sign * np.eye(3)[axis]
            points, _, _ = source.ray.intersects_location([origin], [direction])
            distances = (points - origin) @ direction
            positive = distances[distances > 0]
            if not positive.size:
                raise ValueError("Expected two source faces on each side of the socket")
            wall.append(origin[axis] + sign * positive.min())
        bounds.append(wall)
    bounds = np.asarray(bounds)
    if not np.allclose(bounds[:, 1]-bounds[:, 0], .022, atol=1e-6):
        raise ValueError(f"Source measured aperture differs from the documented 22 mm square: {bounds}")
    return bounds


def socket_pieces(source, marker):
    """Cover disjoint source cells with local convex hulls while leaving the full bore empty."""
    wall = bore_geometry(source, marker)
    solid = m3d.Manifold(m3d.Mesh64(np.ascontiguousarray(source.vertices),
                                    np.asarray(source.faces, dtype=np.uint64)))
    if solid.status() != m3d.Error.NoError or not np.isclose(solid.volume(), source.volume):
        raise ValueError("The socket source must be an oriented, closed solid")
    # The baseline's socket CAD has a broad flange and elevated boss.
    # First split on all four bore walls. No later split can bridge them.
    planes = [(axis, pos) for axis in (0,1) for pos in wall[axis]]
    planes.append((2, .004))  # top of the source mounting flange (unscaled metres)
    cells = [solid]
    for axis, pos in planes:
        cells = [piece for cell in cells for piece in cell.split_by_plane(np.eye(3)[axis], pos)
                 if piece.volume() > 1e-12]
    def item(cell):
        hull = cell.hull()
        return cell, hull, abs(hull.volume() - cell.volume())
    pieces = [item(cell) for cell in cells]
    while sum(x[2] for x in pieces) > .008 * solid.volume():
        if len(pieces) >= 200:
            raise ValueError("Could not meet the collision volume tolerance at the supported piece budget")
        idx = max(range(len(pieces)), key=lambda i: pieces[i][2])
        cell = pieces[idx][0]
        lo, hi = np.asarray(cell.bounding_box()).reshape(2, 3)
        choices = []
        for axis in range(3):
            for frac in (.25, .5, .75):
                where = lo[axis] + frac*(hi[axis]-lo[axis])
                children = cell.split_by_plane(np.eye(3)[axis], where)
                if min(c.volume() for c in children) < 8e-11:
                    continue
                option = list(map(item, children))
                choices.append((sum(x[2] for x in option), option))
        if not choices:
            raise ValueError("Cannot further partition socket without a degenerate collision cell")
        pieces[idx:idx+1] = min(choices, key=lambda entry: entry[0])[1]
    covered_source = sum(x[0].volume() for x in pieces)
    if abs(covered_source-solid.volume()) > 1e-7 * solid.volume():
        raise ValueError("Socket partition lost source volume")
    # Geometric check across the complete socket height, not just its centerline.
    inset = 1e-7
    low, high = wall[:, 0]+inset, wall[:, 1]-inset
    bore = m3d.Manifold.cube([*(high-low), source.extents[2]+.002]).translate(
        [*low, source.bounds[0,2]-.001])
    intruded = sum((cell_hull ^ bore).volume() for _, cell_hull, _ in pieces)
    if intruded > 1e-14 or (solid ^ bore).volume() > 1e-14:
        raise ValueError(f"The socket's square through-hole is obstructed ({intruded:g} m^3)")
    # Each hull is contained in its partition cell. Their interiors cannot overlap.
    excess = (sum(h.volume() for _,h,_ in pieces)-solid.volume())/solid.volume()
    clouds = [np.unique(h.to_mesh64().vert_properties[:,:3], axis=0) for _,h,_ in pieces]
    return clouds, {"square_bore_m_unscaled": (wall[:,1] - wall[:,0]).tolist(),
                    "bore_x_bounds_m_unscaled": wall[0].tolist(), "bore_y_bounds_m_unscaled": wall[1].tolist(),
                    "tested_bore_boundary_inset_m_unscaled": inset, "bore_intrusion_m3_unscaled": intruded,
                    "excess_solid_volume_fraction": excess, "max_excess_solid_volume_fraction": .008,
                    "source_volume_fraction_covered": covered_source/solid.volume()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Extracted demo_share_261127_assets")
    parser.add_argument("--mesh-dir", type=Path, required=True, help="Matched unscaled analysis OBJs")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the three proxy packages")
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    surfaces = json.loads((args.mesh_dir/"asset_manifest.json").read_bytes())["surfaces"]
    with tempfile.TemporaryDirectory(prefix="s1_collision_", dir=dest.parent) as tmp:
        stage = Path(tmp)/"collision"
        for role in ("top", "leg", "socket"):
            folder = args.assets/"S1_table_leg_kit"/role
            info = json.loads((folder/"info.json").read_bytes())
            path = args.mesh_dir/(info["name"]+".obj")
            surface = surfaces[info["name"]]
            if (surface["obj_sha256"] != digest(path)
                    or surface["ply_sha256"] != digest(folder/"mesh_m_no_texture.ply")):
                raise ValueError(f"{path.name}: OBJ/PLY pair does not match prepared surface provenance")
            source = trimesh.load_mesh(path)
            if not source.is_volume:
                raise ValueError(f"{path} is not a closed volume")
            if role == "socket":
                marker = next(x for x in json.loads((folder/"sockets.json").read_bytes()) if x["name"] == "HOLE")
                pieces, metrics = socket_pieces(source, marker)
                method = "approx_bore_preserving_source_partitions"
            else:
                pieces, metrics = authored_pieces(source, folder/(info["name"]+".fbx"), info)
                method = "approx_authored_unreal_ucx"
            package = stage/info["name"]
            package.mkdir(parents=True)
            payload = package/"hull_vertices.json"
            payload.write_text(json.dumps([p.tolist() for p in pieces], separators=(",", ":"), allow_nan=False))
            meta = {"format": FORMAT, "source_sha256": surface["obj_sha256"], "source_ply_sha256":surface["ply_sha256"],
                    "method":method, "piece_count":len(pieces), "vertices_sha256":digest(payload),
                    "validation":metrics}
            (package/"manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
            print(info["name"], len(pieces), method, metrics, flush=True)
        if dest.exists():
            existing = {f.relative_to(dest): digest(f) for f in dest.rglob("*") if f.is_file()}
            fresh = {f.relative_to(stage): digest(f) for f in stage.rglob("*") if f.is_file()}
            if existing != fresh:
                raise FileExistsError(f"Another collision package is already at {dest}")
        else:
            stage.rename(dest)


if __name__ == "__main__":
    main()
