"""Prepare desk OBJ surfaces from the official demo_share asset bundle, keyed by the episode header."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_anchors(folder, recorded):
    path = folder / "sockets.json"
    exported = {s["name"]: s for s in json.loads(path.read_bytes())} if path.exists() else {}
    if set(exported) != {s["name"] for s in recorded}:
        raise ValueError(f"Connector names disagree for {folder.name}")
    reflect = np.array([1., -1., 1.])
    for connector in recorded:
        anchor = exported[connector["name"]]
        position = np.asarray(connector["loc_ue_cm"]) * reflect
        axis = Rotation.from_quat(connector["quat_ue"]).apply([1., 0., 0.]) * reflect
        if not np.allclose(position, anchor["pos_cm"], atol=1e-4) or not np.allclose(axis, anchor["axis"], atol=1e-4):
            raise ValueError(f"Connector position or outward axis disagrees: {folder.name}/{connector['name']}")


def write_surface(folder, info, dst):
    source = folder / "mesh_m_no_texture.ply"
    mesh = trimesh.load_mesh(source, process=False)
    if (len(mesh.vertices), len(mesh.faces)) != (info["vertices"], info["faces"]):
        raise ValueError(f"Mesh size differs from info.json: {source}")
    if not np.isfinite(mesh.vertices).all() or not np.allclose(mesh.extents * 100, info["size_cm"], atol=.051):
        raise ValueError(f"Unexpected mesh dimensions in metres: {source}")
    # Some scan vertices are exactly coincident at seams. Weld by exact xyz only.
    vertices, old_to_unique = np.unique(mesh.vertices, axis=0, return_inverse=True)
    solid = trimesh.Trimesh(vertices=vertices, faces=old_to_unique.reshape(-1)[mesh.faces], process=False)
    if not solid.is_volume or not solid.is_watertight or not solid.is_winding_consistent:
        raise ValueError(f"Expected an outward closed solid in the source asset: {source}")
    with dst.open("w", encoding="ascii", newline="\n") as out:
        out.write("# Original PLY surface in unscaled right-handed part-local metres (+Z up).\n")
        # The source PLY has float32 coordinates. Print enough digits for an exact float64 round trip.
        np.savetxt(out, solid.vertices, fmt="v %.17g %.17g %.17g")
        np.savetxt(out, solid.faces + 1, fmt="f %d %d %d")
    return {"source_ply": str(Path(folder.name) / source.name), "ply_sha256": sha(source),
            "obj_sha256": sha(dst), "vertices": len(vertices), "faces": len(solid.faces),
            "coincident_vertices_welded": len(mesh.vertices) - len(vertices),
            "extent_unscaled_m": solid.extents.tolist(), "volume_unscaled_m3": float(solid.volume)}


def prepare(assets, episode, output):
    frames = list(episode.glob("*.frames.jsonl.gz"))
    if len(frames) != 1:
        raise ValueError(f"Expected one frames.jsonl.gz under {episode}")
    with gzip.open(frames[0], "rt") as stream:
        header = json.loads(next(stream))
    kit = assets / "S1_table_leg_kit"
    parts = {}
    for path in sorted(kit.glob("*/info.json")):
        info = json.loads(path.read_bytes())
        if info["name"] in parts:
            raise ValueError(f"Duplicate asset name: {info['name']}")
        parts[info["name"]] = (path.parent, info)
    needed = {}
    for row in header["parts"]:
        name = row["mesh"].rsplit(".", 1)[-1]
        if name not in parts:
            raise ValueError(f"{row['id']}: asset {name} missing from {kit}")
        folder, info = parts[name]
        if not str(info["source"]).endswith("/" + row["source"] + "/textured/mesh.obj"):
            raise ValueError(f"{name}: recorded CAD source disagrees with info.json")
        check_anchors(folder, row.get("sockets", []))
        needed.setdefault(name, []).append(row["id"])
    manifest = {"source_scenario_id": header["scenario"]["id"], "assembly": header["assembly"],
                "units": "unscaled right-handed metres; scene scale is applied by the experiment",
                "surfaces": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".prepare-desk-") as work:
        staged = Path(work) / "meshes"
        staged.mkdir()
        for name, ids in sorted(needed.items()):
            folder, info = parts[name]
            manifest["surfaces"][name] = {
                **write_surface(folder, info, staged / f"{name}.obj"), "part_ids": ids}
        (staged / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            if not output.exists():
                staged.rename(output)
                return manifest
        except OSError:
            if not output.is_dir():
                raise
        for candidate in staged.iterdir():
            existing = output / candidate.name
            if not existing.is_file() or sha(existing) != sha(candidate):
                raise ValueError(f"Different or incomplete prepared set at {output}; choose a new output directory")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", required=True, type=Path, help="Extracted demo_share_261127_assets directory")
    parser.add_argument("--episode-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Defaults to <episode-dir>/meshes")
    args = parser.parse_args()
    output = args.output_dir or args.episode_dir / "meshes"
    manifest = prepare(args.assets_dir.resolve(), args.episode_dir.resolve(), output.resolve())
    print(f"{manifest['source_scenario_id']}: {len(manifest['surfaces'])} verified mesh files in {output}")


if __name__ == "__main__":
    main()
