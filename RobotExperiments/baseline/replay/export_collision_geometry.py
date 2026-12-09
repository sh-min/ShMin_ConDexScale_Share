"""Export the component geometry used by the frozen S2 contact replay from the original OBJ pair.

Optional provenance tool. Requires trimesh==4.12.2 and rtree==1.4.1 in addition
to the replay dependencies. The released inputs already include its output.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def split_boxes(mesh):
    """Fill mesh-coordinate cells and merge contiguous occupied cells into collision boxes.

    All large faces here are axis-aligned. 0.1 mm rounding and small bevels are
    approximated; the grip faces and hollow spaces are retained at their native scale.
    """
    grid = [np.unique(mesh.vertices[:,i].round(4)) for i in range(3)]
    centers = np.meshgrid(*[(a[1:]+a[:-1])/2 for a in grid], indexing='ij')
    occ = mesh.contains(np.stack(centers, axis=-1).reshape(-1,3)).reshape(centers[0].shape)
    boxes = []
    while occ.any():
        lo = np.argwhere(occ)[0]
        hi = lo + 1
        for axis in (0,1,2):
            while hi[axis] < occ.shape[axis]:
                end = hi.copy(); end[axis] += 1
                region = tuple(slice(a,b) for a,b in zip(lo,end))
                if not occ[region].all():
                    break
                hi = end
        occ[tuple(slice(a,b) for a,b in zip(lo,hi))] = False
        lower, upper = (np.array([a[k] for a,k in zip(grid,corner)]) for corner in [lo,hi])
        boxes.append(((lower+upper)/2,(upper-lower)/2))
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-dir", type=Path, required=True)
    parser.add_argument("--reach", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reach = json.loads(args.reach.read_bytes())
    result = {}
    for part, mass in (("base", 1.0), ("lid", 0.1)):
        source = args.mesh_dir / f"SM_Box{part.capitalize()}.obj"
        mesh = trimesh.load(source, force="mesh")
        scale = reach["observation"]["part_poses"][part]["component_scale"]
        mesh.apply_scale(scale)
        inertia = mesh.moment_inertia * mass / mesh.volume
        boxes = split_boxes(mesh)
        result[part] = {
            "source_name": source.name,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "component_scale": scale,
            "mass_kg": mass,
            "fullinertia_kg_m2": [*np.diag(inertia), inertia[0,1], inertia[0,2], inertia[1,2]],
            "boxes": [{"center_m": center.tolist(), "half_extents_m": half.tolist()}
                      for center, half in boxes],
            "summary": {
                "convex_boxes": len(boxes), "mesh_volume_m3": float(mesh.volume),
                "collision_volume_m3": sum(float(8*np.prod(half)) for _,half in boxes),
                "center_of_mass_part_m": mesh.center_mass.tolist(),
            },
        }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
