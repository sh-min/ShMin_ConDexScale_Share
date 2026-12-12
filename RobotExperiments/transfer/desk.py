"""Recorded desk adapter. The planner handles both tasks with the same interfaces."""

from functools import lru_cache
from xml.etree import ElementTree as ET

import numpy as np


class DeskRoles:
    """One G on each free body. A P must support the underside of the top."""

    def __init__(self, scene):
        self.up = np.stack([np.asarray(f["world_from_link"]["top"])[2, :3] for f in scene["keyframes"]])

    def eligible(self, site):
        if site["kind"] == "G":
            return site["link"] in ("top", "leg")
        normal = np.asarray(site["normal_local"])
        return bool(
            site["link"] == "top" and normal[2] <= -np.cos(np.deg2rad(30.0)) and np.all(self.up @ normal < 0.0)
        )

    def tool_fits(self, site, settings):
        return self.eligible(site)


def body_properties(scene):
    """Combine the actual glued sockets and already seated legs by parallel axes."""
    result = {}
    for link in ("top", "leg"):
        pieces = []
        for piece in scene["components"].values():
            if piece["link"] != link:
                continue
            T = np.asarray(piece["transform"])
            R = T[:3, :3]
            mass = piece["mass_kg"]
            center = R @ piece["center_m"] + T[:3, 3]
            inertia = R @ np.asarray(piece["inertia_per_kg"]) @ R.T * mass
            pieces.append((mass, center, inertia))
        mass = sum(m for m, _, _ in pieces)
        center = sum(m * c for m, c, _ in pieces) / mass
        I = sum(i + m * ((d @ d) * np.eye(3) - np.outer(d, d)) for m, c, i in pieces for d in [c - center])
        if mass <= 0 or np.linalg.eigvalsh(I).min() <= 0:
            raise ValueError("Invalid physical properties of " + link)
        result[link] = dict(center_m=center.tolist(), inertia=I.tolist(), mass_kg=mass)
    return result


def scale_components(scene, scale, masses):
    for i, link in enumerate(("top", "leg")):
        factor = masses[i] / scene["links"][link]["body"]["mass_kg"] if masses is not None else 1.0
        for piece in scene["components"].values():
            if piece["link"] != link:
                continue
            piece["mass_kg"] *= factor
            piece["center_m"] = (np.asarray(piece["center_m"]) * scale).tolist()
            piece["inertia_per_kg"] = (np.asarray(piece["inertia_per_kg"]) * scale**2).tolist()
            piece["transform"] = scale_pose(piece["transform"], scale)
            for geom in piece["pieces"]:
                for k in ("vertices", "center", "half"):
                    if k in geom:
                        geom[k] = (np.asarray(geom[k]) * scale).tolist()
        scene["links"][link]["cad_scale"] = scale
    for name in ("peg", "hole"):
        scene["assembly"][name] = scale_pose(scene["assembly"][name], scale)
    for link, prop in body_properties(scene).items():
        scene["links"][link].update(body=prop, mass_kg=prop["mass_kg"])


def scale_pose(pose, scale):
    result = np.array(pose, dtype=float)
    result[:3, 3] *= scale
    return result.tolist()


class RayIndex:
    """Ray candidates on the full CAD. Reduced display triangles never enter checks."""

    def __init__(self, path, scale):
        import trimesh

        with np.load(path, allow_pickle=False) as data:
            self.mesh = trimesh.Trimesh(vertices=data["vertices"] * scale, faces=data["faces"], process=False)
        self.tree = self.mesh.triangles_tree
        self.triangles = self.mesh.triangles
        self.bounds = self.mesh.bounds

    def near_ray(self, start, direction):
        # Clip to the whole mesh AABB, including backward numerical slack.
        v = np.asarray(direction)
        lo, hi = self.bounds
        nz = abs(v) > 1e-13
        t = np.where(v[nz] > 0, hi[nz] - start[nz], lo[nz] - start[nz]) / v[nz]
        end = start + v * max(0.0, np.min(t) + 1e-7)
        bounds = np.r_[np.minimum(start, end) - 1e-7, np.maximum(start, end) + 1e-7]
        return self.triangles[list(self.tree.intersection(bounds))]


@lru_cache(maxsize=4)
def full_surface(path, scale):
    return RayIndex(path, scale)


def load_model(scene, frame):
    from contact_transfer.generalized_load import GeneralizedTaskLoad
    from contact_transfer.configuration import load_task_configuration

    policy = load_task_configuration("assembly").disturbance
    scales = policy.source_scales if scene.get("load_stage") == "source" else policy.target_scales
    transforms = {n: np.asarray(T) for n, T in frame["world_from_link"].items()}
    nominal, coms = [], {}
    for link in ("top", "leg"):
        b = scene["links"][link]["body"]
        R = transforms[link][:3, :3]
        coms[link] = b["center_m"]
        # Angular then linear components at the link origin, in link axes.
        force = -b["mass_kg"] * (R.T @ scene["gravity_world_m_s2"])
        nominal.extend(np.r_[np.cross(b["center_m"], force), force])
    E = np.vstack([np.eye(6) * w for w in policy.body_weights])
    return GeneralizedTaskLoad(np.array(nominal), E, np.diag(scales)), transforms, None, coms


def reaction_map(transforms, link, pos, rot):
    from refine import _skew

    T = transforms[link]
    R = T[:3, :3].T
    offset = R @ (pos - T[:3, 3])
    result = np.zeros((12, 6))
    j = ("top", "leg").index(link) * 6
    result[j : j + 3, :3] = result[j + 3 : j + 6, 3:] = R @ rot
    result[j : j + 3, 3:] = _skew(offset) @ R @ rot
    return result


def free_models(scene, folder):
    from contact_transfer.multi_object import RigidCollection
    from contact_transfer.robot import Robot
    from motion import _text

    models = {}
    for link in ("top", "leg"):
        body = scene["links"][link]["body"]
        tree = ET.Element("robot", name="s1_" + link)
        inertial = ET.SubElement(ET.SubElement(tree, "link", name=link), "inertial")
        ET.SubElement(inertial, "origin", xyz=_text(body["center_m"]))
        ET.SubElement(inertial, "mass", value=str(body["mass_kg"]))
        I = np.asarray(body["inertia"])
        ET.SubElement(
            inertial,
            "inertia",
            **{"i" + a + b: str(I[i, j]) for i, a in enumerate("xyz") for j, b in enumerate("xyz") if j >= i},
        )
        path = folder / f"{link}.urdf"
        ET.ElementTree(tree).write(path)
        models[link] = Robot(path, floating_base=True)
    return RigidCollection(models)


def add_objects(world, assets, scene, frame, registration):
    from replay import _quat, _text

    diagnostics = {}
    for link in ("top", "leg"):
        pose = registration @ frame["world_from_link"][link]
        body = ET.SubElement(world, "body", name="s1_" + link, pos=_text(pose[:3, 3]), quat=_quat(pose[:3, :3]))
        ET.SubElement(body, "freejoint", name="s1_" + link + "_free")
        prop = scene["links"][link]["body"]
        I = np.asarray(prop["inertia"])
        ET.SubElement(
            body,
            "inertial",
            pos=_text(prop["center_m"]),
            mass=str(prop["mass_kg"]),
            fullinertia=_text([*np.diag(I), I[0, 1], I[0, 2], I[1, 2]]),
        )
        names = []
        for part, piece in scene["components"].items():
            if piece["link"] != link:
                continue
            T = np.asarray(piece["transform"])
            for i, geom in enumerate(piece["pieces"]):
                name = f"s1_{part}_{i}"
                if part in ("top", scene["assembly"]["leg"]):
                    names.append(name)
                options = dict(
                    name=name,
                    contype="1",
                    conaffinity="3",
                    mass="0",
                    condim="3",
                    friction=_text([scene["friction"], 0.005, 0.0001]),
                    solref=".004 1",
                )
                if "vertices" in geom:
                    xyz = np.asarray(geom["vertices"]) @ T[:3, :3].T + T[:3, 3]
                    ET.SubElement(
                        assets,
                        "mesh",
                        name=name,
                        vertex=_text(xyz),
                        face=" ".join(map(str, np.asarray(geom["faces"]).ravel())),
                    )
                    ET.SubElement(body, "geom", type="mesh", mesh=name, **options)
                else:
                    center = T[:3, :3] @ geom["center"] + T[:3, 3]
                    ET.SubElement(
                        body,
                        "geom",
                        type="box",
                        size=_text(geom["half"]),
                        pos=_text(center),
                        quat=_quat(T[:3, :3]),
                        **options,
                    )
        diagnostics[link] = dict(**prop, contact_geoms=names)
    return diagnostics


def pose_error(scene, top, leg):
    """Reconstruct the connector error from the measured free bodies."""
    cfg = scene["assembly"]
    peg = leg @ cfg["peg"]
    hole = top @ scene["components"][cfg["socket"]]["transform"] @ cfg["hole"]
    axis = peg[:3, 0]
    up = hole[:3, 2] - axis * (axis @ hole[:3, 2])

    def angle(a, b):
        return float(np.rad2deg(np.arccos(np.clip(a @ b, -1.0, 1.0))))

    return dict(
        distance_m=float(np.linalg.norm(peg[:3, 3] - hole[:3, 3])),
        axis_deg=angle(axis, -hole[:3, 0]),
        roll_deg=angle(peg[:3, 2], up / np.linalg.norm(up)) if np.linalg.norm(up) > 1e-8 else None,
    )


def measured_seat(scene, data, model, ids):
    import mujoco as mj

    cfg = scene["assembly"]

    def transform(link):
        body = data.body("s1_" + link)
        T = np.eye(4)
        T[:3, :3] = body.xmat.reshape(3, 3)
        T[:3, 3] = body.xpos
        return T

    err = pose_error(scene, transform("top"), transform("leg"))
    force = 0.0
    for i, c in enumerate(data.contact):
        if {ids[int(g)].split("_")[1] for g in c.geom if ids[int(g)].startswith("s1_")} == {
            cfg["leg"],
            cfg["socket"],
        }:
            wrench = np.zeros(6)
            mj.mj_contactForce(model, data, i, wrench)
            force += max(0.0, float(wrench[0]))
    lim = cfg["criteria"]
    ok = (
        force > 1e-6
        and err["distance_m"] <= lim["distance_m"]
        and err["axis_deg"] <= lim["axis_deg"]
        and (not cfg["roll_lock"] or err["roll_deg"] is not None and err["roll_deg"] <= lim["roll_deg"])
    )
    return dict(**err, socket_normal_force_N=force, seated=ok)
