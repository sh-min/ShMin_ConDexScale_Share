"""Read synchronized bilateral observations from the S2 hinged-box recording."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


LINKS = ("base", "lid")
WORLD_SIGNS = np.array([1., -1., 1.])
QUAT_SIGNS = np.array([-1., 1., -1., 1.])
HISTORY_STEPS = (20, 10)  # Two previous observations at the recorded 3 ms physics rate.
# Source: demo_share_261127/4_S2/README.md, section "이 시연에 쓴 설정".
S2_MASS_KG = {"base": 1.0, "lid": 0.1}


def _read_obj(path, scale):
    vertices, faces = [], []
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            if fields[:1] == ["v"]:
                vertices.append([float(value) for value in fields[1:4]])
            elif fields[:1] == ["f"]:
                if len(fields) != 4:
                    raise ValueError(f"Expected triangles in {path}")
                faces.append([int(value.split("/")[0]) - 1 for value in fields[1:]])
    vertices = np.asarray(vertices, dtype=float) * scale
    faces = np.asarray(faces, dtype=int)
    if (vertices.ndim != 2 or faces.ndim != 2 or not np.all(np.isfinite(vertices))
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f"Invalid S2 mesh {path}")
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(cross, axis=1) / 2
    if areas.sum() <= 0:
        raise ValueError(f"No surface area in {path}")
    return vertices, faces, cross, areas


def _surfaces(episode, parts, n_points, seed):
    if n_points < len(LINKS):
        raise ValueError("At least one surface sample is needed on each link")
    geometry = {}
    paths = {}
    for link in LINKS:
        # The source UE asset name and exported RH metre OBJ have the same stem.
        stem = parts[link]["mesh"].rsplit(".", 1)[-1]
        paths[link] = Path("meshes") / (stem + ".obj")
        geometry[link] = _read_obj(episode / paths[link], parts[link]["scale"])
    base_area, lid_area = (geometry[name][3].sum() for name in LINKS)
    base_count = int(np.clip(round(n_points * base_area / (base_area + lid_area)), 1, n_points - 1))
    generator = np.random.default_rng(seed)
    result = {}
    for link, count in zip(LINKS, (base_count, n_points - base_count)):
        vertices, faces, cross, areas = geometry[link]
        indices = generator.choice(len(faces), size=count, p=areas / areas.sum())
        triangles = vertices[faces[indices]]
        u, v = generator.random((2, count))
        s = np.sqrt(u)
        weights = np.column_stack((1 - s, s * (1 - v), s * v))
        points = np.einsum("ij,ijk->ik", weights, triangles)
        normals = cross[indices] / (2 * areas[indices, None])
        result[link] = {
            "mesh": paths[link].as_posix(), "component_scale": parts[link]["scale"],
            "mass_kg": S2_MASS_KG[link], "vertices_m": vertices.tolist(),
            "faces": faces.tolist(), "points_m": points.tolist(), "normals": normals.tolist(),
        }
    return result


class _Motion:
    def __init__(self, frames_path):
        # A render frame can repeat a physics tick. Retain one pose per tick.
        frames = {}
        with gzip.open(frames_path, "rt") as stream:
            self.header = json.loads(next(stream))
            for row in map(json.loads, stream):
                if "parts" in row:
                    frames[row["st"]] = (row["parts"], row["joints"]["lid"])
        self.times = np.array(sorted(frames))
        if len(self.times) < 2:
            raise ValueError("Two distinct physics times are needed for recorded motion")
        self.hinge = [frames[t][1] for t in self.times]
        self.positions, self.rotations = {}, {}
        for link in LINKS:
            poses = np.array([frames[t][0][link] for t in self.times])
            self.positions[link] = poses[:, :3] * WORLD_SIGNS * 0.01
            self.rotations[link] = Rotation.from_quat(poses[:, 3:7] * QUAT_SIGNS)

    def at(self, st):
        if not self.times[0] <= st <= self.times[-1]:
            raise ValueError(f"Requested physics time {st:g} outside the pose recording")
        # For poses between logged frames, translations interpolate linearly and
        # orientations along the shortest rotation. Velocities use the raw bracket.
        hi = min(max(1, int(self.times.searchsorted(st))), len(self.times) - 1)
        lo = hi - 1
        dt = self.times[hi] - self.times[lo]
        fraction = (st - self.times[lo]) / dt
        transforms, motion = {}, {}
        for link in LINKS:
            pos, rot = self.positions[link], self.rotations[link]
            angular = (rot[hi] * rot[lo].inv()).as_rotvec()
            rotation = Rotation.from_rotvec(angular * fraction) * rot[lo]
            displacement = pos[hi] - pos[lo]
            matrix = np.eye(4)
            matrix[:3, :3] = rotation.as_matrix()
            matrix[:3, 3] = pos[lo] + fraction * displacement
            transforms[link] = matrix
            motion[link] = {"linear_velocity_world_m_s": (displacement / dt).tolist(),
                            "angular_velocity_world_rad_s": (angular / dt).tolist()}
        return transforms, motion, float(np.interp(st, self.times, self.hinge))


def _units(rows, transforms, parts, fields):
    units = defaultdict(lambda: {"points_m": [], "normals": [], "normal_force_N": []})
    other_contacts = []
    max_error = 0.0
    for row in rows:
        c = dict(zip(fields, row))
        link, other = c["a"], c["b"]
        if link not in LINKS:
            continue
        point = np.array([c["plx"], c["ply"], c["plz"]]) * (0.01 * parts[link]["scale"])
        if not other.startswith("hand:"):
            other_contacts.append({"link": link, "other": other,
                                   "point_m": point.tolist(), "normal_force_N": c["fn"]})
            continue
        _, hand, segment = other.split(":")
        anatomy = segment.split("_", 1)[0]
        if anatomy == "pinky":
            anatomy = "little"
        if hand not in ("left", "right") or anatomy not in (
                "thumb", "index", "middle", "ring", "little", "palm"):
            raise ValueError(f"Unknown S2 hand segment {other}")
        matrix = transforms[link]
        # pl is already in the RH mesh frame. n and p in this log are in UE world.
        n = matrix[:3, :3].T @ (WORLD_SIGNS * [c["nx"], c["ny"], c["nz"]])
        norm = np.linalg.norm(n)
        if norm < 1e-8:
            raise ValueError(f"Zero recorded contact normal on {link}")
        unit = units[(hand, anatomy, link)]
        unit["points_m"].append(point.tolist())
        unit["normals"].append((n / norm).tolist())
        unit["normal_force_N"].append(c["fn"])
        world = 0.01 * WORLD_SIGNS * [c["px"], c["py"], c["pz"]]
        max_error = max(max_error, float(np.linalg.norm(matrix[:3, :3] @ point + matrix[:3, 3] - world)))
    observations = [{"hand": hand, "anatomy": anatomy, "link": link, **unit}
                    for (hand, anatomy, link), unit in sorted(units.items())]
    return observations, other_contacts, max_error


def load_scene(episode, phases=None, *, surface_points=2048, seed=17):
    """Load the selected actual phases in recorded order. Return a JSON-serializable scene.

    Contact positions, mesh vertices and hinge origin are in scaled RH link-local
    metres. Each pose maps those physical coordinates to the RH, Z-up world frame.
    Sampling is area-weighted over both links and uses a single fixed seed.
    """
    episode = Path(episode)
    motion = _Motion(episode / "S2_success.frames.jsonl.gz")
    header = motion.header
    if header["assembly"] != "box_lid" or header["scenario"]["id"] != "S2":
        raise ValueError(f"Expected the S2 box_lid recording in {episode}")
    parts = {p["id"]: p for p in header["parts"]}
    source_joints = [j for j in header["joints"] if (j["parent"], j["child"]) == LINKS]
    if len(source_joints) != 1 or source_joints[0]["type"] != "revolute":
        raise ValueError("Missing S2 base-to-lid revolute joint")
    joint = source_joints[0]
    hinge = {"parent": "base", "child": "lid", "type": joint["type"],
             "axis_parent": joint["axis"],
             "origin_parent_m": (np.array(joint["origin_cm"]) * (parts["base"]["scale"] * 0.01)).tolist(),
             "lower_rad": joint["lower_rad"], "upper_rad": joint["upper_rad"],
             "damping_Nm_s_rad": joint["damping"], "friction_Nm": joint["friction"]}
    with (episode / "keyframes/S2_success.keyframes.json").open() as stream:
        annotated = json.load(stream)["keyframes"]
    selected = [r for r in annotated if r["type"] == "phase"]
    # Workcell registration must be invariant to which phases a caller asks for.
    opening = next(r for r in selected if r["name"] == "open_start")
    opening_poses, _, _ = motion.at(opening["st"])
    if phases is not None:
        requested = {phases} if isinstance(phases, str) else set(phases)
        missing = requested - {r["name"] for r in selected}
        if missing or not requested:
            raise ValueError(f"Expected recorded phase names, got {sorted(requested)}; missing {sorted(missing)}")
        selected = [r for r in selected if r["name"] in requested]

    with gzip.open(episode / "S2_success.contacts.jsonl.gz", "rt") as stream:
        contact_header = json.loads(next(stream))
        dt = contact_header["dt"]
        ticks = {round(r["st"] / dt) - offset for r in selected for offset in (*HISTORY_STEPS, 0)}
        contact_steps = {}
        for row in map(json.loads, stream):
            tick = round(row["st"] / dt)
            if tick in ticks and "c" in row:
                if tick in contact_steps:
                    raise ValueError(f"Duplicate contact sample for S2 physics tick {tick}")
                contact_steps[tick] = row

    keys = []
    for phase in selected:
        tick = round(phase["st"] / dt)
        if abs(tick * dt - phase["st"]) > dt * 0.1:
            raise ValueError(f"Phase {phase['name']} not synchronized to CRISP physics clock")
        if tick not in contact_steps and any(phase.get("hands", {}).get(h) for h in ("left", "right")):
            raise ValueError(f"Missing synchronized contact sample for annotated phase {phase['name']}")
        history = []
        for offset in HISTORY_STEPS:
            stamp = (tick - offset) * dt
            old_transforms, _, _ = motion.at(stamp)
            old_rows = contact_steps.get(tick - offset, {}).get("c", [])
            old_units, _, _ = _units(old_rows, old_transforms, parts, contact_header["fields"])
            history.append({"dt_s": -offset * dt, "units": old_units})
        transforms, velocity, angle = motion.at(phase["st"])
        row = contact_steps.get(tick, {})
        units, others, pose_error = _units(row.get("c", []), transforms, parts, contact_header["fields"])
        base_from_lid = np.linalg.solve(transforms["base"], transforms["lid"])
        keys.append({
            "name": phase["name"], "t": phase["t"], "st": phase["st"], "hinge_rad": angle,
            "world_from_link": {k: v.tolist() for k, v in transforms.items()},
            "base_from_lid": base_from_lid.tolist(), "motion": velocity, "units": units, "history": history,
            "other_contacts": others, "max_contact_pose_residual_m": pose_error,
            "source_assist_active": bool(row.get("as")),
        })
    return {
        "episode": episode.name, "world_frame": "right-handed x,-y,z from UE, metres, Z up",
        "gravity_world_m_s2": [0, 0, -9.81], "source_physics_dt_s": dt,
        "source_contact_parameters": {k: header["crisp"][k] for k in ("hand_mu", "part_mu")},
        "mass_source": "S2 demo README, recorded setup", "hinge": hinge,
        "registration_reference": {"phase": "open_start", "st": opening["st"],
                                   "world_from_base": opening_poses["base"].tolist()},
        "links": _surfaces(episode, parts, surface_points, seed), "keyframes": keys,
    }
