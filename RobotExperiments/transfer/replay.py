"""Native Panda contact-dynamics replay for a certified, fixed-contact S2 opening.

Interpolates certified keyframes and checks the intervening geometry. The object
is initialized once and is unactuated. Robot joint commands drive all later motion.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


OPENING = ("open_start", "opening", "opening_late", "open_done", "hold_final")
DT = .001
PREFLIGHT_DT = .01
MAX_PENETRATION_M = .001
POINT_SITE_TOL_M = .005
MIN_LOADED_N = .01


def _text(array):
    return " ".join(f"{x:.12g}" for x in np.asarray(array).ravel())


def _quat(rotation):
    return _text(np.roll(Rotation.from_matrix(rotation).as_quat(), 1))


class _Blocked(ValueError):
    pass


def _mass_and_boxes(geometry):
    """Uniform-density triangle inertia; S2's planar CAD represented by occupied cells."""
    vertices = np.asarray(geometry["vertices_m"], dtype=float)
    tri = vertices[np.asarray(geometry["faces"], dtype=int)]
    mass = float(geometry["mass_kg"])
    v = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.
    volume = v.sum()
    if abs(volume) < 1e-12 or mass <= 0:
        raise ValueError("Cannot calculate inertia of a zero-volume or zero-mass link")
    s = tri.sum(axis=1)
    com = (v @ s) / (4 * volume)
    second = ((s.T * v) @ s + np.einsum("i,ikj,ikl->jl", v, tri, tri)) / (20 * volume)
    centered = second - np.outer(com, com)
    inertia = mass * (np.trace(centered) * np.eye(3) - centered)
    if np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError("Nonphysical CAD inertia")
    grid = [np.unique(vertices[:, i].round(5)) for i in range(3)]
    shape = tuple(len(a) - 1 for a in grid)
    if np.prod(shape) > 10_000 or min(shape) == 0:
        raise ValueError("Expected the S2 box CAD planes for collision decomposition")
    cells = np.stack(np.meshgrid(*[(a[:-1] + a[1:]) / 2 for a in grid], indexing="ij"), axis=-1)
    occupied = np.zeros(shape, dtype=bool)
    for index in np.ndindex(shape):
        # Signed solid-angle winding avoids double-counting shared edges.
        a, b, c = (tri - cells[index]).transpose(1, 0, 2)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
        denominator = la * lb * lc + (a*b).sum(1)*lc + (b*c).sum(1)*la + (c*a).sum(1)*lb
        occupied[index] = abs(np.arctan2(numerator, denominator).sum()) > np.pi
    boxes = []
    while np.any(occupied):
        lo = np.argwhere(occupied)[0]
        hi = lo + 1
        for axis in range(3):
            while hi[axis] < shape[axis]:
                end = hi.copy()
                end[axis] += 1
                if not occupied[tuple(slice(a, b) for a, b in zip(lo, end))].all():
                    break
                hi = end
        occupied[tuple(slice(a, b) for a, b in zip(lo, hi))] = False
        xyz0, xyz1 = (np.array([g[i] for g, i in zip(grid, bounds)]) for bounds in (lo, hi))
        boxes.append(((xyz0 + xyz1) / 2, (xyz1 - xyz0) / 2))
    approximation = sum(8 * np.prod(half) for _, half in boxes)
    error = abs(approximation / abs(volume) - 1.)
    if error > .05:
        raise ValueError(f"S2 CAD decomposition volume error {error:.1%} exceeds 5%")
    return com, inertia, boxes, float(error)


def _add_object(world, scene, frame, registration):
    pose = registration @ frame["world_from_link"]["base"]
    base = ET.SubElement(world, "body", name="s2_base", pos=_text(pose[:3, 3]), quat=_quat(pose[:3, :3]))
    ET.SubElement(base, "freejoint", name="s2_free")
    B = np.asarray(frame["base_from_lid"])
    lid = ET.SubElement(base, "body", name="s2_lid", pos=_text(B[:3, 3]), quat=_quat(B[:3, :3]))
    hinge = scene["hinge"]
    axis = B[:3, :3].T @ np.asarray(hinge["axis_parent"])
    point = B[:3, :3].T @ (np.asarray(hinge["origin_parent_m"]) - B[:3, 3])
    ET.SubElement(lid, "joint", name="s2_hinge", type="hinge", ref=str(frame["hinge_rad"]),
                  pos=_text(point), axis=_text(axis), limited="true",
                  range=_text([hinge["lower_rad"], hinge["upper_rad"]]),
                  damping=str(hinge["damping_Nm_s_rad"]), frictionloss=str(hinge["friction_Nm"]))
    diagnostics = {}
    for link, body in (("base", base), ("lid", lid)):
        g = scene["links"][link]
        com, I, boxes, error = _mass_and_boxes(g)
        ET.SubElement(body, "inertial", mass=str(g["mass_kg"]), pos=_text(com),
                      fullinertia=_text([*np.diag(I), I[0, 1], I[0, 2], I[1, 2]]))
        for i, (center, half) in enumerate(boxes):
            ET.SubElement(body, "geom", name=f"s2_{link}_{i}", type="box", size=_text(half),
                          pos=_text(center), rgba=".45 .55 .70 1", mass="0", condim="3",
                          friction=".8 0 0", contype="1", conaffinity="3", solref=".004 1")
        diagnostics[link] = {"mass_kg": g["mass_kg"], "center_of_mass_local_m": com.tolist(),
                             "collision_boxes": len(boxes), "relative_collision_volume_error": error}
    return diagnostics


def _compile(scene, frame, workcell, reference_root, sites):
    import mujoco as mj
    from contact_transfer.urdf_scene import append_urdf_robot

    reference_root = Path(reference_root)
    sdf = reference_root / "src/contact_transfer/scenarios/free_articulated/panda.srdf"
    meshes = {p.name: p.resolve() for p in (reference_root / ".cache/panda_meshes").glob("*.stl")}
    if not meshes:
        raise _Blocked("Panda collision STLs missing; use the pinned tools/fetch_panda_meshes.py")
    tree = ET.Element("mujoco", model="s2_free_opening")
    ET.SubElement(tree, "compiler", angle="radian", inertiafromgeom="false", fusestatic="false")
    ET.SubElement(tree, "option", timestep=str(DT), integrator="implicitfast", cone="elliptic",
                  gravity=_text(workcell.registration[:3, :3] @ scene["gravity_world_m_s2"]),
                  impratio="100", iterations="80", tolerance="1e-10")
    assets, world, actuators, exceptions = (ET.SubElement(tree, k) for k in ("asset", "worldbody", "actuator", "contact"))
    for arm, entry in workcell.arms.items():
        prefix = arm + "_"
        robot = entry["model"]
        append_urdf_robot(world, actuators, robot, prefix, mesh_files=meshes, assets=assets, robot_collisions=True)
        for pair in ET.parse(sdf).findall("disable_collisions"):
            links = [pair.get(k) for k in ("link1", "link2")]
            if all(k in robot.tree.links for k in links):
                keys = [prefix + ("urdf_" + k if k == robot.tree.root else k) for k in links]
                ET.SubElement(exceptions, "exclude", body1=keys[0], body2=keys[1])
        mount = robot.base_pose[:3, 3]
        if mount[2] > 0:
            ET.SubElement(world, "geom", name=arm+"_pedestal", type="box", size=_text([.15, .15, mount[2]/2]),
                          pos=_text([*mount[:2], mount[2]/2]), contype="1", conaffinity="3")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .1", contype="1", conaffinity="3")
    assembly = scene.get("task")=="assembly"
    if assembly:
        from desk import add_objects
        geometry = add_objects(world,assets,scene,frame,workcell.registration)
    else:
        geometry = _add_object(world, scene, frame, workcell.registration)
    # MuJoCo mixes friction for individual geoms. Explicit pairs preserve each
    # profile's finite sliding coefficient for the intended pad or sphere.
    for arm, s in sites.items():
        names = _tool_geoms(arm, s["kind"])
        for name in names:
            targets = (geometry[s["link"]]["contact_geoms"] if assembly else
                       [f"s2_{s['link']}_{i}" for i in range(geometry[s["link"]]["collision_boxes"])])
            for target in targets:
                ET.SubElement(exceptions, "pair", geom1=name, geom2=target,
                              condim="3", friction=_text([s["friction"], s["friction"], 0, 0, 0]))
    xml = ET.tostring(tree, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    return model, geometry, xml


def _tool_geoms(arm, kind):
    return ([arm + "_tool_collision_0"] if kind == "P" else
            [f"{arm}_panda_{side}finger_collision_3" for side in ("left", "right")])


def _path(scene, sequence, workcell, *, interpolated=True):
    names = [row["frame"] for row in sequence]
    assembly = scene.get("task")=="assembly"
    if assembly:
        if interpolated or names != [f["name"] for f in scene["keyframes"]] or len(names)<2:
            raise _Blocked("Insertion requires every recorded phase and accepted CITO")
    elif (len(names) < 2 or names[0] not in OPENING or
            names != list(OPENING[OPENING.index(names[0]):OPENING.index(names[0]) + len(names)])):
        raise _Blocked("Need at least two consecutive recorded opening phases in chronological order")
    frames = {f["name"]: f for f in scene["keyframes"]}
    if not set(names) <= set(frames):
        raise _Blocked("Missing recorded opening phase")
    times = np.array([frames[k]["st"] for k in names])
    times -= times[0]
    if not np.all(np.diff(times) > 0):
        raise _Blocked("Recorded physics times must strictly increase")
    coordinates, loads, sites = [], [], None
    for row in sequence:
        accepted = row["assignment"]
        ref = row["refinement"]
        if (not accepted["feasible"] or not accepted["certificate"]["feasible"] or not ref["feasible"]
                or ref["frame"] != row["frame"]):
            raise _Blocked("Uncertified keyframe or mismatched refinement")
        postures, contacts, profile = accepted["postures"], ref["contacts"], row["proposal"]["profile"]
        if not len(postures) == len(contacts) == len(profile) == len(set(accepted["arms"])):
            raise _Blocked("Inconsistent assignment")
        torques = np.asarray(accepted["certificate"]["torques_Nm"])
        if torques.ndim != 2 or torques.shape[1] != 7 * len(postures) or not np.isfinite(torques).all():
            raise _Blocked("Missing torque witnesses matching the assignment")
        # The vertex set is symmetric. Its mean reaction satisfies nominal equilibrium.
        nominal = torques.mean(axis=0).reshape(len(postures), 7)
        active, local = {}, {}
        for i, (p, c, request) in enumerate(zip(postures, contacts, profile)):
            arm, kind, link = p["arm"], p["kind"], p["link"]
            if (arm != accepted["arms"][i] or c["kind"] != kind or c["link"] != link
                    or kind != workcell.arms[arm]["spec"]["kind"]):
                raise _Blocked("Posture is not bound to the selected contact")
            points = [c["position_local_m"]]
            if kind == "G":
                points.append(c["opposite_pad_local_m"])
            limit_key = "closing_force_per_finger_N" if kind == "G" else "point_normal_max_N"
            force_limit = min(ref["settings"][limit_key], request.get("force_limit_n", ref["settings"][limit_key]))
            friction = min(ref["settings"]["friction"], request.get("friction", ref["settings"]["friction"]))
            local[arm] = dict(kind=kind, link=link, points=np.asarray(points),
                              tool_centers=np.asarray(c.get("pad_centers_local_m", points)),
                              force_limit=force_limit, friction=friction)
            active[arm] = (p, nominal[i])
        if sites is None:
            sites = local
        if local.keys() != sites.keys() or any(s["kind"] != local[a]["kind"] or s["link"] != local[a]["link"]
                or s["force_limit"] != local[a]["force_limit"] or s["friction"] != local[a]["friction"]
                or not np.allclose(s["points"], local[a]["points"], rtol=0, atol=1e-6)
                for a, s in sites.items()):
            raise _Blocked("Arm, material contact, or capabilities change without an acquisition plan")
        qrow, trow = [], []
        for arm, entry in workcell.arms.items():
            model = entry["model"]
            if arm in active:
                p, effort = active[arm]
                fingers = [p["finger_joint_m"]] * 2 if p["kind"] == "G" else []
                q = np.r_[p["q"], fingers]
                extra = effort - model.gravity(q)[:7]
            else:
                fingers = [.04, .04] if entry["spec"]["kind"] == "G" else []
                q = np.r_[entry["spec"]["q_seed"], fingers]
                extra = np.zeros(7)
            if len(q) != model.n or not np.isfinite(q).all() or np.any((q < model.lower) | (q > model.upper)):
                raise _Blocked("Joint position outside the hardware range")
            qrow.extend(q)
            trow.extend(np.r_[extra, np.zeros(len(fingers))])
        coordinates.append(qrow)
        loads.append(trow)
    q = np.asarray(coordinates)
    vel_limits = np.concatenate([e["model"].velocity for e in workcell.arms.values()])
    # The quintic smoothstep has peak normalized speed 1.875.
    if interpolated and np.any(1.875 * np.abs(np.diff(q, axis=0)) / np.diff(times)[:, None] > vel_limits):
        raise _Blocked("Interpolated motion exceeds URDF joint velocity limits")
    F = [frames[n] for n in names]
    poses = np.stack([workcell.registration @ f["world_from_link"]["top" if assembly else "base"] for f in F])
    return (names, times, q, np.asarray(loads), sites, F, poses,
            Slerp(times, Rotation.from_matrix(poses[:, :3, :3])))


def _sample(path, t):
    names, times, q, loads, sites, frames, poses, rotations = path
    k = np.clip(times.searchsorted(t, side="right") - 1, 0, len(times) - 2)
    dt = times[k+1] - times[k]
    u = np.clip((t - times[k]) / dt, 0., 1.)
    blend = u**3 * (10 - 15*u + 6*u*u)
    rate = 30 * u**2 * (1-u)**2 / dt
    alpha = lambda values: values[k] + blend * (values[k+1] - values[k])
    rot = rotations(times[k] + np.clip(blend, 0., 1.) * dt)
    return (alpha(q), rate * (q[k+1] - q[k]), alpha(loads), alpha(poses[:, :3, 3]), rot,
            alpha(np.array([f["hinge_rad"] for f in frames])) if "hinge_rad" in frames[0] else None)


class _CitoReference:
    """Native optimized states and interval controls on their solver clock."""
    def __init__(self, trajectory, path, cell):
        if trajectory.get("accepted") is not True:
            raise _Blocked("CITO did not accept its solution")
        names, key_times, key_q, _, sites, frames, recorded, _ = path
        self.times = np.asarray(trajectory["time_s"], dtype=float)
        n = len(self.times)
        if (n < 2 or self.times.shape != (n,) or not np.isfinite(self.times).all()
                or abs(self.times[0]) > 1e-8 or abs(self.times[-1]-key_times[-1]) > 1e-6
                or min(np.diff(self.times)) <= 0):
            raise _Blocked("CITO timing and the recorded opening interval disagree")
        self.assembly="top" in frames[0]["world_from_link"]
        tracks=trajectory.get("object_world_from_link",{}) if self.assembly else {"base":trajectory["object_world_from_base"]}
        self.tracks={}
        for link in (("top","leg") if self.assembly else ("base",)):
            poses=np.asarray(tracks.get(link))
            if poses.shape!=(n,4,4) or not np.isfinite(poses).all():
                raise _Blocked("Invalid CITO pose track")
            R=poses[:,:3,:3]
            if (not np.allclose(R @ R.transpose(0,2,1), np.eye(3), atol=1e-5)
                    or np.any(np.linalg.det(R) < .9999)
                    or not np.allclose(poses[:, 3], [0,0,0,1], atol=1e-6)):
                raise _Blocked("Invalid rigid transforms in CITO object states")
            start=cell.registration@frames[0]["world_from_link"][link] if self.assembly else recorded[0]
            if (np.linalg.norm(poses[0,:3,3]-start[:3,3])>.001 or
                    Rotation.from_matrix(R[0].T@start[:3,:3]).magnitude()>.01):
                raise _Blocked("CITO first object state does not match the recorded start")
            self.tracks[link]=(poses,Slerp(self.times,Rotation.from_matrix(R)))
        self.poses,self.rotation=self.tracks["top" if self.assembly else "base"]
        if self.assembly:
            self.initial_twist=trajectory["initial_body_twist_local"]
            for name in self.tracks:
                twist=np.asarray(self.initial_twist[name])
                if twist.shape!=(6,) or not np.isfinite(twist).all():
                    raise _Blocked("Invalid free body twist")
        else:
            self.angles=np.asarray(trajectory["hinge_rad"])
            if self.angles.shape!=(n,) or not np.isfinite(self.angles).all() or abs(self.angles[0]-frames[0]["hinge_rad"])>.01:
                raise _Blocked("Invalid CITO hinge state")
        self.q = np.tile(key_q[0], (n, 1))
        self.v = np.zeros_like(self.q)
        self.tau = np.zeros((n-1, self.q.shape[1]))
        self.feed_torque = np.zeros(self.q.shape[1], dtype=bool)
        self.initial_object_v = np.asarray(trajectory.get("object_twist_world", [[0.]*6])[0])
        self.initial_hinge_v = float(trajectory.get("hinge_velocity_rad_s", [0.])[0])
        if (self.initial_object_v.shape != (6,) or not np.isfinite(self.initial_object_v).all()
                or not np.isfinite(self.initial_hinge_v)):
            raise _Blocked("Invalid CITO initial object velocity")
        start = 0
        for arm, entry in cell.arms.items():
            m = entry["model"]
            if arm in sites:
                if not all(arm in trajectory[k] for k in ("arm_q", "arm_dq", "arm_tau")):
                    raise _Blocked("Missing active arm in CITO states or controls")
                q, v, tau = (np.asarray(trajectory[k][arm]) for k in ("arm_q","arm_dq","arm_tau"))
                if (q.shape != (n,7) or v.shape != (n,7) or tau.shape != (n-1,7)
                        or not all(np.isfinite(a).all() for a in (q, v, tau))):
                    raise _Blocked("Invalid CITO arm states or controls")
                if (np.any(q < m.lower[:7]-1e-6) or np.any(q > m.upper[:7]+1e-6)
                        or np.any(np.abs(v) > m.velocity[:7]+1e-5)
                        or np.any(np.abs(np.diff(q, axis=0))/np.diff(self.times)[:,None] > m.velocity[:7]+1e-4)
                        or np.any(np.abs(tau) > m.effort[:7]+1e-4)):
                    raise _Blocked("CITO trajectory exceeds a URDF joint bound")
                sl = slice(start, start+7)
                self.q[:, sl], self.v[:, sl], self.tau[:, sl] = q, v, tau
                self.feed_torque[sl] = True
            start += m.n

    def sample(self, t):
        t = np.clip(t, self.times[0], self.times[-1])
        k = np.clip(self.times.searchsorted(t, side="right") - 1, 0, len(self.times) - 2)
        u = (t - self.times[k]) / (self.times[k+1] - self.times[k])
        def interp(a):
            return a[k] + u * (a[k+1] - a[k])
        if self.assembly:
            leg,rotation=self.tracks["leg"]
            secondary=(interp(leg[:,:3,3]),rotation(t))
        else:
            secondary=interp(self.angles)
        return (interp(self.q), interp(self.v), self.tau[k], interp(self.poses[:, :3, 3]),
                self.rotation(t), secondary)


def _body_name(link):
    return ("s1_" if link in ("top","leg") else "s2_")+link


def _geometry_residuals(data, sites):
    """Registered fingertip/pad centers against the same material sites at the reference pose."""
    errors = {}
    for arm, site in sites.items():
        b = data.body(_body_name(site["link"]))
        R = np.asarray(b.xmat).reshape(3, 3)
        goals = site.get("tool_centers", site["points"]) @ R.T + b.xpos
        if site["kind"] == "P":
            errors[arm] = float(np.linalg.norm(data.body(arm + "_tip").xpos - goals[0]))
            continue
        names = _tool_geoms(arm, "G")
        pads = [data.geom(name) for name in names]
        surfaces = []
        for i, pad in enumerate(pads):
            axis = np.asarray(pad.xmat).reshape(3, 3)[:, 1]
            toward = pads[1 - i].xpos - pad.xpos
            inner = pad.xpos + np.sign(toward @ axis) * data.model.geom_size[pad.id, 1] * axis
            surfaces.append(inner)
        direct = np.linalg.norm(np.asarray(surfaces) - goals, axis=1)
        swapped = np.linalg.norm(np.asarray(surfaces) - goals[::-1], axis=1)
        errors[arm] = float(min(direct.max(), swapped.max()))
    return errors


def vertical_support_N(contact_frame, wrench, object_is_geom2):
    """Positive means that the physical tip is carrying some of the box weight."""
    force = np.asarray(contact_frame).reshape(3, 3).T @ wrench[:3]
    return float(force[2] if object_is_geom2 else -force[2])


def _contacts(model, data, sites, ids, *, measure, support=None):
    import mujoco as mj

    loaded = {a: set() for a in sites}
    normal_force = {a: dict.fromkeys(_tool_geoms(a, s["kind"]), 0.) for a, s in sites.items()}
    unexpected = {}
    for i, c in enumerate(data.contact):
        pair = tuple(ids[int(g)] for g in (c.geom1, c.geom2))
        obj = next((n for n in pair if n.startswith(("s1_","s2_"))), None)
        if obj is not None:
            link = obj.split("_")[1]
            if link.startswith("leg") and model.body(int(model.geom(obj).bodyid[0])).name=="s1_leg":
                link = "leg"
            tool = pair[0] if obj == pair[1] else pair[1]
            arm = tool.split("_")[0]
            if arm in sites and link == sites[arm]["link"] and tool in _tool_geoms(arm, sites[arm]["kind"]):
                b = data.body(_body_name(link))
                hit = np.asarray(b.xmat).reshape(3, 3).T @ (c.pos - b.xpos)
                distances = np.linalg.norm(sites[arm]["points"] - hit, axis=1)
                j = int(distances.argmin())
                tolerance = POINT_SITE_TOL_M if sites[arm]["kind"] == "P" else .013
                if distances[j] <= tolerance and c.dist >= -MAX_PENETRATION_M:
                    if measure:
                        wrench = np.zeros(6)
                        mj.mj_contactForce(model, data, i, wrench)
                        if support is not None and arm in support:
                            support[arm] += vertical_support_N(data.contact.frame[i], wrench, obj == pair[1])
                        if wrench[0] > MIN_LOADED_N:
                            loaded[arm].add((tool, j))
                            normal_force[arm][tool] += wrench[0]
                    continue
        mounting = next((n.split("_")[0] for n in pair if n.endswith("_panda_link0_collision_0")), None)
        if mounting and ("floor" in pair or mounting + "_pedestal" in pair):
            continue
        if c.dist < -MAX_PENETRATION_M:
            key = "/".join(sorted(pair))
            unexpected[key] = min(unexpected.get(key, 0.), float(c.dist))
    flags = {}
    for arm, pairs in loaded.items():
        if sites[arm]["kind"] == "P":
            flags[arm] = bool(pairs)
        else:
            left, right = _tool_geoms(arm, "G")
            flags[arm] = ((left, 0) in pairs and (right, 1) in pairs or
                          (left, 1) in pairs and (right, 0) in pairs)
    return flags, normal_force, unexpected


def replay_sequence(scene, sequence, workcell, *, reference_root, output_dir=None, trajectory=None, preflight_only=False):
    """Return status even when preflight rejects a sequence; never advance a rejected plan."""
    import mujoco as mj

    report = dict(status="preflight_rejected", motion_executed=False, passed=False,
                  full_cito_executed=False, object_actuated=False, starts_at_recorded_keyframe=True)
    try:
        path = _path(scene, sequence, workcell, interpolated=trajectory is None)
        cito = _CitoReference(trajectory, path, workcell) if trajectory is not None else None
        sample = cito.sample if cito is not None else lambda t: _sample(path, t)
        names, times, _, _, sites, frames, _, _ = path
        model, geometry, xml = _compile(scene, frames[0], workcell, reference_root, sites)
    except _Blocked as err:
        return {**report, "reason": str(err)}
    assembly=scene.get("task")=="assembly"
    prefix="s1" if assembly else "s2"
    report.update(phases=names, geometry=geometry, duration_s=float(times[-1]),
                  controller=("URDF effort-bounded joint PD + optimized interval torques" if cito else
                              "URDF effort-bounded joint PD + gravity/bias and nominal static load feedforward"),
                  motion_reference=("upstream CITO optimized joint and object states" if cito else
                                    "piecewise quintic joint interpolation, no task-motion optimization"),
                  cito_trajectory_used=bool(cito), full_cito_executed=bool(cito and tuple(names) == OPENING),
                  collision_check_spacing_s=PREFLIGHT_DT,
                  thresholds=dict(max_base_translation_error_m=.02, max_base_rotation_error_rad=.10,
                                  terminal_hinge_error_rad=float(np.deg2rad(2)), minimum_contact_fraction=.95,
                                  unexpected_penetration_m=MAX_PENETRATION_M,
                                  planned_site_tracking_error_m=.003, force_limit_tolerance_N=.1))
    if assembly:
        report["thresholds"].pop("terminal_hinge_error_rad")
        report["thresholds"]["seat"]=scene["assembly"]["criteria"]
        report["full_cito_executed"]=bool(cito)
    data = mj.MjData(model)
    ids = [model.geom(i).name for i in range(model.ngeom)]
    joints, actuators, kp, kd, limits, preload = [], [], [], [], [], []
    for arm, entry in workcell.arms.items():
        m = entry["model"]
        for name, limit in zip(m.joint_names, m.effort):
            joints.append(model.joint(arm + "_" + name).id)
            actuators.append(model.actuator(arm + "_motor_" + name).id)
            finger = "finger_joint" in name
            kp.append(6000. if finger else 400.)
            kd.append(10. if finger else 30.)
            site = sites.get(arm)
            limits.append(min(limit, site["force_limit"]) if finger and site else limit)
            # Squeeze via the two physical finger motors.
            preload.append(min(.003, limits[-1]/6000) if finger and site else 0.)
    qa, va = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    if not assembly:
        hinge_addr=model.joint("s2_hinge").qposadr.item()

    def set_pose(data,pos,rot,secondary,initialize=False):
        tracks=([("s1_top_free",pos,rot),("s1_leg_free",*secondary)] if assembly
                else [("s2_free",pos,rot)])
        for joint,xyz,R in tracks:
            addr=model.joint(joint).qposadr.item()
            data.qpos[addr:addr+7]=np.r_[xyz,np.roll(R.as_quat(),1)]
            if initialize and cito:
                dof=model.joint(joint).dofadr.item()
                if assembly:
                    twist=np.asarray(cito.initial_twist[joint.split("_")[1]])
                    data.qvel[dof:dof+6]=np.r_[R.apply(twist[3:]),twist[:3]]
                else:
                    data.qvel[dof:dof+6]=np.r_[cito.initial_object_v[:3],rot.inv().apply(cito.initial_object_v[3:])]
        if not assembly:
            data.qpos[hinge_addr]=secondary
            if initialize and cito:
                data.qvel[model.joint("s2_hinge").dofadr.item()]=cito.initial_hinge_v
    # Preflight uses a separate state with prescribed geometry. The following
    # measured rollout starts from a fresh data instance after all checks pass.
    preflight = np.linspace(0, times[-1], int(np.ceil(times[-1] / PREFLIGHT_DT)) + 1)
    for t in np.unique(np.r_[preflight, cito.times if cito else times]):
        q, _, _, pos, rot, angle = sample(t)
        data.qpos[qa] = q
        set_pose(data,pos,rot,angle)
        mj.mj_forward(model, data)
        residuals = _geometry_residuals(data, sites)
        if max(residuals.values()) > .003:
            return {**report, "reason": "planned tip or pad center leaves its material contact site",
                    "at_s": float(t), "site_tracking_errors_m": residuals}
        _, _, bad = _contacts(model, data, sites, ids, measure=False)
        if bad:
            return {**report, "reason": "interpolated path collision", "at_s": float(t),
                    "unexpected_penetration_m": bad}

    if preflight_only:
        return {**report, "status": "preflight_accepted"}
    data = mj.MjData(model)
    q, v, _, pos, rot, angle = sample(0.)
    data.qpos[qa] = q
    data.qvel[va] = v
    if cito:
        set_pose(data,pos,rot,angle,initialize=True)
    mj.mj_forward(model, data)
    kp, kd, limits = np.asarray(kp), np.asarray(kd), np.asarray(limits)
    finger_preload = np.asarray(preload)
    counts = {a: 0 for a in sites}
    peak = {a: 0. for a in sites}
    require_bottom = sequence[0]["proposal"].get("bottom_support_required", False)
    support_trace = {a: [] for a,s in sites.items() if s["kind"] == "P" and s["link"] in ("base","top")}
    if require_bottom and len(support_trace) != 1:
        raise ValueError("Expected exactly one bottom support tip")
    nsteps = int(np.ceil(times[-1] / DT))
    warnings = np.array([w.number for w in data.warning])
    telemetry, terminal, max_pe, max_re = [], [], 0., 0.
    measured_t, measured_q, efforts = [float(data.time)], [data.qpos.copy()], []
    bad_contacts = {}
    failure = None
    seated_steps, longest, seat = 0,0,None
    if assembly:
        from desk import measured_seat
    for step in range(nsteps):
        q, v, ff, _, _, _ = sample(min(data.time, times[-1]))
        feed = (np.where(cito.feed_torque, ff, data.qfrc_bias[va]) if cito else data.qfrc_bias[va] + ff)
        command = feed + kp * (q - finger_preload - data.qpos[qa]) + kd * (v - data.qvel[va])
        data.ctrl[actuators] = np.clip(command, -limits, limits)
        mj.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or np.any(np.array([w.number for w in data.warning]) > warnings):
            failure = "MuJoCo solver warning or nonfinite state"
            break
        # mj_step leaves derived transforms at the pre-integration state.
        mj.mj_forward(model, data)
        measured_t.append(float(data.time))
        measured_q.append(data.qpos.copy())
        efforts.append(data.actuator_force[actuators].copy())
        t = min(data.time, times[-1])
        _, _, _, goal, target_rot, target_angle = _sample(path, t)
        body = data.body("s1_top" if assembly else "s2_base")
        pe = float(np.linalg.norm(body.xpos - goal))
        re = float((target_rot.inv() * Rotation.from_matrix(np.asarray(body.xmat).reshape(3, 3))).magnitude())
        max_pe, max_re = max(max_pe, pe), max(max_re, re)
        if not assembly:
            angle = float(data.qpos[hinge_addr])
        support = dict.fromkeys(support_trace, 0.)
        flags, force, bad = _contacts(model, data, sites, ids, measure=True, support=support)
        for arm, upward in support.items():
            support_trace[arm].append(upward)
        for a in sites:
            counts[a] += int(flags[a])
            peak[a] = max(peak[a], *force[a].values())
        for key, val in bad.items():
            bad_contacts[key] = min(bad_contacts.get(key, 0.), val)
        if assembly:
            seat=measured_seat(scene,data,model,ids)
            held=all(flags.values()) and (not require_bottom or min(support.values())>MIN_LOADED_N)
            seated_steps=seated_steps+1 if held and seat["seated"] else 0
            longest=max(seated_steps,longest)
            values=[seat["distance_m"],seat["socket_normal_force_N"]]
        else:
            if t >= max(0., times[-1] - .2):
                terminal.append(abs(angle - target_angle))
            values=[angle,float(target_angle)]
        if step % 10 == 0 or step == nsteps-1 or bad:
            telemetry.append([float(t), *values, *body.xpos.tolist(),
                              *body.xquat.tolist(), pe, re, *[float(flags[a]) for a in sites]])
        excess = [a for a in sites if peak[a] > sites[a]["force_limit"] + .1]
        if excess:
            failure = "measured normal load exceeds declared tip or per-pad bound: " + ", ".join(excess)
            break
        if bad:
            failure = "unexpected collision during replay"
            break
    fractions = {a: counts[a] / (step + 1) for a in counts}
    terminal_error = max(terminal) if terminal else None
    if assembly:
        report.update(final_pair=seat, final_seated_s=seated_steps*DT, longest_seated_s=longest*DT)
        if failure is None and seated_steps*DT < scene["assembly"]["criteria"]["hold_s"]:
            failure="insufficient final interval with loaded socket and aligned connectors"
    if failure is None and ((not assembly and (terminal_error is None or terminal_error >= np.deg2rad(2))) or max_pe >= .02
                            or max_re >= .10 or min(fractions.values()) <= .95):
        failure = "physical tracking or loaded-contact criterion failed"
    if support_trace:
        report["tip_upward_force_mean_N"] = {a: float(np.mean(v)) if v else None for a,v in support_trace.items()}
        fractions_up = {a: float(np.mean(np.asarray(v) > MIN_LOADED_N)) if v else 0. for a,v in support_trace.items()}
        report["tip_upward_fraction"] = fractions_up
        if require_bottom:
            report["thresholds"]["tip_upward_force_N"] = MIN_LOADED_N
            if failure is None and min(fractions_up.values()) <= .95:
                failure = "bottom tip did not maintain upward load"
    complete = assembly or tuple(names) == OPENING
    if not assembly:
        report.update(full_opening_and_hold=complete,final_hinge_rad=float(data.qpos[hinge_addr]),
                      requested_final_hinge_rad=float(frames[-1]["hinge_rad"]),terminal_hinge_error_rad=terminal_error)
    success="insertion_passed" if assembly else ("opening_passed" if complete else "partial_interval_passed")
    report.update(motion_executed=True, passed=failure is None and complete,
                  status="replay_failed" if failure else success, interval_passed=failure is None,
                  reason=failure,elapsed_s=float(data.time),
                  max_base_translation_error_m=max_pe, max_base_rotation_error_rad=max_re,
                  loaded_contact_fraction=fractions, peak_normal_force_per_tip_or_pad_N=peak,
                  unexpected_penetration_m=bad_contacts, actuator_limits_applied=True)
    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / f"{prefix}_replay_scene.xml").write_text(xml)
        np.savez_compressed(output / f"{prefix}_replay_trace.npz", samples=np.asarray(telemetry),
                            time_s=measured_t, qpos=measured_q, actuator_force=efforts,
                            tip_arms=list(support_trace), tip_upward_N=np.asarray(list(support_trace.values())).T,
                            actuators=[model.actuator(i).name for i in actuators],
                            columns=["t_s", *(["peg_gap_m","socket_force_N"] if assembly else ["hinge_rad","goal_rad"]), "base_x", "base_y", "base_z",
                                     "base_qw", "base_qx", "base_qy", "base_qz", "position_error_m",
                                     "rotation_error_rad", *[a+"_loaded" for a in sites]])
    return report


def endpoint_screen(scene, frame, workcell, root, contacts, profiles):
    """Check each IK branch before spending the solver budget or discarding the grasp."""
    import mujoco as mj
    cache={}
    def check(postures):
        by_arm={p['arm']:p for p in postures}
        key=tuple(by_arm)
        if key not in cache:
            sites={}
            for p,c,profile in zip(postures,contacts,profiles,strict=True):
                points=[c['position_local_m']]
                if c['kind']=='G':
                    points.append(c['opposite_pad_local_m'])
                sites[p['arm']]=dict(kind=c['kind'],link=c['link'],points=np.array(points),
                                     tool_centers=np.array(c.get('pad_centers_local_m',points)),
                                     friction=profile['friction'])
            model,_,_=_compile(scene,frame,workcell,root,sites)
            cache[key]=(model,mj.MjData(model),sites,[model.geom(i).name for i in range(model.ngeom)])
        model,data,sites,ids=cache[key]
        for arm,entry in workcell.arms.items():
            p=by_arm[arm]
            values=p['q']+([p['finger_joint_m']]*2 if p['kind']=='G' else [])
            for name,value in zip(entry['model'].joint_names,values,strict=True):
                data.joint(arm+'_'+name).qpos[0]=value
        mj.mj_forward(model,data)
        residuals=_geometry_residuals(data,sites)
        _,_,bad=_contacts(model,data,sites,ids,measure=False)
        if bad or max(residuals.values())>.003:
            return dict(unexpected_penetration_m=bad,site_tracking_errors_m=residuals)
        return None
    return check
