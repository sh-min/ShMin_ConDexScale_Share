"""Independent peg insertion trials with passive parts and finite-force tools."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial import QhullError
from scipy.spatial.transform import Rotation, Slerp
import trimesh

from grasp import load_mesh, sha
from robot import ASSETS, PandaReach, _matrix, _packed, _pair_geometry, _pose
from s2_panda_reach import ROBOTIQ_MOUNT_ROTATION

DT = .0005
SETTLE = .30
MIN_PAD_FORCE_N = .10
WRIST_K = (6500., 100.)
WRIST_MASS = 2.
WRIST_INERTIA = .02
WRIST_LIMIT = (150., 20.)
FINGER_FORCE_LIMIT = 60.
PAD_CLOSE_M = .002
PAD_K = FINGER_FORCE_LIMIT / PAD_CLOSE_M
PAD_D = 20.
TIP_SLIDING_FRICTION = 1.0
MIN_SUPPORT_FORCE_N = .10


class CollisionInputError(ValueError):
    """The source geometry does not have a usable collision representation."""


def _vec(values):
    return " ".join(format(float(x), ".15g") for x in values)


def _pose_attrs(matrix):
    p = _packed(matrix)
    return {"pos": _vec(p[:3]), "quat": _vec([p[6], *p[3:6]])}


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
                                  f"supply --collision-dir containing {path.stem}/manifest.json")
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


def _add_object(body, asset, name, mass, friction, geometry):
    mesh, pieces, _ = geometry
    if not np.isfinite(mass) or mass <= 0:
        raise CollisionInputError(f"Missing physical mass for {name}")
    inertia = mesh.moment_inertia * mass/mesh.volume
    full = [inertia[0,0], inertia[1,1], inertia[2,2], inertia[0,1], inertia[0,2], inertia[1,2]]
    ET.SubElement(body, "inertial", mass=str(mass), pos=_vec(mesh.center_mass), fullinertia=_vec(full))
    for i, (kind, *shape) in enumerate(pieces):
        gid = f"{name}_geom_{i}"
        opt = {"name": gid, "mass": "0", "contype": "1", "conaffinity": "3",
               "friction": _vec([friction,.005,.0001]), "condim": "3"}
        if kind == "box":
            center, half = shape
            ET.SubElement(body, "geom", **opt, type="box", pos=_vec(center), size=_vec(half))
        else:
            chunk = shape[0]
            ET.SubElement(asset, "mesh", name=gid, vertex=_vec(chunk.vertices.ravel()),
                          face=" ".join(str(i) for i in chunk.faces.ravel()))
            ET.SubElement(body, "geom", **opt, type="mesh", mesh=gid)


def _add_wrist(world, robot, side, target, width):
    # Recover the same four pad boxes used during this TCP's IK at this aperture.
    flange_tcp, profile = robot._pad_frame(width)
    native = robot._native_gripper()
    native_data = mj.MjData(native)
    native_data.qpos[:] = profile["native_joint_qpos_rad"]
    mj.mj_forward(native, native_data)
    tcp_from_native = np.linalg.inv(flange_tcp) @ _matrix(ROBOTIQ_MOUNT_ROTATION, np.zeros(3))
    wrist = ET.SubElement(world, "body", name=f"{side}_wrist", **_pose_attrs(target))
    ET.SubElement(wrist, "freejoint", name=f"{side}_drive")
    ET.SubElement(wrist, "inertial", pos="0 0 0", mass=str(WRIST_MASS), diaginertia=".02 .02 .02")
    for finger in ("left","right"):
        name = f"{side}_{finger}"
        # The TCP +Y axis points towards the left finger, so its closing direction is -Y.
        sign = -1 if finger == "left" else 1
        jaw = ET.SubElement(wrist, "body", name=name)
        ET.SubElement(jaw, "joint", name=name, type="slide", axis=f"0 {sign} 0",
                      limited="true", range="-.003 .003", damping="1")
        positions = []
        for j in (1,2):
            g = native_data.geom(f"{finger}_pad{j}")
            tf = tcp_from_native @ _matrix(g.xmat.reshape(3,3), g.xpos)
            positions.append(tf[:3,3])
            ET.SubElement(jaw, "geom", name=f"{name}_pad{j}", type="box",
                          **_pose_attrs(tf), size=_vec(native.geom_size[g.id]),
                          friction=_vec(native.geom_friction[g.id]), condim="4",
                          contype="2", conaffinity="1", priority="1", mass="0")
        mean = np.mean(positions,axis=0)
        if mean[1] * sign >= 0:
            raise ValueError("Native gripper's finger side does not agree with planned TCP closing axis")
        ET.SubElement(jaw, "inertial", pos=_vec(mean), mass=".056", diaginertia=".000025 .000025 .000025")


@lru_cache(maxsize=1)
def _support_tip_radius():
    sphere = ET.parse(ASSETS / "spherical_tip.urdf").find(".//link[@name='tool']/collision/geometry/sphere")
    if sphere is None:
        raise CollisionInputError("The support tool URDF is missing its collision sphere")
    radius = float(sphere.get("radius", "nan"))
    if not np.isfinite(radius) or radius <= 0:
        raise CollisionInputError("The support tool URDF needs a positive sphere radius")
    return radius


def _add_support_tip(world, side, center_pose):
    wrist = ET.SubElement(world, "body", name=f"{side}_wrist", **_pose_attrs(center_pose))
    ET.SubElement(wrist, "freejoint", name=f"{side}_drive")
    ET.SubElement(wrist, "inertial", pos="0 0 0", mass=str(WRIST_MASS), diaginertia=".02 .02 .02")
    # The commanded origin is the sphere centre. Only the contact end of the tool
    # is included in this floating-wrist diagnostic.
    ET.SubElement(wrist, "geom", name=f"{side}_support_tip", type="sphere", size=str(_support_tip_radius()),
                  friction=_vec([TIP_SLIDING_FRICTION, 0., 0.]), condim="3",
                  contype="2", conaffinity="1", priority="1", mass="0")


def _make_scene(ep, seg, row, cell, reports, mesh_dir, collision_dir, *, tcp_key="world_from_tcp_fk"):
    top, leg, socket = seg["top_part"], seg["leg"], seg["socket"]
    fixed = _attached(seg, ep)
    friction = ep.get("part_sliding_friction")
    if friction is None or not np.isfinite(friction) or friction < 0:
        raise CollisionInputError("Missing or invalid part sliding friction in the recording contact header")
    root = ET.Element("mujoco", model="table_insertion")
    ET.SubElement(root, "compiler", angle="radian", fusestatic="false", inertiafromgeom="false")
    ET.SubElement(root, "option", timestep=str(DT), gravity="0 0 -9.81", iterations="100")
    asset = ET.SubElement(root,"asset")
    world = ET.SubElement(root,"worldbody")
    parent = None
    checks = {}
    for part in [top, *[p for p in fixed if p != top], leg]:
        meta = ep["parts"][part]
        path = mesh_dir/(meta["mesh_name"]+".obj")
        if part in reports and reports[part]["mesh_sha256"] != sha(path):
            raise CollisionInputError(f"{part}: CAD differs from the grasp evaluation")
        try:
            geometry = _collision(path, meta["scale"], collision_dir)
        except ValueError as exc:
            raise CollisionInputError(f"Invalid collision geometry for {part}: {exc}") from exc
        world_pose = cell @ _pose(seg["initial_poses"][part])
        body_pose = world_pose if part in (top,leg) else np.linalg.inv(top_world) @ world_pose
        body = ET.SubElement(world if part in (top,leg) else parent, "body", name=part, **_pose_attrs(body_pose))
        if part in (top,leg):
            ET.SubElement(body,"freejoint",name=f"{part}_free")
        if part == top:
            parent, top_world = body, world_pose
        _add_object(body, asset, part, meta["mass_kg"], friction, geometry)
        checks[part] = {"mode":geometry[2], "pieces":len(geometry[1]), "mass_kg":meta["mass_kg"],
                        "source_sha256":sha(path)}
        if geometry[2].startswith("approx_"):
            spec = json.loads((collision_dir/path.stem/"manifest.json").read_bytes())
            checks[part].update(proxy_vertices_sha256=spec["vertices_sha256"],
                                component_scale=meta["scale"], unscaled_proxy_validation=spec["validation"])
        if part == socket:
            checks[part]["verified_open_bore_samples"] = _check_bore(*geometry[:2], _pose(meta["anchors"]["HOLE"]))
    robot = PandaReach(ASSETS/"panda.urdf", ASSETS/"spherical_tip.urdf", ASSETS/"2f85.xml")
    support_side = row.get("support_tip", {}).get("side")
    if support_side is not None and row["side_to_part"].get(support_side) != top:
        raise ValueError("The support tip must take the tabletop side")
    for side, part in row["side_to_part"].items():
        target = _pose(row["samples"][0]["arms"][side][tcp_key])
        if side == support_side:
            _add_support_tip(world, side, target)
            continue
        sel = reports[part]["selected"]
        if sel["anchor_point_index"] != row["learned_grasps"][part]["anchor_point_index"]:
            raise ValueError("Grasp and trajectory refer to different learned anchors")
        _add_wrist(world, robot, side, target, sel["jaw_width_m"])
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode")), checks


def _references(samples, side, steps, *, tcp_key="world_from_tcp_fk"):
    times = np.array([s["st_s"] for s in samples])
    times -= times[0]
    if len(times) < 2 or (np.diff(times)<=0).any():
        raise ValueError("Expected at least two successive robot reference samples")
    tt = np.clip(steps-SETTLE, 0., times[-1])
    path = np.array([s["arms"][side][tcp_key] for s in samples])
    xyz = np.column_stack([np.interp(tt,times,v) for v in path[:,:3].T])
    rot = Slerp(times,Rotation.from_quat(path[:,3:]))(tt)
    linear = np.vstack([(xyz[1:]-xyz[:-1])/DT, np.zeros(3)])
    # Body-local angular velocity of the commanded wrist.
    angular = np.vstack([(rot[:-1].inv()*rot[1:]).as_rotvec()/DT, np.zeros(3)])
    return xyz,rot,linear,angular


def _norm_limit(x, limit):
    return x * min(1., limit/max(np.linalg.norm(x),1e-12))


def _rates(data, wrist, jaw, refs, index, *, support_side=None, support_drive_limit=0.):
    kd = 2*np.sqrt([WRIST_K[0]*WRIST_MASS, WRIST_K[1]*WRIST_INERTIA])
    for side, (q,v) in wrist.items():
        target_p, target_r, vel, omega = refs[side]
        current = Rotation.from_quat(data.qpos[q + np.array([4,5,6,3])])
        err = current.inv() * target_r[index]
        force = WRIST_K[0]*(target_p[index]-data.qpos[q:q+3]) + kd[0]*(vel[index]-data.qvel[v:v+3])
        if side == support_side:
            # Bound the drive before adding compensation for the wrist's own weight.
            force = _norm_limit(force, support_drive_limit) + [0., 0., WRIST_MASS * 9.81]
        else:
            force = _norm_limit(force + [0., 0., (WRIST_MASS + 2 * .056) * 9.81], WRIST_LIMIT[0])
        torque = WRIST_K[1]*err.as_rotvec() + kd[1]*(err.apply(omega[index])-data.qvel[v+3:v+6])
        data.qfrc_applied[v:v+6] = np.r_[force, _norm_limit(torque, WRIST_LIMIT[1])]
    for q,v in jaw.values():
        data.qfrc_applied[v] = np.clip(PAD_K*(PAD_CLOSE_M-data.qpos[q])-PAD_D*data.qvel[v],
                                      -FINGER_FORCE_LIMIT, FINGER_FORCE_LIMIT)


def _trial(ep, seg, plan, registration, reports, mesh_dir, collision_dir, *,
           tcp_key="world_from_tcp_fk", on_frame=None, fps=24):
    top, leg, socket = seg["top_part"], seg["leg"], seg["socket"]
    if on_frame is not None and not 0 < fps <= 1 / DT:
        raise ValueError("Frame rate must be positive and no faster than the physics timestep")
    model, geometry = _make_scene(ep, seg, plan, registration, reports, mesh_dir, collision_dir, tcp_key=tcp_key)
    data = mj.MjData(model)
    def addresses(j):
        return int(model.jnt_qposadr[j.id]), int(model.jnt_dofadr[j.id])
    wrist = {s:addresses(model.joint(f"{s}_drive")) for s in plan["side_to_part"]}
    support_side = plan.get("support_tip", {}).get("side")
    grippers = [side for side in wrist if side != support_side]
    jaw = {f"{s}_{finger}":addresses(model.joint(f"{s}_{finger}")) for s in grippers for finger in ("left","right")}
    pads = {model.geom(f"{name}_pad{n}").id:(name, model.body(plan["side_to_part"][name.split("_")[0]]).id)
            for name in jaw for n in (1,2)}
    parts = {p:model.body(p).id for p in (top,leg,socket)}
    tip = model.geom(f"{support_side}_support_tip").id if support_side is not None else None
    support_drive_limit = 0.
    if tip is not None:
        # Match the prior S2 support force budget of twice the supported assembly weight.
        support_drive_limit = 2. * model.body_subtreemass[parts[top]] * 9.81
    peg, hole = (_pose(ep["parts"][p]["anchors"][kind]) for p,kind in ((leg,"PEG"),(socket,"HOLE")))
    limits = ep["seat_criteria"]
    hold = float(limits["hold_s"])
    samples=plan["samples"]
    duration=samples[-1]["st_s"]-samples[0]["st_s"]
    n=int(np.ceil((SETTLE+duration+hold+.1)/DT))
    steps=DT*np.arange(n+1)
    refs={s:_references(samples,s,steps,tcp_key=tcp_key) for s in wrist}
    final_window = 0
    max_window = 0
    grip_counts = dict.fromkeys(grippers,0)
    support_count = 0
    peak_support = 0.
    peak_unintended = 0.
    moving_count = 0
    peak_load = 0.
    final = {}
    traces = []
    frame_number = 0

    def world(part):
        body = parts[part]
        return _matrix(data.xmat[body].reshape(3, 3), data.xpos[body])

    for i, t in enumerate(steps):
        _rates(data, wrist, jaw, refs, i, support_side=support_side, support_drive_limit=support_drive_limit)
        mj.mj_forward(model,data)
        forces=dict.fromkeys(jaw,0.)
        load=0.
        support_normal = support_upward = unintended_support = 0.
        for j in range(data.ncon):
            c = data.contact[j]
            a, b = int(c.geom1), int(c.geom2)
            ida,idb=model.geom_bodyid[[a,b]]
            if c.efc_address<0:
                continue
            f = np.zeros(6)
            mj.mj_contactForce(model, data, j, f)
            if {ida,idb}=={parts[leg],parts[socket]}:
                load+=max(0.,f[0])
            if tip is not None and tip in (a, b):
                other = idb if a == tip else ida
                normal = max(0., f[0])
                if other == parts[top]:
                    support_normal += normal
                    # Frame rows map local force axes to world axes. MuJoCo's
                    # force is positive on geom2. Read the non-scalar binding.
                    sign = 1 if a == tip else -1
                    support_upward += sign * data.contact.frame[j, 2] * normal
                else:
                    unintended_support += normal
            for gid,other in ((a,idb),(b,ida)):
                if gid in pads and pads[gid][1]==other:
                    forces[pads[gid][0]]+=max(0.,f[0])
        finite_state = np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        invalid = not finite_state or any(w.number for w in data.warning)
        if on_frame is not None and (t >= frame_number / fps or i == n or invalid):
            # MuJoCo can reset its clock and pose after a solver warning. An old/reset
            # state would misrepresent the final time in a movie.
            renderable = finite_state and abs(data.time - t) < DT / 2 and np.isfinite(data.geom_xpos).all()
            if renderable:
                on_frame(model, data, float(t))
                frame_number += 1
        if invalid:
            result = {"status": "solver_invalid", "passed": None, "steps_completed": i,
                      "t_s": float(t), "geometry": geometry}
            if on_frame is not None:
                result.update(terminal_frame_recorded=bool(renderable), frames_recorded=frame_number)
            return result
        final = _pair_geometry(world(leg), world(socket), peg, hole)
        both={side:all(forces[side+"_"+k]>MIN_PAD_FORCE_N for k in ("left","right")) for side in grippers}
        supported = tip is None or support_upward > MIN_SUPPORT_FORCE_N
        if t>=SETTLE:
            moving_count+=1
            for side in grippers:
                grip_counts[side]+=int(both[side])
            support_count += int(supported)
        seated=(t >= SETTLE and load>1e-6 and all(both.values()) and supported
                and final["distance_m"]<=limits["distance_m"]
                and final["axis_deg"]<=limits["axis_deg"] and (not seg["roll_lock"] or
                    (final["roll_deg"] is not None and final["roll_deg"]<=limits["roll_deg"])))
        final_window=final_window+1 if seated else 0
        max_window=max(max_window,final_window)
        peak_load=max(peak_load,load)
        peak_support = max(peak_support, support_normal)
        peak_unintended = max(peak_unintended, unintended_support)
        if i%round(.025/DT)==0 or i==n:
            trace = {"t_s":float(t),"pair":final,"socket_normal_force_N":float(load),"pads_N":forces}
            if tip is not None:
                trace.update(support_tip_normal_force_N=float(support_normal),
                             support_tip_upward_normal_force_N=float(support_upward),
                             support_tip_unintended_force_N=float(unintended_support))
            traces.append(trace)
        if i<n:
            mj.mj_step(model,data)
    fractions={k:n/moving_count for k,n in grip_counts.items()}
    # Two observations spaced by DT span one interval, not two.
    final_continuous=max(0,final_window-1)*DT
    support_fraction = support_count / moving_count
    passed=final_continuous>=hold and min(fractions.values())>=.90 and support_fraction>=.90
    result = {"status":"passed" if passed else "failed","passed":bool(passed),"steps_completed":n,"final_pair":final,
            "max_socket_normal_force_N":float(peak_load),"bilateral_grasp_fractions":fractions,
            "geometry":geometry,"trace":traces}
    longest_continuous = max(0, max_window - 1) * DT
    if tip is None:
        result.update(final_continuous_seated_and_gripped_s=final_continuous,
                      longest_continuous_seated_and_gripped_s=longest_continuous)
    else:
        result.update(final_continuous_seated_gripped_and_supported_s=final_continuous,
                      longest_continuous_seated_gripped_and_supported_s=longest_continuous,
                      support_tip_contact_fraction=support_fraction, max_support_tip_normal_force_N=float(peak_support),
                      max_support_tip_unintended_force_N=float(peak_unintended),
                      support_tip_drive_limit_N=float(support_drive_limit),
                      min_support_tip_upward_normal_force_N=MIN_SUPPORT_FORCE_N,
                      min_support_tip_contact_fraction=.90)
    return result


def replay_insertions(episode, grasps_by_insertion, robot_plan, *, mesh_dir, collision_dir=None):
    mesh_dir = Path(mesh_dir).resolve()
    collision_dir = Path(collision_dir).resolve() if collision_dir else None
    by_number = {x["number"]:x for x in robot_plan["insertions"]}
    cell = _pose(robot_plan["cell"]["world_from_demo"])
    results=[]
    for seg in episode["insertions"]:
        num = seg["number"]
        p = by_number[num]
        if p["status"]!="kinematically_feasible":
            result={"status":"plan_unavailable","plan_status":p["status"],"passed":None}
        else:
            try:
                result=_trial(episode,seg,p,cell,grasps_by_insertion[str(num)],mesh_dir,collision_dir)
            except (CollisionInputError, FileNotFoundError) as exc:
                result={"status":"collision_input_unavailable","reason":str(exc),"passed":None}
        results.append({"number":num,"leg":seg["leg"],"socket":seg["socket"],**result})
    valid = sum(r["passed"] is not None for r in results)
    attempted = sum(r.get("steps_completed", 0) > 0 for r in results)
    return {"status":"physics_complete" if valid == len(results) else "physics_incomplete",
            "scope":"Independent measured approach-to-seat segments. Two floating driven wrists with native pad boxes, passive free parts, fixed attached sockets and any legs already seated at segment start. No acquisition, handoff, support fixtures, full arm torque, weld of moving leg, or free release.",
            "criteria":{**episode["seat_criteria"],"min_bilateral_grip_fraction":.90,
                        "min_normal_force_each_finger_N":MIN_PAD_FORCE_N,
                        "min_leg_socket_normal_force_N":1e-6, "requires_continuous_final_seat_with_bilateral_grips":True},
            "settings":{"dt_s":DT,"settle_s":SETTLE,"extra_hold_s":.1,"gravity_m_s2":9.81,
                        "pad_force_limit_N":FINGER_FORCE_LIMIT,"wrist_force_limit_N":WRIST_LIMIT[0],
                        "wrist_torque_limit_Nm":WRIST_LIMIT[1],
                        "part_sliding_friction":episode.get("part_sliding_friction"),
                        "collision_dir":str(collision_dir) if collision_dir else None,
                        "collision_models":sorted({g["mode"] for r in results for g in r.get("geometry", {}).values()}),
                        "part_friction_source":"recorded contact header mu.part",
                        "pad_friction_source":"Robotiq 2F-85 native pad collision model"},
            "summary":{"insertions_total":len(results),"insertions_executed":attempted, "insertions_valid":valid,
                       "insertions_solver_invalid":sum(r["status"] == "solver_invalid" for r in results),
                       "independent_insertions_passed":sum(r["passed"] is True for r in results)},
            "insertions":results}
