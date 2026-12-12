"""Native upstream CITO for recorded two-body insertions and passive-hinge openings."""

import json
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from refine import RefinementSettings, _capability
from replay import _mass_and_boxes


def _text(vector):
    return " ".join(format(float(x), ".17g") for x in vector)


def _pose(position, rotation):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, position
    return T


def _origin(node, pose):
    # URDF requires Euler coordinates. At a gimbal lock SciPy returns an
    # equivalent representation with the last angle zero.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Gimbal lock detected", UserWarning)
        angles = Rotation.from_matrix(pose[:3, :3]).as_euler("xyz")
    ET.SubElement(node, "origin", xyz=_text(pose[:3, 3]), rpy=_text(angles))


def _joint(tree, kind, name, parent, child, transform):
    joint = ET.SubElement(tree, "joint", type=kind, name=name)
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    _origin(joint, transform)
    return joint


def _object_urdf(scene, first, path):
    """Calibrate the zero-angle lid transform from the first measured relative pose."""
    tree = ET.Element("robot", name="s2_recorded_box")
    for name in ("base", "lid"):
        mesh = scene["links"][name]
        com, I, _, _ = _mass_and_boxes(mesh)
        link = ET.SubElement(tree, "link", name=name)
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=_text(com))
        ET.SubElement(inertial, "mass", value=str(mesh["mass_kg"]))
        ET.SubElement(inertial, "inertia", **{key: _text([I[i, j]]) for key, i, j in (
            ("ixx", 0, 0), ("ixy", 0, 1), ("ixz", 0, 2), ("iyy", 1, 1), ("iyz", 1, 2), ("izz", 2, 2))})
    ET.SubElement(tree, "link", name="hinge_frame")
    h = scene["hinge"]
    pivot = _pose(h["origin_parent_m"], np.eye(3))
    joint = _joint(tree, "revolute", "s2_hinge", "base", "hinge_frame", pivot)
    axis = np.asarray(h["axis_parent"])
    ET.SubElement(joint, "axis", xyz=_text(axis))
    # Passive joint (zero actuation); use unrestricted velocity. No measured
    # hardware velocity limit for the hinge was provided with this VR scene.
    ET.SubElement(joint, "limit", lower=str(h["lower_rad"]), upper=str(h["upper_rad"]),
                  effort="0", velocity=str(np.finfo(np.float32).max))
    undo = _pose([0, 0, 0], Rotation.from_rotvec(-axis * first["hinge_rad"]).as_matrix())
    home = undo @ np.linalg.inv(pivot) @ first["base_from_lid"]
    _joint(tree, "fixed", "lid_mesh_pose", "hinge_frame", "lid", home)
    ET.indent(tree)
    path.write_bytes(ET.tostring(tree, encoding="utf-8", xml_declaration=True))


def _assembly(scene, first, step, workcell, directory):
    import casadi as ca
    from contact_transfer.contacts import contact_basis
    from contact_transfer.robot import Robot
    from contact_transfer.system import MechanicalSystem

    desk = scene.get("task") == "assembly"
    if desk:
        from desk import free_models
        obj = free_models(scene, directory)
    else:
        _object_urdf(scene, first, directory / "s2_object.urdf")
        obj = Robot(directory / "s2_object.urdf", floating_base=True)
    robots, held = [], []
    setting = RefinementSettings(**step["refinement"]["settings"])
    for posture, site, profile in zip(step["assignment"]["postures"], step["refinement"]["contacts"],
                                       step["proposal"]["profile"], strict=True):
        model = workcell._locked(posture["arm"], posture["finger_joint_m"])
        cap = _capability(site, profile, setting)
        position = np.asarray(site["position_local_m"])
        normal = np.asarray(site["normal_local"])
        basis = contact_basis(normal.copy())
        patch = _pose(position, basis)
        name = posture["arm"]
        if site["kind"] == "G":
            # The physical two-pad force cone lives at the jaw midpoint. Move
            # its wrench to the predicted anchor represented by the CITO contact.
            centre = _pose(site["interface_local_m"], site["rotation_local"])
            cap = replace(cap, interface_from_grasp=np.linalg.solve(patch, centre))
            Rtcp = np.asarray(posture["tcp_rotation_link"])
            tcp = _pose(centre[:3, 3] - Rtcp @ workcell.arms[name]["center"], Rtcp)
            interface = patch @ np.diag([1., -1., -1., 1.])
            T = np.linalg.solve(tcp, interface)
            tree = ET.parse(model.path)
            ET.SubElement(tree.getroot(), "link", name="s2_contact")
            _joint(tree.getroot(), "fixed", "s2_pad_interface", "tip", "s2_contact", T)
            arm_path = directory / f"{name}_held.urdf"
            tree.write(arm_path, encoding="utf-8", xml_declaration=True)
            model = Robot(arm_path, base_pose=model.base_pose, locked_joints=model.tree.locked)
            target = interface
            frame = "s2_contact"
        else:
            frame = "tip"
            target = _pose(position, posture["tcp_rotation_link"])
        robots.append(model)
        held.append(dict(name=name, frame=frame, link=site["link"], point=position, normal=normal,
                         basis=basis, cap=cap, target=target))
    if desk:
        system = MechanicalSystem([r.symbolic() for r in robots], obj.symbolic())
        task = SimpleNamespace(id="assembly", object=obj)
        return SimpleNamespace(robots=robots, task_definition=task, system=system, held=held)
    h = scene["hinge"]
    def passive(q, v):
        return ca.vertcat(ca.DM.zeros(6, 1), h["damping_Nm_s_rad"] * v[-1]
                          + h["friction_Nm"] * ca.tanh(v[-1] / .001))
    system = MechanicalSystem([r.symbolic() for r in robots], obj.symbolic(), object_passive_bias=passive)
    task = SimpleNamespace(id="box", object=obj, original=SimpleNamespace(
        data={"damping": h["damping_Nm_s_rad"], "frictionloss": h["friction_Nm"]}))
    return SimpleNamespace(robots=robots, task_definition=task, system=system, held=held)


def _polish(model, frame, pose, seed):
    def error(q):
        T = model.fk(q, frame)
        return np.r_[T[:3, 3] - pose[:3, 3],
                     Rotation.from_matrix(pose[:3, :3].T @ T[:3, :3]).as_rotvec()]
    if np.max(abs(error(seed))) < 4e-11:
        return np.asarray(seed)
    # Minimal local Newton steps avoid jumping IK branches under rounded VR poses.
    q = np.array(seed, dtype=float)
    for _ in range(12):
        residual = error(q)
        if np.max(abs(residual)) < 4e-11:
            return q
        fk = model.fk(q, frame)
        J = model.jacobian(q, frame, "world_aligned")
        J = np.vstack([J[3:], fk[:3, :3].T @ J[:3]])
        dq = np.linalg.lstsq(J, -residual, rcond=1e-9)[0]
        q = np.clip(q + dq, model.lower + 1e-9, model.upper - 1e-9)
    raise ValueError("Held contact cannot be polished to the upstream endpoint closure tolerance")


def _held_contacts(problem, steps):
    from contact_transfer.trajectory import Contact
    active = tuple(range(steps))
    contacts = []
    for i, held in enumerate(problem.held):
        point = held["cap"].kind == "P"
        contacts.append(Contact(held["name"], held["point"], held["normal"], held["cap"], robot_index=i,
                                frame=held["frame"], object_frame=held["link"], rotation_object=held["basis"],
                                attached_steps=() if point else active, sticking_steps=active if point else (),
                                maintained_steps=active if point else (), align_normal=point))
    return contacts


def aligned_tip(rotation, normal):
    """Keep the measured roll, enforce the exact material normal at fixed endpoints."""
    z = -np.asarray(normal,dtype=float)/np.linalg.norm(normal)
    x = np.asarray(rotation)[:,0]
    x = x-z*(x@z)
    if np.linalg.norm(x)<1e-8:
        raise ValueError("Degenerate point-tool roll")
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z,x), z))


def _key(problem, frame, step, workcell):
    obj = problem.task_definition.object
    def packed(link):
        src = workcell.registration @ frame["world_from_link"][link]
        return np.r_[src[:3,3], Rotation.from_matrix(src[:3,:3]).as_quat()]
    residuals = {}
    if problem.task_definition.id=="assembly":
        qo = np.concatenate([packed(link) for link in obj.names])
    else:
        qo = np.r_[packed("base"),frame["hinge_rad"]]
        observed = workcell.registration @ frame["world_from_link"]["lid"]
        modeled = obj.fk(qo, "lid")
        pose_err = np.linalg.norm(modeled[:3, 3] - observed[:3, 3])
        rot_err = Rotation.from_matrix(modeled[:3, :3].T @ observed[:3, :3]).magnitude()
        if pose_err > 0.001 or rot_err > np.deg2rad(0.25):
            raise ValueError("S2 recorded lid pose disagrees with the calibrated hinge")
        residuals.update(lid_position_discrepancy_m=pose_err,lid_rotation_discrepancy_rad=rot_err)
    robot_q, changes = [], []
    for r, held, posture in zip(problem.robots, problem.held, step["assignment"]["postures"], strict=True):
        if (held["name"], held["link"], held["cap"].kind) != (posture["arm"], posture["link"], posture["kind"]):
            raise ValueError("Arm, link or interface changed during the held interval")
        target = held["target"].copy()
        if held["cap"].kind == "P":
            target[:3, :3] = aligned_tip(posture["tcp_rotation_link"], held["normal"])
        q = _polish(r, held["frame"], obj.fk(qo, held["link"]) @ target, posture["q"])
        correction = np.linalg.norm(q - posture["q"], np.inf)
        if correction > .025:
            raise ValueError("Endpoint polishing moved an accepted posture by over .025 rad")
        changes.append(float(correction))
        robot_q.extend(q)
    return np.r_[robot_q, qo], dict(max_joint_correction_rad=max(changes), **residuals)


def _initial(problem, q0, q1, duration, steps):
    from contact_transfer.full_trajectory import object_interpolate, difference
    from contact_transfer.trajectory import TrajectoryResult
    sys, obj = problem.system, problem.task_definition.object
    h = duration / steps
    Q = []
    z = np.zeros(obj.nv)
    for i in range(steps + 1):
        s = i / steps
        qo = object_interpolate(obj, q0[sys.object_q], q1[sys.object_q], z, z, duration, s)
        if i in (0, steps):
            Q.append(q0.copy() if i == 0 else q1.copy())
            continue
        partial = []
        for r, qs, held in zip(problem.robots, sys.q_slices, problem.held):
            beta = s * s * (3 - 2 * s)
            seed = (1 - beta) * q0[qs] + beta * q1[qs]
            # P is a sphere: roll around its normal is unconstrained. Use a
            # smooth roll from the endpoint attitudes while preserving its normal.
            local = held["target"].copy()
            if held["cap"].kind == "P":
                rot0 = obj.fk(q0[sys.object_q], held["link"])[:3, :3].T @ r.fk(q0[qs], held["frame"])[:3, :3]
                rot1 = obj.fk(q1[sys.object_q], held["link"])[:3, :3].T @ r.fk(q1[qs], held["frame"])[:3, :3]
                dv = Rotation.from_matrix(rot0.T @ rot1).as_rotvec()
                local[:3, :3] = rot0 @ Rotation.from_rotvec(beta * dv).as_matrix()
            partial.extend(_polish(r, held["frame"], obj.fk(qo, held["link"]) @ local, seed))
        Q.append(np.r_[partial, qo])
    Q = np.asarray(Q)
    V = np.zeros((steps + 1, sys.nv))
    for i in range(1, steps):
        V[i, :sys.object_v.start] = (Q[i+1, :sys.object_q.start] - Q[i-1, :sys.object_q.start]) / (2*h)
        V[i, sys.object_v] = difference(obj, Q[i-1, sys.object_q], Q[i+1, sys.object_q], 2*h)
    U = np.array([np.concatenate([r.gravity(q[qs]) for r, qs in zip(problem.robots, sys.q_slices)])
                  for q in Q[:-1]])
    return TrajectoryResult(Q, V, U, np.full(steps, h), {}, 0., 0., 0., 0., 0., False, ())


def plan_opening(scene, sequence, workcell, output_dir, *, steps_per_interval=8):
    """Plan fixed-duration held intervals; a solver rejection never releases a trajectory to replay."""
    from contact_transfer.full_validation import validate_interval
    from contact_transfer.full_pipeline import scenario_solver_settings
    from contact_transfer.trajectory import solve_cito

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    out = {"accepted": False, "status": "incomplete", "intervals": [],
           "scope": "Held opening. Zero endpoint speeds per interval. CAD solid inertia and passive hinge. Full geometry checked separately during replay."}
    assembly = scene.get("task")=="assembly"
    if assembly:
        out["scope"]="Held insertion, two free rigid bodies with attached parts. No assumed socket support in CITO. Socket reaction measured in MuJoCo."
    report_path = directory / "motion_check.json"
    try:
        if len(sequence) < 2 or steps_per_interval < 3:
            raise ValueError("At least two keyframes and three integration steps are required")
        by_name = {k["name"]: k for k in scene["keyframes"]}
        frames = [by_name[s["frame"]] for s in sequence]
        if any(not s["assignment"]["feasible"] for s in sequence):
            raise ValueError("All assigned endpoint contacts must be certified")
        first = sequence[0]
        problem = _assembly(scene, frames[0], first, workcell, directory)
        sys, obj = problem.system, problem.task_definition.object
        arm_ids = [h["name"] for h in problem.held]
        ids = first["assignment"]["arms"]
        if arm_ids != ids or len(set(ids)) != len(ids):
            raise ValueError("Invalid initial arm assignment")
        keys = []
        out["endpoint_polishes"] = endpoint_checks = []
        for frame, step in zip(frames, sequence):
            if step["assignment"]["arms"] != ids:
                raise ValueError("Held arm assignments must remain fixed")
            for cur, init in zip(step["refinement"]["contacts"], first["refinement"]["contacts"], strict=True):
                if (cur["link"], cur["kind"], cur["point_index"]) != (init["link"], init["kind"], init["point_index"]):
                    raise ValueError("Held material point changed")
                if not np.allclose(cur["interface_local_m"], init["interface_local_m"], atol=1e-8, rtol=0):
                    raise ValueError("Held grasp midpoint or support point changed")
            q, check = _key(problem, frame, step, workcell)
            for sl in getattr(obj,"quaternion_slices",(slice(3,7),)):
                if keys and q[sys.object_q][sl] @ keys[-1][sys.object_q][sl] < 0:
                    q[sys.object_q][sl] *= -1
            keys.append(q)
            endpoint_checks.append({"frame": frame["name"], **check})
        timed, positions, velocities, efforts = [], [], [], []
        for i, (left, right) in enumerate(zip(frames, frames[1:])):
            duration = right["st"] - left["st"]
            if duration <= 0:
                raise ValueError("Non-increasing physics times")
            steps = steps_per_interval
            if scene.get("planner_settings"):
                print(f"CITO {directory.name} {i+1}/{len(frames)-1} {left['name']} -> {right['name']}", flush=True)
            rec = {"from": left["name"], "to": right["name"], "duration_s": duration, "steps": steps}
            out["intervals"].append(rec)
            contacts = _held_contacts(problem, steps)
            initial = _initial(problem, keys[i], keys[i+1], duration, steps)
            desired = {link: [obj.fk(q[sys.object_q], link) for q in initial.q] for link in scene["links"]}
            diag, unaccepted = (directory / f"interval{i}_{f}" for f in ("solver.json", "unaccepted.npz"))
            params = scenario_solver_settings()
            params.diagnostics_path = str(diag)
            r = solve_cito(sys, keys[i], keys[i+1], contacts, steps=steps, duration=duration, fixed_dt=True,
                           dt_bounds=(duration / steps * .9, duration / steps * 1.1), initial=initial,
                           desired_object_poses=desired, characteristic_length=.5, Kp=500., kR=50.,
                           Q_tau=np.diag(.01 / np.asarray(sys.effort)**2), Q_v=.1,
                           configuration_update="contact_coordinate_midpoint", eliminate_endpoint_redundancy=True,
                           exact_sticking_velocity=True, exact_gripper_velocity=True, friction_speed_model="huber_norm",
                           relaxations=(1e-8,), friction_relaxations=(1e-8,), velocity_relaxations=(0.,),
                           witness_regularization=1e-6, kinematic_tolerance=1e-5, failure_recording_path=unaccepted,
                           settings=params)
            independent = validate_interval(problem, r, contacts)
            endpoint_error = float(max(np.max(abs(r.q[0] - keys[i])), np.max(abs(r.q[-1] - keys[i+1]))))
            limit_error = float(np.max(abs(r.tau) - np.asarray(sys.effort)))
            valid = independent["passed"] and endpoint_error < 2e-5 and limit_error < 2e-5
            rec.update(accepted=bool(valid), endpoint_max_error=endpoint_error, max_effort_excess_Nm=max(0., limit_error),
                       independent=independent, objective=r.objective)
            if not valid:
                raise ValueError("Independent interval gate rejected the optimized state or loads")
            npz_path = directory / f"interval{i}_accepted.npz"
            np.savez_compressed(npz_path, q=r.q, v=r.v, tau=r.tau, dt=r.dt, **{
                "impulse_"+name: v for name, v in r.impulses.items()})
            rec["trajectory_file"] = npz_path.name
            skip = 0 if i == 0 else 1
            timed.extend((left["st"] - frames[0]["st"] + np.r_[0., np.cumsum(r.dt)])[skip:])
            positions.extend(r.q[skip:])
            velocities.extend(r.v[skip:])
            efforts.extend(r.tau)
        states, speeds, tau = map(np.asarray, (positions, velocities, efforts))
        if assembly:
            out["object_world_from_link"] = {
                link: [obj.fk(q[sys.object_q],link).tolist() for q in states] for link in obj.names}
            out["initial_body_twist_local"] = {
                link: speeds[0,sys.object_v][obj.v_slices[link]].tolist() for link in obj.names}
        else:
            base = [obj.fk(q[sys.object_q], "base") for q in states]
            twist = [np.r_[T[:3, :3] @ v[3:6], T[:3, :3] @ v[:3]].tolist()
                     for T, v in zip(base, speeds[:, sys.object_v])]
            out.update(object_world_from_base=[T.tolist() for T in base], hinge_rad=states[:, -1].tolist(),
                       object_twist_world=twist, hinge_velocity_rad_s=speeds[:, -1].tolist())
        out.update(accepted=True, status="upstream_cito_intervals_certified", time_s=list(timed),
                   arm_q={a: states[:, s].tolist() for a, s in zip(arm_ids, sys.q_slices)},
                   arm_dq={a: speeds[:, s].tolist() for a, s in zip(arm_ids, sys.v_slices)},
                   arm_tau={a: tau[:, s].tolist() for a, s in zip(arm_ids, sys.v_slices)})
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        out.update(status="upstream_cito_rejected", reason=str(exc))
        if out["intervals"]:
            idx = len(out["intervals"]) - 1
            for key, suffix in (("solver_diagnostics", "solver.json"), ("failed_iterate", "unaccepted.npz")):
                artifact = directory / f"interval{idx}_{suffix}"
                if artifact.exists():
                    out["intervals"][-1][key] = artifact.name
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return out
