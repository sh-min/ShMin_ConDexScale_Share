"""Recorded S2 keyframes on the pinned free_box_lid Panda workcell."""

import json
from functools import lru_cache
from itertools import permutations, product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def _rz(yaw):
    return Rotation.from_rotvec([0, 0, yaw]).as_matrix()


def _yaw(rotation):
    x = rotation[:2, 0]
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("Cannot register yaw using a vertical base x-axis")
    return np.arctan2(x[1], x[0])


def register_scene(source_pose, target_pose):
    """Map origins and horizontal headings, preserving tilt, Z and metric lengths."""
    src = np.asarray(source_pose)
    target_rotation = Rotation.from_quat(target_pose[3:]).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = _rz(_yaw(target_rotation) - _yaw(src[:3, :3]))
    transform[:3, 3] = target_pose[:3] - transform[:3, :3] @ src[:3, 3]
    return transform


def _frame(point, rotation):
    T = np.eye(4)
    T[:3, 3] = point
    T[:3, :3] = rotation
    return T


def _skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def torque_map_at_interface(jacobian_at_tcp, tcp_world, interface_world):
    """Virtual work of [moment; force] at interface, in its local axes, on the arm."""
    R = interface_world[:3, :3]
    delta = interface_world[:3, 3] - tcp_world[:3, 3]
    wrench_at_tcp = np.block([[R, _skew(delta) @ R], [np.zeros((3, 3)), R]])
    return jacobian_at_tcp.T @ wrench_at_tcp


class PandaWorkcell:
    def __init__(self, reference_root, scene, *, two_grippers=False):
        from contact_transfer.paper_free import native_finger_geometry
        from contact_transfer.robot import Robot

        root = Path(reference_root) / "src/contact_transfer/scenarios/free_articulated"
        spec = json.loads((root / "free_box_lid.json").read_text())
        self.scene = scene
        self.reference_root = reference_root
        origin = scene["registration_reference"]
        self.registration = register_scene(origin["world_from_base"], spec["base_initial"])
        self.arms = {}
        for arm in spec["arms"]:
            if two_grippers and arm["kind"] != "G":
                continue
            arm_base = _frame(arm["robot_base"], _rz(arm["robot_yaw"]))
            native = Robot(root / arm["robot_urdf"], base_pose=arm_base)
            entry = dict(spec=arm, model=native)
            if arm["kind"] == "G":
                zero, center, half_w, half_h = native_finger_geometry(native)
                finger_ids = [native.joint_names.index("panda_finger_joint" + i) for i in ("1", "2")]
                entry.update(zero=zero, center=center, half_w=half_w, half_h=half_h,
                             qmin=max(native.lower[finger_ids]), qmax=min(native.upper[finger_ids]))
            self.arms[arm["id"]] = entry
        self.metadata = {
            "scenario": "free_articulated/free_box_lid.json", "registration_phase": origin["phase"],
            "workcell_from_demo_world": self.registration.tolist(),
            "registration_rule": "Match recorded base horizontal heading and origin, preserve scale, gravity and tilt.",
            "orientation_trials": {"G": 4, "P": 4},
            "scope": "Fixed keyframe equilibrium, native tool pose IK and seven joint effort bounds per assigned Panda. Collision, path and dynamics require separate checks.",
            "arms": [{k: a["spec"][k] for k in ("id", "kind", "robot_base", "robot_yaw", "robot_urdf")}
                     for a in self.arms.values()],
        }

    @lru_cache(maxsize=128)
    def _locked(self, arm_id, finger_q):
        from contact_transfer.robot import Robot
        model = self.arms[arm_id]["model"]
        if finger_q is None:
            return model
        return Robot(model.path, base_pose=model.base_pose,
                     locked_joints={"panda_finger_joint1": finger_q, "panda_finger_joint2": finger_q})

    @lru_cache(maxsize=512)
    def _postures(self, arm_id, interface_flat, width, previous_q=(), previous_rotation=(),
                  previous_branch=None, interval=None, previous_finger=None):
        from contact_transfer.contracted import numerical_pose_ik
        arm = self.arms[arm_id]
        kind = arm["spec"]["kind"]
        interface = np.array(interface_flat).reshape(4, 4)
        finger_q = None
        # The verified rectangular patches permit sign flips of their X/Z axes
        # and interchange of either finger. A 90-degree turn would exchange pad dimensions.
        if kind == "G":
            finger_q = (width - arm["zero"]) / 2
            if not arm["qmin"] <= finger_q <= arm["qmax"]:
                return ()
            rotations = [np.diag(diag) for diag in (
                (1, 1, 1), (-1, 1, -1), (-1, -1, 1), (1, -1, -1))]
        else:
            # The upstream P tool's +Z points from sphere centre to leading surface.
            # The surface normal points away from the object.
            rotations = [np.diag([1, -1, -1]) @ _rz(angle) for angle in np.arange(4) * np.pi / 2]
        model = self._locked(arm_id, finger_q)
        trials = list(enumerate(rotations))
        if previous_q:
            if kind == "G":
                # The sign of TCP Y determines which named finger touches the
                # predicted pad. Do not silently exchange jaws during a hold.
                old_sign = rotations[previous_branch][1, 1]
                trials = [(i, r) for i, r in trials if r[1, 1] == old_sign]
                finger_velocity = self.arms[arm_id]["model"].velocity[-2:].min()
                if abs(finger_q - previous_finger) > finger_velocity * interval + 1e-8:
                    return ()
            previous_R = np.asarray(previous_rotation).reshape(3, 3)
            # Transport the old tool attitude with its own link even when a new
            # tangent basis was chosen for the contact normal on this keyframe.
            trials = [min(trials, key=lambda item: Rotation.from_matrix(
                previous_R.T @ interface[:3, :3] @ item[1]).magnitude())]
        postures = []
        for i, choice in trials:
            tcp = interface.copy()
            tcp[:3, :3] = interface[:3, :3] @ choice
            if kind == "G":
                tcp[:3, 3] -= tcp[:3, :3] @ arm["center"]
            seeds = [previous_q, arm["spec"]["q_seed"]] if previous_q else [arm["spec"]["q_seed"]]
            solutions = []
            for seed in seeds:
                try:
                    q = numerical_pose_ik(model, "tip", tcp, seed)
                except RuntimeError:
                    continue
                if previous_q and np.any(abs(q - previous_q) > model.velocity * interval + 1e-8):
                    continue
                solutions.append(q)
            if not solutions:
                continue
            q = min(solutions, key=lambda q: np.linalg.norm(q - seeds[0]))
            actual_tcp = model.fk(q, "tip")
            jacobian = model.jacobian(q, "tip", convention="world_aligned")
            torque_map = torque_map_at_interface(jacobian, actual_tcp, interface)
            entry = {"arm": arm_id, "kind": kind, "orientation_trial": i,
                     "q": q.tolist(), "finger_joint_m": finger_q,
                     "tcp_world": actual_tcp.tolist(), "interface_world": interface.tolist()}
            postures.append((entry, model.gravity(q), torque_map, model.effort))
        return tuple(postures)

    def check(self, frame, proposal, refinement, *, settings=None, previous_assignment=None):
        from contact_transfer.optimization import SolverUnavailableError
        if __package__:
            from .refine import RefinementSettings, certify_at_posture
        else:
            from refine import RefinementSettings, certify_at_posture

        contacts = refinement.get("contacts", [])
        report = {"status": "source_keyframe_rejected", "feasible": False, "assignments": []}
        if not refinement["feasible"] or not contacts:
            return report
        settings = settings or RefinementSettings(**refinement["settings"])
        profiles = proposal.get("profile", [{} for _ in contacts])
        names = tuple(self.arms)
        if previous_assignment is None:
            candidates = permutations(names, len(contacts))
            interval = None
        else:
            if not previous_assignment["feasible"]:
                raise ValueError("Continuation requires a certified preceding assignment")
            prior_arms = previous_assignment["arms"]
            if len(prior_arms) != len(contacts):
                return {**report, "status": "held_contact_count_changed"}
            interval = frame["st"] - previous_assignment["st"]
            if interval <= 0:
                raise ValueError("Held-contact keyframes must be chronological")
            candidates = [tuple(prior_arms)]
        screen = None
        if self.scene.get("screen_endpoint_geometry"):
            from replay import endpoint_screen
            screen = endpoint_screen(self.scene,frame,self,self.reference_root,contacts,profiles)
        for assigned in candidates:
            if any(self.arms[a]["spec"]["kind"] != c["kind"] for a, c in zip(assigned, contacts)):
                continue
            result = {"arms": list(assigned), "st": frame.get("st"), "feasible": False, "postures": [],
                      "ik_choices": [], "torque_checks": 0}
            report["assignments"].append(result)
            options = []
            link_rotations = []
            for slot, (arm_id, contact, profile) in enumerate(zip(assigned, contacts, profiles)):
                arm = self.arms[arm_id]
                if contact["kind"] == "G" and (
                        not np.allclose([settings.pad_half_width_m, settings.pad_half_height_m],
                                        [arm["half_w"], arm["half_h"]], rtol=0, atol=1e-8)
                        or min(profile.get("force_limit_n", settings.closing_force_per_finger_N),
                               settings.closing_force_per_finger_N) > 18 + 1e-8):
                    result["status"] = "gripper_capability_mismatch"
                    break
                if contact["kind"] == "P" and min(profile.get("force_limit_n", settings.point_normal_max_N),
                                                  settings.point_normal_max_N) > 40 + 1e-8:
                    result["status"] = "point_capability_mismatch"
                    break
                world_from_link = self.registration @ frame["world_from_link"][contact["link"]]
                link_rotations.append(world_from_link[:3, :3])
                interface = world_from_link @ _frame(contact["interface_local_m"], contact["rotation_local"])
                prior_args = {}
                if previous_assignment is not None:
                    prior = previous_assignment["postures"][slot]
                    if (prior["arm"], prior["link"], prior["kind"]) != (arm_id, contact["link"], contact["kind"]):
                        result["status"] = "held_contact_identity_changed"
                        break
                    transported_R = link_rotations[-1] @ prior["tcp_rotation_link"]
                    prior_args = dict(previous_q=tuple(prior["q"]), previous_rotation=tuple(transported_R.ravel()),
                                      previous_branch=prior["orientation_trial"], interval=interval,
                                      previous_finger=prior["finger_joint_m"])
                choices = self._postures(arm_id, tuple(interface.ravel()), contact.get("aperture_m"), **prior_args)
                result["ik_choices"].append(len(choices))
                if not choices:
                    result["status"] = ("no_continuous_ik_within_endpoint_speed_limits" if previous_assignment
                                        else "no_ik_within_tested_orientations")
                    break
                options.append(choices)
            else:
                result["status"] = "no_passing_torque_certificate"
                for combo in product(*options):
                    if screen is not None:
                        rejection=screen([p[0] for p in combo])
                        if rejection:
                            result.setdefault("geometry_rejections",[]).append(dict(
                                orientations=[p[0]["orientation_trial"] for p in combo],**rejection))
                            if not result["torque_checks"]:
                                result["status"]="endpoint_geometry_rejected"
                            continue
                    result["status"]="no_passing_torque_certificate"
                    gravity = np.concatenate([p[1] for p in combo])
                    effort = np.concatenate([p[3] for p in combo])
                    maps = [np.zeros((len(gravity), 6)) for _ in combo]
                    start = 0
                    for index, (_, g, jac, _) in enumerate(combo):
                        maps[index][start:start + len(g)] = jac
                        start += len(g)
                    result["torque_checks"] += 1
                    try:
                        cert = certify_at_posture(self.scene, frame, proposal, contacts,
                                                  torque_gravity=gravity, torque_maps=maps, effort=effort,
                                                  settings=settings)
                    except SolverUnavailableError:
                        raise
                    except RuntimeError as error:
                        result["last_torque_status"] = "solver_error"
                        result.setdefault("numerical_errors", []).append(str(error))
                        continue
                    if cert["feasible"]:
                        postures = [{**p[0], "link": c["link"], "tcp_rotation_link": (
                            R.T @ np.array(p[0]["tcp_world"])[:3, :3]).tolist()}
                            for p, c, R in zip(combo, contacts, link_rotations)]
                        result.update(feasible=True, status="static_ik_and_torque_certified", postures=postures,
                                      certificate=cert)
                        report["feasible"] = True
                        break
                    result["last_torque_status"] = cert["status"]
        if report["feasible"]:
            report["status"] = "static_ik_and_torque_certified"
        elif report["assignments"]:
            report["status"] = "no_passing_workcell_assignment"
        else:
            report["status"] = "no_compatible_physical_arm_assignment"
        return report
