"""Single-pose Panda reachability with a spherical tip or a width-specific Robotiq TCP.

Coordinates and axes passed to solve are in the caller's robot world. All lengths
are meters. Approach is tool +Z directed from the flange toward the object.
The G jaw axis is +Y from the right pad toward the left pad of the native model.
"""
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats.qmc import Halton


# FK mount used in the reference box G/P/G arm assembly, from the fixed
# panda_link8 -> base_mount joint. Its translation is in the native MJCF.
ROBOTIQ_MOUNT_ROTATION = Rotation.from_euler("z", -3 * np.pi / 4).as_matrix()
MAX_JAW_OPENING_M = 0.085


def _vector(value, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return a


def _unit(value, name):
    v = _vector(value, name)
    length = np.linalg.norm(v)
    if length < 1e-10:
        raise ValueError(f"{name} is zero")
    return v / length


def _pose(rotation, position):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def _origin(joint):
    e = joint.find("origin")
    if e is None:
        return np.eye(4)
    rpy = np.fromstring(e.get("rpy", "0 0 0"), sep=" ")
    xyz = np.fromstring(e.get("xyz", "0 0 0"), sep=" ")
    return _pose(Rotation.from_euler("xyz", rpy).as_matrix(), xyz)


def _chain(urdf_path, root, tip):
    by_child = {j.find("child").get("link"): j for j in ET.parse(urdf_path).findall("joint")}
    chain = []
    while tip != root:
        joint = by_child[tip]
        chain.append(joint)
        tip = joint.find("parent").get("link")
    return list(reversed(chain))


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b, -1., 1.))))


class PandaReach:
    def __init__(self, arm_urdf, sphere_urdf, jaw_xml):
        chain = _chain(arm_urdf, "panda_link0", "panda_link8")
        self.origins = []
        self.axes = []
        self.joint_names = []
        limits = []
        self.fixed_tail = np.eye(4)
        for j in chain:
            if j.get("type") == "fixed":
                self.fixed_tail = self.fixed_tail @ _origin(j)
                continue
            if j.get("type") != "revolute":
                raise ValueError(f"Unexpected Panda joint type {j.get('type')}")
            self.origins.append(self.fixed_tail @ _origin(j))
            self.fixed_tail = np.eye(4)
            self.axes.append(_unit(np.fromstring(j.find("axis").get("xyz"), sep=" "), "joint axis"))
            self.joint_names.append(j.get("name"))
            limits.append((float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))))
        if len(self.axes) != 7:
            raise ValueError("Expected a seven-joint Panda arm")
        self.lower, self.upper = np.asarray(limits).T
        # Deterministic extra postures for cases where the task seeds miss an IK branch.
        sequence = Halton(len(self.axes), scramble=False)
        sequence.fast_forward(11)
        self.seed_fractions = .10 + .80 * sequence.random(12)
        self.sphere = np.eye(4)
        for j in _chain(sphere_urdf, "tool_flange", "tip"):
            if j.get("type") != "fixed":
                raise ValueError("The spherical point tool must be rigid")
            self.sphere = self.sphere @ _origin(j)
        self.jaw_xml = Path(jaw_xml)
        self.jaw_model = None

    def _native_gripper(self):
        if self.jaw_model is None:
            xml = ET.parse(self.jaw_xml)
            # All moving bodies have declared inertials. Meshes are unnecessary
            # for FK; keep the four primitive contact pads and the loop closures.
            asset = xml.find("asset")
            for mesh in asset.findall("mesh"):
                asset.remove(mesh)
            for body in xml.findall(".//worldbody//body"):
                for geom in body.findall("geom"):
                    if geom.get("mesh") is not None:
                        body.remove(geom)
            self.jaw_model = mujoco.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding="unicode"))
        return self.jaw_model

    @lru_cache(maxsize=128)
    def _pad_frame(self, width):
        """Solve the unladen four-bar branch at the requested pad-face separation."""
        m = self._native_gripper()
        d = mujoco.MjData(m)
        pads = [[m.geom(f"{side}_pad{i}").id for i in (1, 2)] for side in ("left", "right")]
        couplers = [m.joint(f"{side}_coupler_joint").id for side in ("left", "right")]
        coupled_q = m.jnt_qposadr[couplers]
        free_q = np.setdiff1d(np.arange(m.nq), coupled_q)
        bounds = m.jnt_range
        if not np.array_equal(m.jnt_qposadr, np.arange(m.njnt)):
            raise ValueError("Expected one scalar coordinate per gripper joint")
        q = d.qpos.copy()
        q[coupled_q] = bounds[couplers, 1]
        d.qpos[:] = q

        def geometry():
            centers = d.geom_xpos[pads].mean(axis=1)
            local_rot = d.geom_xmat[[idx[0] for idx in pads]].reshape(2, 3, 3)
            normals = local_rot[:, :, 1].copy()
            for i in (0, 1):
                if normals[i] @ (centers[i] - centers[1-i]) < 0:
                    normals[i] *= -1
            points = centers - normals * m.geom_size[[idx[0] for idx in pads], 1, None]
            y = _unit(normals[0] - normals[1], "pad axis")
            z = local_rot[:, :, 2].sum(axis=0)
            z = _unit(z - y * (z @ y), "pad approach")
            rotation = np.column_stack((np.cross(y, z), y, z))
            opening = float(y @ (points[0] - points[1]))
            return _pose(rotation, points.mean(axis=0)), opening

        def residual(x, target):
            d.qpos[free_q] = x
            mujoco.mj_forward(m, d)
            equalities = d.efc_pos[d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY]
            return np.r_[equalities, geometry()[1] - target]

        mujoco.mj_forward(m, d)
        for target in np.linspace(geometry()[1], width, 10)[1:]:
            fit = least_squares(residual, q[free_q], args=(target,),
                                bounds=(bounds[free_q, 0], bounds[free_q, 1]),
                                xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=200)
            err = max(abs(residual(fit.x, target)))
            if err > 1e-7:
                raise ArithmeticError(f"Four-bar aperture residual {err:.3g} at {target:.6f} m")
            q[free_q] = fit.x
        native_tcp, aperture = geometry()
        result = _pose(ROBOTIQ_MOUNT_ROTATION, np.zeros(3)) @ native_tcp
        return result, {"actual_opening_m": aperture, "max_abs_loop_or_width_residual": float(err),
                        "native_joint_qpos_rad": d.qpos.tolist()}

    def _fk(self, q, base, tool_tf):
        t = base.copy()
        centers, axes = [], []
        for qi, origin, local_axis in zip(q, self.origins, self.axes):
            t = t @ origin
            centers.append(t[:3, 3].copy())
            axes.append(t[:3, :3] @ local_axis)
            t[:3, :3] = t[:3, :3] @ Rotation.from_rotvec(qi * local_axis).as_matrix()
        return t @ self.fixed_tail @ tool_tf, np.array(centers), np.array(axes)

    def solve(self, target_position_m, *, base_xyz_m, base_yaw_rad, tool, approach,
              closing_axis=None, width_m=None, q_seed=None, position_tol_m=0.001,
              direction_tol_deg=2.0, preferred_clearance_deg=5.0):
        target = _vector(target_position_m, "target")
        base = _pose(Rotation.from_euler("z", base_yaw_rad).as_matrix(),
                     _vector(base_xyz_m, "base origin"))
        z = _unit(approach, "approach")
        axes_target = [(2, z)]
        if tool == "P":
            tool_tf = self.sphere
            profile = {"type": "spherical_tip"}
        elif tool == "G":
            if width_m is None or not np.isfinite(width_m) or width_m <= 0:
                raise ValueError("width_m must be positive for a jaw grasp")
            profile = {"type": "robotiq_2f85", "requested_opening_m": float(width_m),
                       "max_opening_m": MAX_JAW_OPENING_M}
            if width_m > MAX_JAW_OPENING_M:
                return {"passed": False, "reason": "jaw_opening_exceeds_limit", "tool_profile": profile}
            y = _unit(closing_axis, "jaw axis")
            if abs(y @ z) > 1e-6:
                raise ValueError("Approach must be perpendicular to the jaw axis")
            try:
                tool_tf, calibrated = self._pad_frame(float(width_m))
            except ArithmeticError as exc:
                return {"passed": False, "reason": "jaw_width_solve_failed",
                        "detail": str(exc), "tool_profile": profile}
            profile.update(calibrated)
            axes_target.append((1, y))
        else:
            raise ValueError("tool must be P or G")
        profile["flange_to_tcp_m"] = tool_tf[:3, 3].tolist()
        profile["flange_to_tcp_rotation"] = tool_tf[:3, :3].tolist()
        seeds = [[0, -.45, 0, -2.05, 0, 1.7, .8], [1.3, .55, -1, -1.7, 1, 1.7, 0],
                 [-1.3, .55, 1, -1.7, -1, 1.7, 0]]
        if q_seed is not None:
            seeds.insert(0, np.asarray(q_seed, dtype=float))

        def errors(q):
            pose, centers, axes = self._fk(q, base, tool_tf)
            pos = pose[:3, 3]
            # Weight position in m and axis error in rad with a 0.15 m lever.
            residual = [pos - target]
            jacobian = [np.cross(axes, pos - centers).T]
            for idx, desired in axes_target:
                current = pose[:3, idx]
                residual.append(.15 * (current - desired))
                jacobian.append(.15 * np.cross(axes, current).T)
            return np.concatenate(residual), np.vstack(jacobian)

        clearance = np.deg2rad(preferred_clearance_deg)
        if not np.isfinite(clearance) or clearance < 0 or np.any(2*clearance >= self.upper-self.lower):
            raise ValueError("Invalid preferred joint clearance")
        best_result, best_score = None, np.inf
        counts = {"preferred_clearance": 0, "physical_limits": 0}
        stages = [("preferred_clearance", clearance), ("physical_limits", 0.)] if clearance else [("physical_limits", 0.)]
        for stage, buffer in stages:
            lower, upper = self.lower + buffer, self.upper - buffer
            initial = [*seeds, *(lower + f*(upper-lower) for f in self.seed_fractions)]
            if stage == "physical_limits" and best_result is not None:
                initial.insert(0, best_result["q_rad"])
            for seed in initial:
                counts[stage] += 1
                fit = least_squares(lambda q: errors(q)[0], np.clip(seed, lower, upper),
                                    jac=lambda q: errors(q)[1], bounds=(lower, upper),
                                    xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=180)
                q = fit.x
                pose, _, _ = self._fk(q, base, tool_tf)
                pos_err = float(np.linalg.norm(pose[:3, 3] - target))
                angular_errs = [_angle_deg(pose[:3, idx], v) for idx, v in axes_target]
                score = max(pos_err / position_tol_m, max(angular_errs) / direction_tol_deg)
                if score < best_score:
                    result = {"passed": score <= 1, "reason": "within_tolerance" if score <= 1 else "ik_residual",
                              "pos_err_m": pos_err, "approach_err_deg": angular_errs[0],
                              "min_joint_margin_rad": float(np.minimum(q-self.lower, self.upper-q).min()),
                              "q_rad": q.tolist(), "actual_tcp_m": pose[:3, 3].tolist(),
                              "actual_approach": pose[:3, 2].tolist(), "tool_profile": profile}
                    if tool == "G":
                        result["jaw_axis_err_deg"] = angular_errs[1]
                        result["actual_jaw_axis"] = pose[:3, 1].tolist()
                    result["ik_search_stage"] = stage
                    best_result, best_score = result, score
                if best_result["passed"]:
                    break
            if best_result["passed"]:
                break
        best_result.update(ik_seeds_tried=sum(counts.values()), ik_seeds_by_stage=counts,
                           preferred_joint_clearance_deg=float(preferred_clearance_deg),
                           preferred_clearance_met=bool(best_result["min_joint_margin_rad"] + 1e-10 >= clearance))
        return best_result
