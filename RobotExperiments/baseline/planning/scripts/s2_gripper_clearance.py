"""Endpoint interference checks for two Panda + Robotiq arms on the S2 source meshes."""

from dataclasses import dataclass, field
from xml.etree import ElementTree as ET

import fcl
import mujoco
import numpy as np
import trimesh
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from locations import ASSETS, DATA
from s2_panda_reach import ROBOTIQ_MOUNT_ROTATION

PAD_SKIN_M = 0.001
PAD_CONTACT_TOL_M = 0.001
SCOPE = (
    "Single endpoint. True S2 base/lid triangles, Panda collision links 0-7, native Robotiq "
    "collision links and pad boxes, triangulated raised stand. Checks robot-object and between "
    "the two robots. Excludes robot self-collision, floor, VR pedestal, approach path and loads."
)


def _pose(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


class _Geometry:
    """Shared local triangles; all distances and transforms use meters."""
    def __init__(self, mesh, solid=True):
        self.mesh = mesh
        vertices = np.ascontiguousarray(mesh.vertices, dtype=np.float64)
        faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
        self.bvh = fcl.BVHModel()
        self.bvh.beginModel(len(vertices), len(faces))
        self.bvh.addSubModel(vertices, faces)
        self.bvh.endModel()
        self.center = mesh.bounds.mean(axis=0)
        self.half_size = np.diff(mesh.bounds, axis=0)[0] / 2
        self.closed = solid and mesh.is_watertight
        self.representatives = np.empty((0, 3))
        if solid:
            # One vertex per welded connected component suffices for complete enclosure
            # when neither triangle shell intersects the other.
            adjacency = trimesh.graph.edges_to_coo(mesh.edges_unique, data=np.ones(len(mesh.edges_unique)),
                                                   count=len(vertices))
            _, labels = connected_components(adjacency, directed=False)
            self.representatives = vertices[np.unique(labels, return_index=True)[1]]


class _Placed:
    def __init__(self, name, geometry, transform):
        self.name = name
        self.geometry = geometry
        self.rotation = transform[:3, :3]
        self.origin = transform[:3, 3]
        self.object = fcl.CollisionObject(geometry.bvh, fcl.Transform(self.rotation, self.origin))
        center = self.rotation @ geometry.center + self.origin
        extent = np.abs(self.rotation) @ geometry.half_size
        self.lower, self.upper = center - extent, center + extent
        self.representatives = geometry.representatives @ self.rotation.T + self.origin


def _contains(outer, inner):
    if not outer.geometry.closed:
        return False
    points = inner.representatives
    in_bounds = np.all((points > outer.lower) & (points < outer.upper), axis=1)
    if not np.any(in_bounds):
        return False
    local = (points[in_bounds] - outer.origin) @ outer.rotation
    return bool(np.any(outer.geometry.mesh.contains(local)))


def _intersects(first, second):
    if np.any(first.lower > second.upper) or np.any(second.lower > first.upper):
        return False
    if fcl.collide(first.object, second.object, fcl.CollisionRequest(), fcl.CollisionResult()):
        return True
    return _contains(first, second) or _contains(second, first)


def _distance(first, second):
    return float(max(0.0, fcl.distance(first.object, second.object, fcl.DistanceRequest(), fcl.DistanceResult())))


@dataclass
class _Arm:
    role: str
    links: list
    # Each side has two rectangular physical pad segments. Signed face clearance
    # is checked with separate thin skin, rigid remainder and inner contact face.
    pads: dict
    individual: dict = field(default_factory=dict)

    def collision_links(self):
        return self.links + [full for segments in self.pads.values() for full, _, _ in segments]


class EndpointClearance:
    """Check successive rigid arm configurations; callers can supply a scene and grasp target per role."""
    def __init__(self, robot, reach_report, *, placed_parts=None, grasp_targets=None):
        self.robot = robot
        self.arms = reach_report["arms"]
        self.grasp_targets = ({"right_base": "base", "left_lid": "lid", "pink_base": "base"}
                              if grasp_targets is None else grasp_targets)
        if placed_parts is not None:
            self.parts = placed_parts
        else:
            registration = reach_report["registration"]
            rotation = Rotation.from_quat(registration["vr_world_to_robot_world_xyzw"])
            translation = registration["vr_world_to_robot_world_translation_m"]
            self.parts = {}
            mesh_dir = DATA / "meshes"
            for part, filename in (("base", "SM_BoxBase.obj"), ("lid", "SM_BoxLid.obj")):
                pose = reach_report["observation"]["part_poses"][part]
                transform = _pose((rotation * Rotation.from_quat(pose["orientation_world_xyzw"])).as_matrix(),
                                  rotation.apply(pose["position_world_m"]) + translation)
                mesh = trimesh.load(mesh_dir / filename, force="mesh")
                mesh.apply_scale(pose["component_scale"])
                self.parts[part] = _Placed(part, _Geometry(mesh), transform)

        arm_assets = ASSETS / "panda_collision"
        self.link_geometry = [_Geometry(trimesh.load(arm_assets / f"link{i}.stl", force="mesh"))
                              for i in range(8)]
        jaw_assets = ASSETS / "robotiq_collision"
        self.jaw_links = []
        xml = ET.parse(robot.jaw_xml)
        jaws = {}
        for body in xml.findall(".//worldbody//body"):
            for geom in body.findall("geom[@class='collision']"):
                name = geom.attrib["mesh"]
                if name not in jaws:
                    mesh = trimesh.load(jaw_assets / f"{name}.stl", force="mesh")
                    mesh.apply_scale(0.001)
                    jaws[name] = _Geometry(mesh)
                # The native collision mesh geoms are coincident with their own body frame.
                if any(key in geom.attrib for key in ("pos", "quat", "euler", "axisangle")):
                    raise ValueError("A local jaw collision transform must be accounted for")
                self.jaw_links.append((body.attrib["name"], jaws[name]))
        self.pad_geometry = {}
        self.stands = {}
        for role, arm in self.arms.items():
            base = np.asarray(arm["base_xyz_m"])
            if base[2] > 0.02:
                mesh = trimesh.creation.cylinder(radius=0.095, height=base[2], sections=64)
                center = [base[0], base[1], base[2] / 2]
                self.stands[role] = _Placed(f"{role}/stand", _Geometry(mesh), _pose(np.eye(3), center))

    def _pad_shapes(self, half_size):
        key = tuple(half_size)
        if key not in self.pad_geometry:
            x, y, z = half_size
            if PAD_SKIN_M >= 2*y:
                raise ValueError("Allowed pad skin must be thinner than the pad")
            full = _Geometry(trimesh.creation.box(extents=[2*x, 2*y, 2*z]))
            rigid = _Geometry(trimesh.creation.box(extents=[2*x, 2*y-PAD_SKIN_M, 2*z]))
            vertices = [[-x, 0, -z], [x, 0, -z], [x, 0, z], [-x, 0, z]]
            face = _Geometry(trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2], [0, 2, 3]]), solid=False)
            self.pad_geometry[key] = full, rigid, face
        return self.pad_geometry[key]

    def arm(self, role, ik, width_m):
        """Place original link collision meshes and native pad geometry for one IK."""
        if not ik["passed"]:
            raise ValueError("A passed IK witness is required")
        arm = self.arms[role]
        t = _pose(Rotation.from_euler("z", arm["base_yaw_rad"]).as_matrix(), arm["base_xyz_m"])
        links = [_Placed(f"{role}/link0", self.link_geometry[0], t)]
        for i, q in enumerate(ik["q_rad"]):
            t = t @ self.robot.origins[i] @ _pose(Rotation.from_rotvec(q*self.robot.axes[i]).as_matrix(), [0,0,0])
            links.append(_Placed(f"{role}/link{i+1}", self.link_geometry[i+1], t))
        if role in self.stands:
            links.append(self.stands[role])
        mount = t @ self.robot.fixed_tail @ _pose(ROBOTIQ_MOUNT_ROTATION, [0,0,0])
        return self.place_gripper(role, mount, width_m, links)

    def place_gripper(self, role, mount, width_m, links=None):
        """Place the native jaws at a given world mount before or after solving the arm IK."""
        if links is None:
            links = []
        m = self.robot._native_gripper()
        data = mujoco.MjData(m)
        _, calibration = self.robot._pad_frame(width_m)
        data.qpos[:] = calibration["native_joint_qpos_rad"]
        mujoco.mj_forward(m, data)
        for body_name, geometry in self.jaw_links:
            body = data.body(body_name)
            frame = mount @ _pose(body.xmat.reshape(3, 3), body.xpos)
            links.append(_Placed(f"{role}/{body_name}", geometry, frame))

        pads = {}
        for side, other in (("left", "right"), ("right", "left")):
            pads[side] = []
            for index in (1, 2):
                name = f"{side}_pad{index}"
                geom = data.geom(name)
                r = geom.xmat.reshape(3,3)
                local_y = r[:, 1]
                toward_other = data.geom(f"{other}_pad{index}").xpos - geom.xpos
                inward = local_y * np.sign(local_y @ toward_other)
                size = m.geom_size[m.geom(name).id]
                full, rigid, face = self._pad_shapes(size)
                pose = mount @ _pose(r, geom.xpos)
                bulk_pose = mount @ _pose(r, geom.xpos - inward * PAD_SKIN_M/2)
                face_pose = mount @ _pose(r, geom.xpos + inward * size[1])
                label = f"{role}/{name}"
                pads[side].append((_Placed(label, full, pose), _Placed(label, rigid, bulk_pose),
                                   _Placed(label, face, face_pose)))
        return _Arm(role, links, pads)

    def check_arm(self, arm):
        if arm.individual:
            return arm.individual
        target = self.grasp_targets[arm.role]
        violations = []
        for link in arm.links:
            for part in self.parts.values():
                if _intersects(link, part):
                    violations.append([link.name, part.name])
        gaps = {}
        for side, segments in arm.pads.items():
            gaps[side] = min(_distance(face, self.parts[target]) for _, _, face in segments)
            if gaps[side] > PAD_CONTACT_TOL_M:
                violations.append([f"{arm.role}/{side}_pad_face_out_of_contact", target])
            for full, rigid, _ in segments:
                for part in self.parts.values():
                    pad = rigid if part.name == target else full
                    if _intersects(pad, part):
                        violations.append([pad.name, part.name])
        arm.individual = {"passed": not violations, "violations": violations,
                          "violation_count": len(violations), "pad_face_gaps_m": gaps}
        return arm.individual

    def check(self, body, lid):
        first, second = self.check_arm(body), self.check_arm(lid)
        body_links, lid_links = body.collision_links(), lid.collision_links()
        # World AABB broad phase on all cross-arm pairs; triangle intersection
        # and complete enclosure are tested by _intersects for surviving pairs.
        lo = np.array([p.lower for p in body_links])[:, None, :]
        hi = np.array([p.upper for p in body_links])[:, None, :]
        overlaps = np.all((lo <= [p.upper for p in lid_links]) & (hi >= [p.lower for p in lid_links]), axis=2)
        cross = []
        for i, j in np.argwhere(overlaps):
            a, b = body_links[i], lid_links[j]
            if _intersects(a, b):
                cross.append([a.name, b.name])
        violations = first["violations"] + second["violations"] + cross
        return {"passed": not violations, "violation_count": len(violations), "violations": violations,
                "cross_arm_violations": cross, "arms": {body.role: first, lid.role: second},
                "pad_skin_tolerance_m": PAD_SKIN_M, "pad_contact_tolerance_m": PAD_CONTACT_TOL_M,
                "scope": SCOPE}
