"""Verify pose registration, virtual work, and the upstream physical pad and tip frames."""

import os
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robot import PandaWorkcell, register_scene, torque_map_at_interface


class KeyframeRobotTests(unittest.TestCase):
    def test_yaw_alignment_preserves_tilt_and_gravity(self):
        source = np.eye(4)
        source[:3, :3] = Rotation.from_euler("ZYX", [0.8, 0.2, -0.1]).as_matrix()
        source[:3, 3] = [-0.4, 0.3, 0.8]
        T = register_scene(source, [0, 0, 0.55, 0, 0, 0, 1])
        registered = T @ source
        np.testing.assert_allclose(registered[:3, 3], [0, 0, 0.55], atol=1e-12)
        np.testing.assert_allclose(T[:3, :3] @ [0, 0, -9.81], [0, 0, -9.81])
        expected = Rotation.from_euler("YX", [0.2, -0.1]).as_matrix()
        np.testing.assert_allclose(registered[:3, :3], expected, atol=1e-12)

    def test_offset_torque_map_matches_contact_point_virtual_work(self):
        rng = np.random.default_rng(17)
        J = rng.normal(size=(6, 7))
        tcp, contact = np.eye(4), np.eye(4)
        tcp[:3, 3] = [-0.21, 0.6, 0.05]
        contact[:3, 3] = [0.8, 0.5, 0.2]
        contact[:3, :3] = Rotation.from_rotvec([0.75, 0.3, 0.1]).as_matrix()
        qdot, wrench = rng.normal(size=7), rng.normal(size=6)
        omega, velocity = np.split(J @ qdot, [3])
        point_velocity = velocity + np.cross(omega, contact[:3, 3] - tcp[:3, 3])
        rotate = contact[:3, :3].T
        power = wrench @ np.r_[rotate @ omega, rotate @ point_velocity]
        T = torque_map_at_interface(J, tcp, contact)
        self.assertAlmostEqual(power, (T @ wrench) @ qdot)

    @unittest.skipUnless(os.environ.get("S2_REFERENCE"), "Requires pinned native Panda installation")
    def test_native_synthetic_contact_frames(self):
        source = np.eye(4)
        work = PandaWorkcell(Path(os.environ["S2_REFERENCE"]), {
            "registration_reference": {"world_from_base": source.tolist(), "phase": "synthetic"}})
        for arm_id in ("arm0", "arm1"):
            arm = work.arms[arm_id]
            finger = 0.012 if arm_id == "arm0" else None
            model = work._locked(arm_id, finger)
            tcp = model.fk(arm["spec"]["q_seed"], "tip")
            interface = tcp.copy()
            width = None
            if finger is None:
                interface[:3, :3] = tcp[:3, :3] @ np.diag([1., -1., -1.])
            else:
                width = arm["zero"] + 2 * finger
                interface[:3, 3] += tcp[:3, :3] @ arm["center"]
                np.testing.assert_allclose([arm["half_w"], arm["half_h"]], [0.007875, 0.008325])
            options = work._postures(arm_id, tuple(interface.ravel()), width)
            self.assertTrue(options)
            first = options[0][0]
            np.testing.assert_allclose(first["tcp_world"], tcp, atol=2e-5)
            self.assertEqual(options[0][2].shape, (7, 6))
            # Flip both contact tangent axes at identical physical geometry.
            # A held gripper should preserve its physical attitude and pad labels.
            if finger is not None:
                interface[:3, :3] = interface[:3, :3] @ np.diag([-1, 1, -1])
                next_options = work._postures(
                    arm_id, tuple(interface.ravel()), width, tuple(first["q"]),
                    tuple(tcp[:3, :3].ravel()), first["orientation_trial"], 0.03, finger)
                self.assertEqual(len(next_options), 1)
                self.assertNotEqual(first["orientation_trial"], next_options[0][0]["orientation_trial"])
                np.testing.assert_allclose(next_options[0][0]["tcp_world"], tcp, atol=2e-5)
                np.testing.assert_allclose(next_options[0][0]["q"], first["q"], atol=1e-5)
