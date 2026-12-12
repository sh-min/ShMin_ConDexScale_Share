"""Synthetic native articulated mechanics and endpoint checks, without S2 experimental data."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from motion import _assembly, _held_contacts, _key, plan_opening
from refine import RefinementSettings
from robot import PandaWorkcell
from test_replay import fixture


def synthetic_pair():
    scene, frame = fixture()
    cell = PandaWorkcell(Path(os.environ["S2_REFERENCE"]), scene)
    cell.registration = np.eye(4)
    arm = cell.arms["arm0"]
    q = arm["spec"]["q_seed"]
    aperture = .024
    finger = (aperture - arm["zero"]) / 2
    tcp = cell._locked("arm0", finger).fk(q, "tip")
    base = tcp.copy()
    base[:3, 3] += tcp[:3, :3] @ arm["center"]
    lid = base.copy()
    lid[:3, 3] += base[:3, :3] @ [0, 0, .055]
    axis = base[:3, :3].T @ [0., 0., 1.]
    scene["hinge"]["axis_parent"] = axis.tolist()
    scene["hinge"]["origin_parent_m"] = [0., 0., .055]
    frame = {**frame, "world_from_link": {"base": base, "lid": lid}, "base_from_lid": np.linalg.solve(base, lid)}
    frame2 = {**frame, "st": frame["st"] + .4, "name": "hold_final"}
    scene["keyframes"] = [frame, frame2]
    site = {"kind": "G", "link": "base", "point_index": 0, "position_local_m": [0., aperture/2, 0.],
            "normal_local": [0,1,0], "aperture_m": aperture, "interface_local_m": [0., 0., 0.],
            "rotation_local": np.eye(3).tolist()}
    posture = {"arm": "arm0", "q": q, "kind": "G", "link": "base", "tcp_rotation_link": np.eye(3).tolist(),
               "finger_joint_m": finger}
    step = {"frame": frame["name"], "proposal": {"profile": [{}]}, "refinement": {
        "contacts": [site], "settings": vars(RefinementSettings())},
        "assignment": {"feasible": True, "arms":["arm0"], "postures":[posture]}}
    return scene, [step, {**step, "frame": frame2["name"]}], cell


@unittest.skipUnless(os.environ.get("S2_REFERENCE"), "Requires native reference installation")
class MotionTests(unittest.TestCase):
    def test_native_solver_tracks_a_moving_synthetic_load(self):
        scene, sequence, cell = synthetic_pair()
        goal = copy.deepcopy(scene["keyframes"][-1])
        for pose in goal["world_from_link"].values():
            pose[0, 3] += .001
        scene["keyframes"][-1] = goal
        with tempfile.TemporaryDirectory() as tmp:
            r = plan_opening(scene, sequence, cell, tmp, steps_per_interval=4)
            self.assertTrue(r["accepted"], r.get("reason"))
            self.assertTrue(r["intervals"][0]["independent"]["passed"])
            self.assertEqual(np.shape(r["arm_q"]["arm0"]), (5, 7))
            self.assertEqual(np.shape(r["arm_tau"]["arm0"]), (4, 7))
            np.testing.assert_allclose(np.array(r["object_world_from_base"])[-1, :3, 3],
                                       goal["world_from_link"]["base"][:3, 3], atol=1e-8)

    def test_cad_hinge_and_polished_pad_transform(self):
        from contact_transfer.full_validation import numeric_contact
        scene, sequence, cell = synthetic_pair()
        frame = scene["keyframes"][0]
        with tempfile.TemporaryDirectory() as tmp:
            p = _assembly(scene, frame, sequence[0], cell, Path(tmp))
            q, stat = _key(p, frame, sequence[0], cell)
            self.assertLess(stat["lid_position_discrepancy_m"], 1e-10)
            self.assertLess(stat["max_joint_correction_rad"], 1e-9)
            contact = _held_contacts(p, 3)[0]
            gap, J, closure, rotation = numeric_contact(p, contact, q)
            self.assertLess(abs(gap), 1e-11)
            np.testing.assert_allclose(closure, np.zeros(3), atol=1e-11)
            np.testing.assert_allclose(rotation, np.eye(3), atol=1e-11)
            self.assertEqual(p.system.nu, 7)
            self.assertEqual(J.shape, (6, 14))

    def test_solver_rejection_never_releases_motion(self):
        scene, sequence, cell = synthetic_pair()
        with tempfile.TemporaryDirectory() as tmp, patch(
                "contact_transfer.trajectory.solve_cito", side_effect=RuntimeError("injected solver rejection")) as native:
            result = plan_opening(scene, sequence, cell, tmp, steps_per_interval=3)
            native.assert_called_once()
            self.assertFalse(result["accepted"])
            self.assertIn("injected solver rejection", result["reason"])
            self.assertNotIn("arm_q", result)
            self.assertTrue((Path(tmp)/"motion_check.json").is_file())
