"""Diagnostic wrist targets use measured motion and learned pad anchors."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from desk_preview_trial import TCP_REFERENCE, run_preview_trial
from robot import _pose


class DiagnosticWristTests(unittest.TestCase):
    def setUp(self):
        top = [0, 0, 0, 0, 0, 0, 1]
        leg = [.05, 0, 0, 0, 0, 0, 1]
        self.segment = {"number": 1, "leg": "leg4", "socket": "sock4", "top_part": "top",
                        "holder_hand": "left", "manipulator_hand": "right", "seat_t_s": .1,
                        "frames": [{"t_s": 0., "st_s": 1., "poses": {"top": top, "leg4": leg}},
                                   {"t_s": .1, "st_s": 1.1, "poses": {"top": top, "leg4": [0, *leg[1:]]}}]}
        self.episode = {"case_id": "S1-A", "source_scenario_id": "fixture", "insertions": [self.segment]}
        self.reports = {}
        for part, side in (("top", "left"), ("leg4", "right")):
            self.reports[part] = {"net1_forward_executed": True, "net2_forward_executed": True,
                                  "selected": {"part": part, "hand": side, "rank": 1,
                                               "anchor_point_index": 18, "jaw_width_m": .01,
                                               "pad_points_part_m": [[0., -.005, 0.], [0., .005, 0.]]},
                                  "source": {"case_id": "S1-A", "source_scenario_id": "fixture",
                                             "insertion_number": 1}}

    def preview(self):
        return run_preview_trial(self.episode, self.segment, self.reports, Path("."), None, on_frame=None)

    @patch("desk_preview_trial._trial", return_value={"status": "passed", "passed": True, "steps_completed": 25})
    def test_finite_wrist_trial_receives_fixed_offsets_and_moves_only_the_commanded_part(self, trial):
        result = self.preview()
        self.assertFalse(result["baseline"])
        self.assertFalse(result["panda_kinematics_evaluated"])
        self.assertTrue(result["passed"])
        self.assertEqual(trial.call_args.kwargs["tcp_key"], TCP_REFERENCE)
        plan = trial.call_args.args[2]
        self.assertEqual(plan["side_to_part"], {"left": "top", "right": "leg4"})
        start, end = [row["arms"] for row in plan["samples"]]
        for side, delta in (("left", [0., 0., 0.]), ("right", [-.05, 0., 0.])):
            a = _pose(start[side][TCP_REFERENCE])
            b = _pose(end[side][TCP_REFERENCE])
            np.testing.assert_allclose(b[:3, 3] - a[:3, 3], delta)
            np.testing.assert_allclose(b[:3, :3], a[:3, :3])
        self.segment["seat_t_s"] = None
        result = self.preview()
        self.assertEqual(result["status"], "reference_incomplete")
        self.assertIsNone(result["passed"])

    @patch("tabletop_tip.plan_tabletop_tip")
    @patch("desk_preview_trial._trial", return_value={"status": "failed", "passed": False, "steps_completed": 25})
    def test_tip_preview_uses_support_target_and_only_the_leg_grasp(self, trial, plan_tip):
        first, final = np.eye(4), np.eye(4)
        first[2, 3], final[2, 3] = .42, .44
        plan_tip.return_value = [first, final], {"radius_m": .025}
        del self.reports["top"]
        result = run_preview_trial(self.episode, self.segment, self.reports, Path("."), None, on_frame=None,
                                   tabletop_tool="tip")
        self.assertEqual(result["tools"], {"left": {"part": "top", "tool": "tip"},
                                           "right": {"part": "leg4", "tool": "gripper"}})
        plan = trial.call_args.args[2]
        self.assertEqual(plan["support_tip"], {"side": "left", "radius_m": .025})
        self.assertEqual(set(plan["learned_grasps"]), {"leg4"})
        for sample, target in zip(plan["samples"], (first, final)):
            np.testing.assert_allclose(_pose(sample["arms"]["left"][TCP_REFERENCE]), target)

    @patch("desk_preview_trial._trial")
    def test_refuses_missing_grasp_short_reference_or_mixed_provenance(self, trial):
        self.reports["leg4"]["source"]["insertion_number"] = 2
        with self.assertRaisesRegex(ValueError, "different episode or insertion"):
            self.preview()
        self.segment["frames"].pop()
        self.assertEqual(self.preview()["status"], "reference_too_short")
        self.reports["leg4"] = {"status": "contact_mesh_mismatch"}
        result = self.preview()
        self.assertEqual(result["reason"], {"leg4": "contact_mesh_mismatch"})
        self.assertIsNone(result["passed"])
        trial.assert_not_called()
