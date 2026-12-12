import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import run
from refine import RefinementSettings
from sequence import compatible_orders, replay_opening
from transfer import target_scene, transfer_proposal


def fixture():
    pose = np.eye(4)
    pose[:3, 3] = [1., 2., 1.]
    lid = pose.copy()
    lid[2, 3] += 0.1
    local = np.linalg.solve(pose, lid)
    geo = dict(vertices_m=[[0., 0., 0.]], points_m=[[0.01, 0., 0.]],
               normals=[[0., 0., 1.]], component_scale=.4, mass_kg=1.)
    frame = dict(name="open_start", t=1., st=.5, world_from_link=dict(base=pose, lid=lid),
                 base_from_lid=local, hinge_rad=.5, history=[], units=[], other_contacts=[],
                 motion={k: dict(linear_velocity_world_m_s=[0., 0., .1]) for k in ("base", "lid")})
    return dict(hinge=dict(origin_parent_m=[.1, 0., 0.]), links={k: geo.copy() for k in ("base", "lid")},
                registration_reference=dict(phase="open_start", world_from_base=pose.tolist()), keyframes=[frame])


class PipelineTests(unittest.TestCase):
    def test_scaled_transfer_keeps_material_ids_and_operates_about_registration_origin(self):
        src = fixture()
        target = target_scene(src, 2., [2., 0.2])
        k = target["keyframes"][0]
        np.testing.assert_allclose(np.array(k["world_from_link"]["lid"])[:3, 3], [1., 2., 1.2])
        np.testing.assert_allclose(k["base_from_lid"], np.linalg.solve(k["world_from_link"]["base"], k["world_from_link"]["lid"]))
        self.assertEqual(target["links"]["lid"]["mass_kg"], .2)
        self.assertEqual(src["links"]["base"]["points_m"][0][0], .01)
        anchor = dict(kind="P", point_index=0, link="base")
        for prior in (dict(feasible=False), dict(feasible=True, contacts=[anchor])):
            p = transfer_proposal(dict(anchors=[anchor]), prior, target)
            self.assertEqual(p["anchors"][0]["position_local_m"], [.02, 0., 0.])
        with self.assertRaisesRegex(ValueError, "masses"):
            target_scene(src, 2., None)

    def test_group_order_can_swap_but_material_location_cannot_jump(self):
        scene = fixture()
        frame = scene["keyframes"][0]
        frame["units"] = [dict(hand="left", anatomy="thumb", link="lid", points_m=[[.01,0.,0.]], normals=[[0.,0.,1.]]),
                          dict(hand="right", anatomy="index", link="base", points_m=[[.01,0.,0.]], normals=[[0.,0.,1.]])]
        proposals = run.observed_proposals(scene, frame)
        self.assertEqual(len(proposals), 3)  # PG, GP and GG for two observed groups
        p = proposals[-1]
        held = p["anchors"][::-1]
        units = [{("right","index")}, {("left","thumb")}]
        matches = list(compatible_orders(frame, p, held, units, RefinementSettings()))
        self.assertEqual([m[1] for m in matches], [(1,0)])
        p["anchors"][0] = {**p["anchors"][0], "position_local_m": [9.,0.,0.]}
        self.assertEqual(list(compatible_orders(frame, p, held, units, RefinementSettings())), [])

    @unittest.skipUnless(os.environ.get("S2_REFERENCE"), "Needs the pinned reference dependencies")
    def test_no_observations_do_not_create_an_extra_arm_or_a_motion_result(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "new"
            args = SimpleNamespace(episode=Path(temp), phase=["open_start"], checkpoint=None, observed_groups=True, target_scale=1.,
                                   target_masses=None, replay=False, output=output)
            with patch.object(run, "load_scene", return_value=fixture()):
                run.run(args)
            summary = json.loads((output / "summary.json").read_text())
            self.assertFalse(summary["motion_executed"])
            self.assertEqual(summary["keyframes"][0]["candidates"], 0)
            self.assertEqual(json.loads((output / "open_start.json").read_text()), [])

    @unittest.skipUnless(os.environ.get("S2_REFERENCE"), "Needs the pinned reference dependencies")
    def test_select_one_plan_before_simulation_and_keep_a_failed_rollout(self):
        frame = fixture()["keyframes"][0]
        frame["units"] = [dict(hand="left", anatomy="thumb")]
        records = [[dict(proposal=dict(groups=[[0]]), refinement=dict(contacts=[]),
                         robot=dict(feasible=True, assignments=[dict(arms=[a], feasible=True, postures=[])]))
                    for a in ("arm0", "arm2")]]
        def plan(scene, path, cell, target):
            cost = {"arm0": 5., "arm2": 1.}[path[0]["assignment"]["arms"][0]]
            return dict(accepted=True, intervals=[dict(objective=cost)])
        rollouts = []
        def replay(scene, path, cell, **kwargs):
            if kwargs.get("preflight_only"):
                return dict(status="preflight_accepted")
            rollouts.append(path[0]["assignment"]["arms"][0])
            return dict(status="replay_failed", passed=False, motion_executed=True)
        with tempfile.TemporaryDirectory() as dest, patch("motion.plan_opening", side_effect=plan), \
                patch("sequence.endpoint_cost", return_value=0.), patch("replay.replay_sequence", side_effect=replay):
            result = replay_opening({"keyframes":[frame]}, records, None, Path(dest), Path(dest))
            self.assertEqual(rollouts, ["arm2"])
            self.assertTrue(Path(dest, "selection.json").is_file())
            self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
