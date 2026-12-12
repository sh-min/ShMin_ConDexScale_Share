"""Synthetic checks for link-separated anchors and joint partition supervision."""
import io
import itertools
import unittest

import torch

from model import (SharedContactModel, checkpoint_payload, load_trained_model,
                   partition_candidates, predict_frame, supervised_loss)


def sample():
    base = {"mass_kg": 1., "points_m": [[0., 0., 0.], [1., 0., 0.], [0., 1., .2]],
            "normals": [[0., 0., 1.]] * 3}
    lid = {"mass_kg": .1, "points_m": [[.1, .2, .1], [.2, .3, .2]],
           "normals": [[0., 1., 0.]] * 2}
    scene = {"links": {"base": base, "lid": lid}, "gravity_world_m_s2": [0, 0, -9.81],
             "source_contact_parameters": {"hand_mu": .6, "part_mu": .3},
             "hinge": {"upper_rad": 1.5, "axis_parent": [0., 1., 0.]}}
    hands = [("left", "index", "base"), ("right", "thumb", "base"), ("left", "palm", "lid")]
    units = [dict(hand=h, anatomy=a, link=k, points_m=[scene["links"][k]["points_m"][0]],
                  normals=[scene["links"][k]["normals"][0]]) for h, a, k in hands]
    motion = dict(linear_velocity_world_m_s=[0., 0., 0.], angular_velocity_world_rad_s=[0., 0., 0.])
    frame = dict(name="opening", units=units, hinge_rad=.3, motion={k: motion for k in scene["links"]},
                 world_from_link={k: torch.eye(4).tolist() for k in scene["links"]})
    return scene, frame


class SharedContactTests(unittest.TestCase):
    def test_partition_score_sees_which_group_received_each_tool(self):
        with torch.random.fork_rng():
            torch.manual_seed(17)
            net = SharedContactModel()
            units, points, context = torch.randn(3, 256), torch.randn(5, 128), torch.randn(128)
            tools = torch.randn(2, 128)
            groups = ((0, 1), (2,))
            score = net.partition((units, points, context, tools), groups)[0]
            swapped = net.partition((units, points, context, tools.flip(0)), groups)[0]
            self.assertGreater((score - swapped).detach().abs().item(), 1.e-6)

    def test_canonical_cover(self):
        owners = ["base", "lid", "base", "lid", "base", "base"]
        result = partition_candidates(owners, 3, 1024)
        expected = set()
        for labels in itertools.product(range(3), repeat=len(owners)):
            groups = [[i for i, label in enumerate(labels) if label == g] for g in range(3)]
            if all(g and len({owners[i] for i in g}) == 1 for g in groups):
                expected.add(tuple(sorted(map(tuple, groups), key=lambda g: g[0])))
        self.assertEqual(set(result), expected)
        self.assertEqual(len(partition_candidates(owners, 3, 2)), 2)
        self.assertEqual(partition_candidates(owners, 1, 2), [])

    def test_cross_hand_training_and_decoding(self):
        scene, frame = sample()
        net = SharedContactModel()
        profile = [{"type": "point", "friction": .6}, {"type": "gripper", "force_limit_n": 20.}]
        with self.assertRaisesRegex(ValueError, "trained"):
            predict_frame(net, scene, frame, [profile])
        groups = [[0, 1], [2]]
        teacher = [dict(groups=groups, point_indices=[0, 0], margin=.2, feasible=True),
                   dict(groups=groups, point_indices=[1, 1], margin=.3, feasible=True)]
        loss = supervised_loss(net, scene, frame, profile, teacher)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(net.layers[0].attention.in_proj_weight.grad).all())
        # Only the synthetic fixture ever serializes this throwaway test state.
        torch.optim.SGD(net.parameters(), lr=1e-4).step()
        buffer = io.BytesIO()
        torch.save(checkpoint_payload(net, 1), buffer)
        buffer.seek(0)
        loaded = load_trained_model(buffer)
        proposals = predict_frame(loaded, scene, frame, [profile], beam_width=10)
        self.assertEqual(len(proposals), 6)
        mass = sum(torch.exp(torch.tensor(p["tuple_log_prob"])).item() for p in proposals)
        self.assertAlmostEqual(mass, 1., places=5)
        for p in proposals:
            self.assertEqual(p["groups"], groups)
            for b, link, kind in zip(p["anchors"], ("base", "lid"), ("P", "G")):
                self.assertEqual((b["link"], b["kind"]), (link, kind))
                self.assertEqual(b["position_local_m"], scene["links"][link]["points_m"][b["point_index"]])

    def test_reject_incompatible_or_invalid_supervision(self):
        scene, frame = sample()
        net = SharedContactModel()
        with self.assertRaisesRegex(ValueError, "invalid link"):
            supervised_loss(net, scene, frame, ["point", "point"],
                            [dict(groups=[[0, 2], [1]], point_indices=[0, 0], margin=1, feasible=True)])
        buffer = io.BytesIO()
        torch.save({"state_dict": {}}, buffer)
        buffer.seek(0)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            load_trained_model(buffer)


if __name__ == "__main__":
    unittest.main()


def test_quality_depends_on_group_to_site_assignment():
    with torch.random.fork_rng():
        torch.manual_seed(17)
        model = SharedContactModel()
        pooled = torch.randn(128)
        groups = torch.randn(2, 128)
        points = torch.randn(2, 128)
        score = model.log_margin(pooled, groups, points, [0, 1])
        swapped = model.log_margin(pooled, groups, points, [1, 0])
        assert (score - swapped).abs().item() > 1e-6
        # Reordering a complete assignment must preserve its score.
        permuted = model.log_margin(pooled, groups.flip(0), points, [1, 0])
        assert torch.allclose(score, permuted)


def test_prn_denominator_uses_only_known_partition_outcomes():
    from model import _assessed_candidates

    frame = {"units": [{"link": "base"}] * 3}
    profile = ["point", "gripper"]
    positive, rejected, unknown = (((0, 1), (2,)), ((0,), (1, 2)), ((0, 2), (1,)))
    labels = {positive: {(1, 2): 0.}}
    assessments = [{"groups": g, "status": s} for g, s in
                   [(positive, "feasible"), (rejected, "all_tested_rejected"), (unknown, "unknown")]]
    assert _assessed_candidates(frame, profile, labels, assessments) == [positive, rejected]
    assert _assessed_candidates(frame, profile, labels, None) == [positive]
