"""Regression checks for mapping joint Net2 triples to two jaws and a tip."""
import unittest

from condex_proposals import proposals_for_frame


def candidate(rank, first, *, hand_units=("thumb", "index", "middle")):
    pts = [dict(point_index=first + slot, position_part_m=[0.01 * (first + slot), 0., 0.],
                normal_part=[1., 0., 0.], group_units=[unit], conditional_log_probability=-0.5)
           for slot, unit in enumerate(hand_units)]
    return dict(rank=rank, joint_log_probability=-float(rank), points=pts, partition_id=10, partition_rank=1)


class CondexProposalTests(unittest.TestCase):
    def setUp(self):
        self.report = {"parts": {"base": {"candidates": [candidate(1, 10), candidate(2, 20)]},
                                 "lid": {"candidates": [candidate(1, 50), candidate(2, 60)]}}}
        self.frame = {"name": "open_start", "units": [dict(hand="left", anatomy="thumb", link="lid")]}

    def test_feasible_pair_below_raw_budget_keeps_its_exact_points(self):
        def pad_ok(anchor):
            return (anchor["point_index"], anchor["opposite_point_index"]) in ((20, 22), (60, 61))

        audit = {}
        rows = proposals_for_frame(self.report, self.frame, max_pairs=1, pad_ok=pad_ok, diagnostics=audit)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["pair_rank"], row["eligible_pair_rank"]), (4, 1))
        base, lid, dot = row["anchors"]
        self.assertEqual((base["point_index"], base["opposite_point_index"], dot["point_index"]), (20, 22, 21))
        self.assertEqual((lid["point_index"], lid["opposite_point_index"]), (60, 61))
        self.assertEqual(row["model_contacts"]["lid"][row["unused_lid_contact_slot"]]["point_index"], 62)
        self.assertEqual(row["groups"], [[], [0], []])
        self.assertEqual(row["unit_groups"][0], [dict(hand="right", anatomy=u) for u in ("thumb", "middle")])
        self.assertEqual(audit["eligible_ranked_pairs"], 1)
        self.assertEqual(audit["links"]["lid"]["eligible_jaw_assignments"], 1)
        self.assertFalse(audit["diagnostic_top_pair_only"])

    def test_no_eligible_lid_keeps_highest_ranked_model_evidence(self):
        audit = {}
        rows = proposals_for_frame(self.report, self.frame, pad_ok=lambda a: a["link"] == "base", diagnostics=audit)
        self.assertTrue(audit["diagnostic_top_pair_only"])
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(row["pair_rank"] == 1 and row["eligible_pair_rank"] is None for row in rows))
        self.assertEqual(audit["links"]["lid"]["eligible_unique_jaw_pairs"], 0)

    def test_two_grippers_keep_only_four_contacts_and_cover_distinct_pairs(self):
        self.report["parts"]["base"]["candidates"].append(candidate(3, 10))
        rows = proposals_for_frame(self.report, self.frame, support_tip=False, max_pairs=1,
                                   pad_ok=lambda a: a["model_contact"]["contact_slot"] == 0
                                   and a["opposite_model_contact"]["contact_slot"] == 1)
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row["tool_roles"], ["base_gripper", "lid_gripper"])
            self.assertEqual([a["kind"] for a in row["anchors"]], ["G", "G"])
            self.assertEqual(row["unused_base_contact_slot"], 2)
            self.assertEqual(row["unused_lid_contact_slot"], 2)


if __name__ == "__main__":
    unittest.main()
