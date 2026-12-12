"""Whole-step geometry selection uses past contacts and does not filter outliers."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from contact_selection import apply_mesh_contact_selection
from grasp import predict_grasp


class _Plane:
    @property
    def nearest(self):
        return self

    def on_surface(self, points):
        return None, np.abs(points[:, 2]), None


class ContactSelectionTest(unittest.TestCase):
    def test_gap_override_accepts_entire_observation_only_for_this_call(self):
        contacts = [{"segment": finger, "position_part_m": [0., 0., z], "fn_N": 1.}
                    for finger, z in [("thumb_03", 0.), ("index_02", .00144), ("middle_03", 0.)]]
        obs = {"status": "ok", "contacts": contacts, "part": "leg", "hand": "left",
               "component_scale": .3, "contact_st_s": 1., "age_s": 0.}
        ep = {"insertions": [{"number": 1, "frames": [{"t_s": 2., "st_s": 1.}],
                              "observations": {"leg": obs}}]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.obj"
            path.touch()
            with patch("contact_selection.load_mesh", return_value=_Plane()):
                report = apply_mesh_contact_selection(ep, path.parent, {"leg": path}, max_observation_gap_m=.0015)
            self.assertEqual(report["all_positive_contacts_max_gap_m"], .0015)
            self.assertEqual(report["observations_changed"], 0)
            self.assertEqual(report["insertions_mesh_valid"], 1)

            models = SimpleNamespace(vocab=SimpleNamespace(index={"partition": 0}), net1=None, net2=None,
                                     shared_contact_net1=False)
            kwargs = dict(part="leg", hand="left", mesh_path=path, component_scale=.3, contacts=contacts)
            with patch("grasp.enumerate_valid", return_value=["partition"]), \
                 patch("grasp.load_mesh", return_value=_Plane()), \
                 patch("grasp._surface", return_value=(None, None, None, 1.)), \
                 patch("grasp.predict", return_value={"candidates": [], "n_eligible_partitions": 1,
                                                     "partitions": []}) as model:
                relaxed = predict_grasp(models, **kwargs, max_observation_gap_m=.0015)
                baseline = predict_grasp(models, **kwargs)
                model.assert_called_once()
            self.assertEqual(relaxed["max_contact_mesh_gap_m"], .00144)
            self.assertEqual(relaxed["observation_gap_tolerance_m"], .0015)
            self.assertEqual(baseline["status"], "contact_mesh_mismatch")
            self.assertEqual(baseline["observation_gap_tolerance_m"], .001)

    def test_select_latest_complete_valid_hand_set_and_preserve_rejected_original(self):
        source = {"started": "fixture", "assembly": "table", "contacts": "contacts.jsonl.gz"}
        fields = ["a", "b", "plx", "ply", "plz", "fn"]
        fingers = ("thumb_03", "index_03", "middle_03", "index_02")

        def rows(part, hand, last_z_cm):
            return [[part, f"hand:{hand}:{finger}", i, 0., last_z_cm if i==3 else 0., 1.]
                    for i, finger in enumerate(fingers)]

        def obs(part, hand):
            return {"status": "ok", "part": part, "hand": hand, "component_scale": 1.,
                    "contact_st_s": 2., "age_s": 0.,
                    "contacts": [{"segment": finger, "position_part_m": [i*.01, 0., .002 if i==3 else 0.],
                                  "fn_N": 1.} for i, finger in enumerate(fingers)]}

        top, leg = obs("top", "left"), obs("leg4", "right")
        original_leg = list(leg["contacts"])
        insertion = {"number": 1, "frames": [{"st_s": 2., "t_s": 4.}],
                     "observations": {"top": top, "leg4": leg}}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = folder / "record.json"
            record.write_text(json.dumps(source))
            log = folder / source["contacts"]
            with gzip.open(log, "wt") as stream:
                header = {**source, "fields": fields}
                stream.write(json.dumps(header) + "\n")
                # The latest candidate has a fourth finger contact outside the 1 mm gate.
                for st, t, top_z, leg_z in [(1.70, 3.70, .01, .01), (1.88, 3.88, .04, .20),
                                            (1.93, 3.93, .20, .20), (2., 4., .20, .20),
                                            (1.99, 4.01, .01, .01), (2.01, 3.99, .01, .01)]:
                    stream.write(json.dumps({"st": st, "t": t,
                                             "c": rows("top", "left", top_z) + rows("leg4", "right", leg_z)})+"\n")
            provenance = {"record": record.name, "files_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (record, log)}}
            ep = {"insertions": [insertion], "provenance": provenance}
            with patch("contact_selection.load_mesh", return_value=_Plane()):
                report = apply_mesh_contact_selection(ep, folder, {"top": "top.obj", "leg4": "leg.obj"})
        self.assertEqual((report["observations_mesh_valid"], report["insertions_mesh_valid"]), (1, 0))
        self.assertEqual((top["contact_st_s"], leg["contact_st_s"]), (1.88, 2.))
        self.assertEqual([c["segment"] for c in top["contacts"]], list(fingers))
        self.assertAlmostEqual(top["contacts"][-1]["position_part_m"][2], .0004)
        self.assertEqual(leg["contacts"], original_leg)
        self.assertEqual(leg["mesh_contact_selection"]["status"], "no_mesh_valid_frame")
