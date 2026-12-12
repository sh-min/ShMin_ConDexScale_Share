"""Regression checks for case routing and observation time bounds, without model or robot execution."""
import gzip
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from episode import _load_observations, _record
import run


class DeskCaseTest(unittest.TestCase):
    def test_similar_names_cannot_substitute_for_the_second_case(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sid in ("S1-A-2", "S1-B-2", "S1-C-2", "S2"):
                p = root / sid
                p.mkdir()
                (p / "record.json").write_text(json.dumps({
                    "scenario": {"id": sid}, "parts": [], "events": [], "frames": "f", "contacts": "c"
                }))
            self.assertEqual(_record(root, "S1-A", None)[1]["scenario"]["id"], "S1-A-2")
            self.assertEqual(_record(root, "S1-B", None)[1]["scenario"]["id"], "S1-B-2")
            self.assertEqual(_record(root, "S1-C", None)[1]["scenario"]["id"], "S1-C-2")
            with self.assertRaises(ValueError):
                _record(root, "S1-C", "S1-A-2")
            with self.assertRaises(ValueError):
                _record(root, "S1-B", "S1-C-2")
            with self.assertRaises(ValueError):
                _record(root, "S2-A", None)
            for forbidden in ("S1-A-2", "S1-B-2", "S1-C-2", "S2"):
                with self.subTest(forbidden=forbidden), self.assertRaises(ValueError):
                    _record(root, "S2-A", forbidden)
            p = root / "provided-second-episode.json"
            p.write_text(json.dumps({"scenario": {"id": "S2-A"}, "parts": [], "events": [],
                                     "frames": "f", "contacts": "c"}))
            self.assertEqual(_record(root, "S2-A", None)[0], p)

    def test_contacts_are_causal_and_specific_to_hand_and_part(self):
        info = {"assembly": "desk", "started": "fixture"}
        parts = {"top": {"scale": .3}, "leg4": {"scale": .3}}
        insertion = {"top_part": "top", "leg": "leg4", "holder_hand": "left",
                     "manipulator_hand": "right", "observations": {}, "frames": [{"t_s": 3., "st_s": 2.}]}
        header = {**info, "fields": ["a","b","plx","ply","plz","fn"],
                  "parts": [{"id": p, "kg": .1, "scale": .3} for p in parts]}
        def rows(part, side, x):
            return [[part, f"hand:{side}:{finger}_03", x, 0, 0, 1.]
                    for finger in ("thumb","index","middle")]
        steps = [header, {"t": 2.8, "st": 1.8, "c": rows("top", "left", 2)},
                 {"t": 3., "st": 2., "c": rows("leg4", "left", 9)},
                 {"t": 3.2, "st": 2.2, "c": rows("leg4", "right", 4) + rows("top", "left", 5)}]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "contacts.gz"
            with gzip.open(path, "wt") as stream:
                for step in steps:
                    stream.write(json.dumps(step) + "\n")
            _load_observations(path, info, parts, [insertion])
        observations = insertion["observations"]
        self.assertEqual(observations["top"]["status"], "ok")
        self.assertAlmostEqual(observations["top"]["contacts"][0]["position_part_m"][0], .006)
        self.assertEqual(observations["top"]["contact_st_s"], 1.8)
        self.assertEqual(observations["leg4"]["status"], "insufficient_contacts")

    def test_inspect_outputs_cannot_mix_tasks_cases_or_retries(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "episode"
            source.mkdir()
            outputs = root / "runs"
            for case in ("S1-A", "S2-A", "S1-A"):
                record = {"case_id": case, "source_scenario_id": case, "insertions": [],
                          "legs_without_approach": [],
                          "provenance": {"record": "demo.json", "files_sha256": {"demo.json": "fixture"}}}
                argv = ["run.py", "--case", case, "--stage", "inspect", "--episode-dir", str(source),
                        "--output-root", str(outputs)]
                with patch("sys.argv", argv), patch("episode.prepare_episode", return_value=record), \
                     redirect_stdout(io.StringIO()):
                    self.assertEqual(run.main(), 0)
            reports = list(outputs.glob("table_assembly/*/*/summary.json"))
            self.assertEqual(len(reports), 3)
            for path in reports:
                report = json.loads(path.read_bytes())
                self.assertEqual(report["case_id"], path.parents[1].name)
                self.assertEqual(report["source_scenario_id"], path.parents[1].name)
                self.assertEqual(report["task"], "table_assembly")

    def test_tip_preview_limits_relaxation_to_one_diagnostic_insertion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "demo.json").write_text("{}")
            segments = [{"number": i, "leg": f"leg{i}", "socket": f"sock{i}", "top_part": "top",
                         "holder_hand": "left", "manipulator_hand": "right", "approach_t_s": 0.,
                         "seat_t_s": 1., "frames": [], "observations": {}} for i in (1, 2)]
            record = {"case_id": "S1-A", "source_scenario_id": "S1-A-2", "insertions": segments,
                      "legs_without_approach": [], "provenance": {"record": "demo.json",
                      "files_sha256": {"demo.json": "fixture"}}}
            args = ["run.py", "--case", "S1-A", "--stage", "preview", "--preview-insertion", "2",
                    "--tabletop-tool", "tip", "--net1", "shared-contact",
                    "--episode-dir", tmp, "--output-root", str(root / "runs")]
            with patch("sys.argv", args), patch("episode.prepare_episode", return_value=record), \
                 patch("run.required_meshes", return_value={}), \
                 patch("run.compute_grasps", return_value={"insertions": {"2": {}}}) as grasps, \
                 patch("run.record_preview", return_value={"status": "no_grasp", "preview_video": None}) as film, \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(run.main(), 2)
            inputs, _, gap = grasps.call_args.args
            self.assertEqual(inputs["insertions"], [segments[1]])
            self.assertEqual(gap, .0015)
            self.assertEqual(grasps.call_args.kwargs["tabletop_tool"], "tip")
            self.assertEqual(grasps.call_args.kwargs["net1_variant"], "shared-contact")
            self.assertIs(film.call_args.args[1], record)
            self.assertEqual(film.call_args.args[-1], "tip")
            summary = json.loads(next(root.rglob("summary.json")).read_bytes())
            self.assertFalse(summary["baseline"])
            self.assertEqual(summary["preview_insertion"], 2)
            self.assertEqual(summary["tabletop_tool"], "tip")
            self.assertEqual(summary["net1_variant"], "shared-contact")
            self.assertFalse(list(root.rglob("physics.json")))

if __name__ == "__main__":
    unittest.main()
