from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher import TeacherBudget, _tuples, teach_profile
from test_refine import fixture


def test_cross_hand_partition_and_discrete_certified_anchors():
    scene, frame, _ = fixture()
    def unit(hand, link):
        return {"hand": hand, "anatomy": "thumb", "link": link,
                "points_m": [[0., -.02, 0.]], "normals": [[0., -1., 0.]]}
    frame["units"] = [unit("left", "base"), unit("right", "base"), unit("left", "lid")]
    cap = {"type": "gripper", "force_limit_n": 18., "friction": .8, "aperture_m": .07996}
    valid, audit = teach_profile(scene, frame, [cap, cap], TeacherBudget(2, 2, 4))
    assert len(valid) > 1 and len(valid) == audit["counts"]["required_margin_reached"]
    assert all(v["groups"] == [[0, 1], [2]] and v["feasible"] for v in valid)
    assert any(v["point_indices"] == [0, 0] for v in valid)
    assert all(np.isfinite(v["margin"]) and v["margin"] > 0 for v in valid)
    assert audit["tuples"] == 4


def test_preserve_zero_margin_but_exclude_nominally_infeasible():
    scene, frame, _ = fixture()
    frame["world_from_link"]["lid"][0, 3] = 0.
    frame["units"] = [{"hand": "left", "anatomy": "index", "link": "base",
                       "points_m": [[0, 0, -.02]], "normals": [[0, 0, -1]]}]
    profile = [{"type": "point", "friction": .8, "force_limit_n": 40.}]
    valid, audit = teach_profile(scene, frame, profile, TeacherBudget(1, 3, 3))
    assert len(valid) == 1 and valid[0]["point_indices"] == [1]
    assert valid[0]["margin"] < 1e-7 and not valid[0]["passes_required_margin"]
    assert audit["counts"]["nominal_infeasible"] == 2


def test_tuple_budget_best_first():
    candidates = [[(0., 2), (.4, 0)], [(.1, 1), (.2, 9), (.9, 5)]]
    assert list(_tuples(candidates, 3)) == [[2, 1], [2, 9], [0, 1]]


def test_label_manifest_references_the_input_scene():
    import hashlib
    import json
    from tempfile import TemporaryDirectory
    from teacher import generate

    scene, frame, _ = fixture()
    frame["units"] = [{"hand": hand, "anatomy": "index", "link": link,
                       "points_m": [[0, -.02, 0]], "normals": [[0, -1, 0]]}
                      for hand, link in (("right", "base"), ("left", "lid"))]
    scene.update(episode="synthetic-training", keyframes=[frame])
    with TemporaryDirectory(prefix="teacher-test-") as temporary:
        source = Path(temporary) / "synthetic_scene.json"
        source.write_text(json.dumps(scene, default=lambda a: a.tolist()))
        target = Path(temporary) / "output"
        summary = generate([source], target, None, TeacherBudget(1, 1, 1))
        assert summary["status"] == "complete"
        rows = [json.loads(line) for line in (target / "labels.jsonl").read_text().splitlines()]
        assert len(rows) == summary["rows"]
        assert all((target / row["scene"]).resolve() == source for row in rows)
        assert all(row["scene_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest() for row in rows)
        assert any(row["alternatives"] for row in rows)
        with (target / "audit.jsonl").open() as f:
            assert any(json.loads(line)["partitions"] == 0 for line in f)


def test_inconclusive_solver_or_environment_never_becomes_negative_supervision():
    scene, frame, _ = fixture()
    frame["units"] = [{"hand": "left", "anatomy": "index", "link": "base",
                       "points_m": [[0, 0, -.02]], "normals": [[0, 0, -1]]}]
    frame["other_contacts"] = [{"other": "part:pedestal", "normal_force_N": 1.}]
    valid, audit = teach_profile(scene, frame, [{"type": "point"}], TeacherBudget(1, 1, 1))
    assert not valid
    assert audit["partition_assessments"] == [{"groups": [[0]], "status": "unknown"}]
