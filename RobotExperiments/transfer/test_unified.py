"""Unit and native integration checks using synthetic solids only."""

from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from anchor_transfer import HoldSearch, proposals, geometry_search
from desk import DeskRoles, body_properties, load_model, pose_error, free_models
from motion import aligned_tip, plan_opening
from refine import RefinementSettings, _anchor_options, refine_proposal
from replay import endpoint_screen, replay_sequence
from robot import PandaWorkcell
from test_anchor_transfer import sample
from transfer import target_scene
from unified import execute_one, parse_args, read
from common import write_json


def fixture():
    scene, report = sample()
    scene["task"] = "assembly"
    scene["episode"] = "synthetic"
    scene["links"] = {
        a: dict(scene["links"][b], component_scale=1.0) for a, b in [("top", "base"), ("leg", "lid")]
    }
    report["parts"] = {
        a: dict(report["parts"][b], hand=h) for a, b, h in [("top", "base", "left"), ("leg", "lid", "right")]
    }
    scene.pop("hinge")
    poses = {"top": np.eye(4), "leg": np.eye(4)}
    poses["top"][2, 3] = 0.55
    poses["leg"][:3, 3] = [0.06, 0, 0.65]
    scene.update(
        registration_reference=dict(phase="approach", world_from_base=poses["top"]),
        friction=0.6,
        assembly=dict(
            peg=np.eye(4),
            hole=np.eye(4),
            leg="leg4",
            socket="sock4",
            roll_lock=False,
            criteria=dict(distance_m=0.001, axis_deg=8, roll_deg=15, hold_s=0.5),
        ),
        keyframes=[
            dict(st=1.0 + i * 0.4, name=n, units=[], world_from_link=deepcopy(poses))
            for i, n in enumerate(["approach", "hold_final"])
        ],
        components={},
        source_to_target_scale=1.0,
    )
    for name, link in [("top", "top"), ("leg4", "leg"), ("sock4", "top")]:
        T = np.eye(4)
        if name == "sock4":
            T[0, 3] = 0.05
        scene["components"][name] = dict(
            link=link,
            mass_kg=0.01 if name == "sock4" else 0.1,
            center_m=[0.0, 0.0, 0.0],
            inertia_per_kg=np.eye(3) * 0.0002,
            transform=T,
            pieces=[dict(center=[0, 0, 0], half=[0.008] * 3 if name == "sock4" else [0.02] * 3)],
        )
    for link, body in body_properties(scene).items():
        scene["links"][link].update(body=body, mass_kg=body["mass_kg"])
    return scene, report


def test_both_parts_remain_independent_under_transfer(tmp_path):
    scene, report = fixture()
    target = target_scene(scene, 2.0, [0.11, 0.1])
    a = target["links"]["top"]["body"]
    b = scene["links"]["top"]["body"]
    assert a["mass_kg"] == pytest.approx(0.11)
    np.testing.assert_allclose(a["inertia"], np.asarray(b["inertia"]) * 4)
    np.testing.assert_allclose(a["center_m"], np.asarray(b["center_m"]) * 2)
    assert target["components"]["sock4"]["transform"][0][3] == 0.1
    frame = target["keyframes"][0]
    load, _, _, _ = load_model(target, frame)
    assert load.E.shape == (12, 6) and len(load.vertices) == 64
    model = free_models(target, tmp_path)
    assert model.nq == 14 and model.nv == 12
    q = np.concatenate([np.r_[np.array(frame["world_from_link"][k])[:3, 3], [0, 0, 0, 1]] for k in model.names])
    np.testing.assert_allclose(load.nominal, model.gravity(q), atol=1e-9)
    assert target["assembly"]["criteria"] == scene["assembly"]["criteria"]


def test_same_triplet_filter_and_force_screen(tmp_path):
    scene, report = fixture()
    roles = DeskRoles(scene)
    rows = list(proposals(report, True, roles))
    assert rows and all(r["anchors"][2]["link"] == "top" for r in rows)
    assert rows[0]["unit_groups"][0][0]["hand"] == "left"
    assert rows[0]["unit_groups"][1][0]["hand"] == "right"
    report["decode_policy"] = "top_third_slot_bottom"
    assert not list(proposals(report, True, roles))
    report.pop("decode_policy")
    src = HoldSearch(scene, RefinementSettings(), regions=roles)
    audit, ranked, stats = geometry_search(report, True, src, src, 1, tmp_path)
    assert stats["held_all_loads"] and audit and ranked
    assert refine_proposal(scene, scene["keyframes"][0], rows[0])["feasible"]


def test_screen_uses_native_cad_even_if_display_is_empty(tmp_path):
    scene, report = fixture()
    g = scene["links"]["top"]
    cad = tmp_path / "synthetic.npz"
    np.savez(cad, vertices=g.pop("vertices_m"), faces=g.pop("faces"))
    g["full_cad"] = str(cad)
    row = next(proposals(report, False))
    found = _anchor_options(g, row["anchors"][0], row["profile"][0], RefinementSettings())
    assert found[0]["aperture_m"] == pytest.approx(0.04)


def test_precise_axis_preserves_roll():
    R = Rotation.from_rotvec([0.012, 0.01, 0.4]).as_matrix()
    out = aligned_tip(R, [0.0, 0.0, -1.0])
    np.testing.assert_allclose(out[:, 2], [0, 0, 1], atol=1e-15)
    np.testing.assert_allclose(out.T @ out, np.eye(3), atol=1e-15)
    assert np.dot(out[:, 0], R[:, 0]) > 0.999


def test_no_plan_no_execution(tmp_path):
    with patch("unified.replay_sequence", side_effect=AssertionError):
        assert execute_one(tmp_path, {}, dict(GGP=dict(status="no_target_geometry")), None, {}) is None


@pytest.mark.skipif(not os.getenv("S2_REFERENCE"), reason="Requires reference tools")
def test_two_free_models_native_cito_and_measured_replay(tmp_path):
    import mujoco as mj

    scene, report = fixture()
    root = Path(os.environ["S2_REFERENCE"])
    cell = PandaWorkcell(root, scene, two_grippers=True)
    cell.registration = np.eye(4)
    sites, postures = [], []
    for a, link in zip(cell.arms, ("top", "leg")):
        arm = cell.arms[a]
        q = arm["spec"]["q_seed"]
        width = 0.04
        finger = (width - arm["zero"]) / 2
        T = cell._locked(a, finger).fk(q, "tip")
        T[:3, 3] += T[:3, :3] @ arm["center"]
        for f in scene["keyframes"]:
            f["world_from_link"][link] = T.copy()
        site = dict(
            kind="G",
            link=link,
            point_index=0,
            position_local_m=[0, 0.02, 0],
            normal_local=[0, 1, 0],
            aperture_m=0.04,
            interface_local_m=[0, 0, 0],
            rotation_local=np.eye(3).tolist(),
            opposite_pad_local_m=[0, -0.02, 0],
        )
        sites.append(site)
        postures.append(
            dict(arm=a, q=q, kind="G", link=link, tcp_rotation_link=np.eye(3).tolist(), finger_joint_m=finger)
        )
    profiles = [dict(friction=0.8)] * 2
    check = endpoint_screen(scene, scene["keyframes"][0], cell, root, sites, profiles)
    assert check(postures) is None
    seq = [
        dict(
            frame=f["name"],
            proposal=dict(profile=profiles),
            refinement=dict(
                contacts=sites, settings=vars(RefinementSettings()), feasible=True, frame=f["name"]
            ),
            assignment=dict(
                feasible=True,
                arms=list(cell.arms),
                postures=postures,
                certificate=dict(feasible=True, torques_Nm=np.zeros((1, 14))),
            ),
        )
        for f in scene["keyframes"]
    ]
    scene["keyframes"][-1]["world_from_link"]["leg"][0, 3] += 0.001
    result = plan_opening(scene, seq, cell, tmp_path, steps_per_interval=4)
    assert result["accepted"], result.get("reason")
    assert result["intervals"][0]["independent"]["passed"]
    assert set(result["object_world_from_link"]) == {"top", "leg"}
    measured = replay_sequence(scene, seq, cell, reference_root=root, output_dir=tmp_path, trajectory=result)
    assert measured["motion_executed"], measured
    assert not measured["passed"]  # Synthetic peg and socket never touch.
    assert not measured["object_actuated"]
    model = mj.MjModel.from_xml_path(str(tmp_path / "s1_replay_scene.xml"))
    assert model.nu == 18 and model.nv == 18 + 12 and not model.neq
    assert measured["final_pair"]["socket_normal_force_N"] == 0


def test_only_lowest_cost_profile_is_executed_even_if_it_fails(tmp_path):
    profiles = {}
    for name, cost in [("GG", 3.0), ("GGP", 2.0)]:
        out = tmp_path / name
        plan = out / "replay-001"
        plan.mkdir(parents=True)
        for f in (
            plan / "keyframes.json",
            plan / "motion.json",
            out / "anchor_search.json",
            out / "target_search.json",
        ):
            write_json(f, [])
        profiles[name] = dict(status="profile_plan_accepted", replay=dict(selected=plan.name, cost=cost))

    def fail(*args, **kwargs):
        assert (tmp_path / "selection.json").is_file()
        assert kwargs["output_dir"].parent.name == "GGP"
        return dict(status="replay_failed", motion_executed=True, passed=False)

    with (
        patch("unified.PandaWorkcell"),
        patch("unified.export"),
        patch("unified.replay_sequence", side_effect=fail) as replay,
    ):
        assert execute_one(tmp_path, {}, profiles, None, {}) == "GGP"
        replay.assert_called_once()
    assert profiles["GGP"]["passed"] is False


def test_no_ground_truth_seating_from_alignment_alone():
    scene, _ = fixture()
    leg = np.eye(4)
    leg[0, 3] = 0.05
    leg[:3, :3] = Rotation.from_euler("z", np.pi).as_matrix()
    vals = pose_error(scene, np.eye(4), leg)
    assert vals["distance_m"] == 0 and vals["axis_deg"] == 0
    assert "seated" not in vals


def test_both_tasks_use_the_same_bounded_proposal_path(tmp_path):
    from unified import solve

    for task, make in [("assembly", fixture), ("box", sample)]:
        for mask in (True, False):
            folder = tmp_path / (task + str(mask))
            folder.mkdir()
            scene, report = make()
            scene["task"] = task
            if task == "box":
                scene["registration_reference"] = dict(phase="open_start", world_from_base=np.eye(4))
                for geo in scene["links"].values():
                    geo["component_scale"] = 1.0
                for f in scene["keyframes"]:
                    f.update(
                        history=[],
                        other_contacts=[],
                        motion={k: dict(linear_velocity_world_m_s=[0.0] * 3) for k in scene["links"]},
                    )
            report.update(seed=17, training_performed=False, network_inference_executed=True)
            for key, kind in [("net1", "Stage1Net"), ("net2", "Stage2CondNet")]:
                report[key] = dict(sha256="synthetic", state_loaded_strictly=True, **{"class": kind})
            first = "top" if task == "assembly" else "base"
            if mask:
                report.update(decode_policy=first + "_third_slot_bottom")
            for link, g in scene["links"].items():
                for attr in ("points_m", "normals"):
                    g[attr].extend([g[attr][0]] * (2048 - len(g[attr])))
                part = report["parts"][link]
                part.update(
                    net1_forward_executed=True,
                    net2_forward_executed=True,
                    source=dict(age_s=0.0, part_local_contact_to_mesh_max_m=0.0),
                )
                if mask and link == first:
                    row = part["candidates"][0]
                    row["points"][1], row["points"][2] = row["points"][2], row["points"][1]
            write_json(folder / "scene.json", scene)
            write_json(folder / "network_predictions.json", report)
            args = SimpleNamespace(
                support_mask=mask,
                desk_scale=1.0,
                box_scale=1.0,
                radius_mm=8.0,
                options=1,
                pad_depth_mm=0.5,
                pad_normal_deg=15.0,
                tools="auto",
                proposals=1,
                robot_budget=1,
                max_plans=1,
            )
            cell = SimpleNamespace(
                metadata={}, check=lambda *a, **k: dict(feasible=False, status="no_ik", assignments=[])
            )
            with (
                patch("anchor_transfer.PandaWorkcell", return_value=cell),
                patch("unified.replay_sequence") as replay,
            ):
                result = solve(folder, args, None)
                assert result["passed"] is None and not result["motion_executed"]
                assert set(result["profiles"]) == {"GG", "GGP"}
                replay.assert_not_called()
                for name in result["profiles"]:
                    assert (folder / name / "contacts.html").is_file()

def test_default_command_matches_published_baseline():
    snapshot = Path(__file__).resolve().parents[1] / "results/2026-12-12/summary.json"
    settings = read(snapshot)["settings"]
    assert settings["tools"] == "GGP" and settings["support_mask"] is True
    assert vars(parse_args([])) == settings
    assert vars(parse_args(["--tools", "GGP", "--support-mask"])) == settings
