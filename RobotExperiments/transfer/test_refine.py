"""Synthetic mass/geometry/force checks; these are not an S2 experiment."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from refine import (RefinementSettings, _anchor_options, _joint_map, _mesh_com,
                    _pad_geometry, certify_at_posture, refine_proposal)
from transfer import target_scene, transfer_proposal


def box_geometry():
    vertices = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * 0.02
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
             [3, 7, 6], [3, 6, 2], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]]
    return {"vertices_m": vertices, "faces": faces, "mass_kg": 0.1,
            "points_m": [[0, -.02, 0], [0, 0, -.02], [0, 0, .02]], "normals": [[0, -1, 0], [0, 0, -1], [0, 0, 1]]}


def fixture():
    lid = np.eye(4)
    lid[:3, 3] = [.05, 0, .05]
    scene = {"links": {k: box_geometry() for k in ["base", "lid"]},
             "gravity_world_m_s2": [0, 0, -9.81], "hinge": {"origin_parent_m": [0, 0, .05], "axis_parent": [0, 1, 0]}}
    frame = {"name": "fixture", "world_from_link": {"base": np.eye(4), "lid": lid}}
    anchors = [{"link": name, "kind": "G", "point_index": 0} for name in ["base", "lid"]]
    return scene, frame, {"anchors": anchors}


def test_joint_wrench_is_internal_but_free_axis_is_not():
    origin, point, axis = np.zeros(3), np.array([0.1, 0.2, 0]), np.array([0, 1, 0.])
    base = _joint_map(point, np.eye(3), "base", origin, point, axis)
    lid = _joint_map(point, np.eye(3), "lid", origin, point, axis)
    assert np.allclose((lid - base) @ [1, 0, 2, -3, 4, 6], 0)
    assert np.allclose((lid - base) @ [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1])


def test_grasp_patch_and_com():
    geo = box_geometry()
    assert np.allclose(_mesh_com(geo), np.zeros(3))
    triangles = geo["vertices_m"][geo["faces"]]
    normal = np.array([0., -1., 0.])
    settings = RefinementSettings()
    pad = _pad_geometry(triangles, np.array([0., -.02, 0.]), normal, settings, .06)
    assert pad["aperture_m"] == pytest.approx(.04)
    assert _pad_geometry(triangles, np.array([0., -.02, 0.]), normal, settings, .03) is None
    assert _pad_geometry(triangles, np.array([.019, -.02, 0.]), normal, settings, .06) is None


def test_supported_and_unsupported_and_torque_certificates():
    scene, frame, proposal = fixture()
    success = refine_proposal(scene, frame, proposal)
    assert success["feasible"] and success["rho"] > 0.1 and success["prior"]["feasible"]
    assert success["tested_geometries"] == 1
    p = {"anchors": proposal["anchors"][:1]}
    failure = refine_proposal(scene, frame, p)
    assert not failure["nominal_feasible"] and failure["rho"] is None
    maps = [np.zeros((1, 6)) for _ in range(2)]
    target = certify_at_posture(scene, frame, proposal, success["contacts"],
                                torque_gravity=[0], effort=[2], torque_maps=maps)
    assert target["feasible"] and target["rho"] == pytest.approx(success["rho"], rel=1e-6)
    impossible = certify_at_posture(scene, frame, proposal, success["contacts"],
                                    torque_gravity=[3], effort=[2], torque_maps=maps)
    assert not impossible["certificate"]


def test_external_support_and_profile_constraints():
    scene, frame, proposal = fixture()
    report = refine_proposal(scene, {**frame, "other_contacts": [{"other": "part:pedestal", "normal_force_N": 1}]}, proposal)
    assert report["nominal_feasible"] is None and report["tested_geometries"] == 0
    proposal["profile"] = [{"type": "gripper", "force_limit_n": .001, "friction": .8, "aperture_m": .06}] * 2
    assert not refine_proposal(scene, frame, proposal)["nominal_feasible"]
    for cap in proposal["profile"]:
        cap["aperture_m"] = .03
    assert refine_proposal(scene, frame, proposal)["status"] == "no_admissible_grasp_patch"


def test_point_compression_direction_and_zero_margin_are_distinguished():
    scene, frame, _ = fixture()
    # Put both centres over the single base contact and the lid COM on the hinge.
    frame["world_from_link"]["lid"][0, 3] = 0.
    bottom = {"anchors": [{"link": "base", "kind": "P", "point_index": 1}]}
    top = {"anchors": [{"link": "base", "kind": "P", "point_index": 2}]}
    held = refine_proposal(scene, frame, bottom)
    assert held["nominal_feasible"] and not held["feasible"] and held["rho"] < 1e-7
    assert not refine_proposal(scene, frame, top)["nominal_feasible"]


def learned_jaw(first, opposite):
    geo = box_geometry()
    geo["component_scale"] = 0.4
    geo["points_m"].extend([first, opposite])
    geo["normals"].extend([[0., -1., 0.], [0., 1., 0.]])
    jaw = dict(link="base", kind="G", point_index=3, opposite_point_index=4,
               position_local_m=first, normal_local=geo["normals"][3],
               opposite_position_local_m=opposite, opposite_normal_local=geo["normals"][4],
               model_contact=dict(point_index=3, position_part_m=first),
               opposite_model_contact=dict(point_index=4, position_part_m=opposite))
    return geo, jaw


def test_off_axis_learned_pair_keeps_both_exact_sites_inside_finite_pads():
    geo, jaw = learned_jaw([-.005, -.02, .001], [.005, .02, -.0014])
    settings = RefinementSettings()
    [site] = _anchor_options(geo, jaw, {}, settings)
    assert (site["point_index"], site["opposite_point_index"]) == (3, 4)
    np.testing.assert_array_equal(site["position_local_m"], jaw["position_local_m"])
    np.testing.assert_array_equal(site["opposite_pad_local_m"], jaw["opposite_position_local_m"])
    assert site["aperture_m"] == pytest.approx(.04)
    rotation = np.asarray(site["rotation_local"])
    for contact, center in zip([site["position_local_m"], site["opposite_pad_local_m"]], site["pad_centers_local_m"]):
        x, y, z = (np.subtract(contact, center) @ rotation).tolist()
        assert abs(y) < 1e-10
        assert 0 < np.hypot(x, z)
        assert abs(x) <= settings.pad_half_width_m and abs(z) <= settings.pad_half_height_m


def test_invalid_learned_pair_cannot_substitute_a_valid_nearby_point():
    geo, jaw = learned_jaw([-.017, -.02, 0.], [.008, .02, 0.])
    geo["points_m"].append([-.010, -.02, 0.])
    geo["normals"].append([0., -1., 0.])
    settings = RefinementSettings()
    pair_span = np.subtract(geo["points_m"][4], geo["points_m"][3])[0]
    assert pair_span > 2 * np.hypot(settings.pad_half_width_m, settings.pad_half_height_m)
    assert np.linalg.norm(np.subtract(geo["points_m"][5], geo["points_m"][3])) < settings.position_radius_m
    neighbor = dict(jaw, point_index=5, position_local_m=geo["points_m"][5],
                    model_contact=dict(point_index=5, position_part_m=geo["points_m"][5]))
    assert _anchor_options(geo, neighbor, {}, settings)
    assert _anchor_options(geo, jaw, {}, settings) == []


@pytest.mark.parametrize("source_feasible", [True, False])
def test_transfer_of_learned_pair_scales_both_coordinates_by_material_index(source_feasible):
    geo, jaw = learned_jaw([-.005, -.02, .001], [.005, .02, -.0014])
    scene = dict(links={name: dict(geo) for name in ("base", "lid")}, keyframes=[],
                 hinge=dict(origin_parent_m=[0., 0., 0.]),
                 registration_reference=dict(world_from_base=np.eye(4)))
    target = target_scene(scene, 1.5, [0.3, 0.2])
    source = dict(anchors=[jaw])
    result = dict(feasible=source_feasible, contacts=_anchor_options(geo, jaw, {}, RefinementSettings()))
    [moved] = transfer_proposal(source, result, target)["anchors"]
    for key, point, normal in (("point_index", "position_local_m", "normal_local"),
                               ("opposite_point_index", "opposite_position_local_m", "opposite_normal_local")):
        assert moved[key] == jaw[key]
        np.testing.assert_array_equal(moved[point], 1.5 * np.asarray(jaw[point]))
        np.testing.assert_array_equal(moved[normal], jaw[normal])
    assert moved["model_contact"] == jaw["model_contact"]
    assert moved["opposite_model_contact"] == jaw["opposite_model_contact"]
