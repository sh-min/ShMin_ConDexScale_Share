"""Only synthetic CAD, scores and network outputs. No recorded experiment."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import anchor_transfer as at
from common import OPENING
from s2_roles import S2Roles
from anchor_view import export
from test_refine import fixture


def sample():
    scene, f, _ = fixture()
    scene.update(keyframes=[],source_to_target_scale=1.25)
    for i, name in enumerate(OPENING):
        scene['keyframes'].append(dict(f,name=name,units=[],st=i,hinge_rad=0.,base_from_lid=f['world_from_link']['lid']))
    report = dict(parts={})
    for part, geo in scene['links'].items():
        pts = [dict(point_index=i, position_part_m=p, normal_part=n, group_units=[unit])
               for i,(p,n,unit) in enumerate(zip(geo['points_m'],geo['normals'],['thumb','index','middle']))]
        row = dict(points=pts,rank=1,partition_id=2,partition_rank=1,joint_log_probability=-1.)
        report['parts'][part]=dict(candidates=[row],greedy=row)
    return scene,report


def test_roles_and_tip_from_same_prediction():
    scene, report = sample()
    gg = list(at.proposals(report,False))
    ggp = list(at.proposals(report,True))
    assert (len(gg),len(ggp))==(9,18)
    for row in ggp:
        g,l,p = row['anchors']
        assert [g['kind'],l['kind'],p['kind']]==['G','G','P']
        assert 'opposite_point_index' not in g
        assert p['link']==g['link']=='base' and p['point_index']!=g['point_index']
        assert p['model_contact']['beam_rank']==g['model_contact']['beam_rank']
    for pt in report['parts']['base']['candidates'][0]['points']:
        pt['point_index']=0
    assert not list(at.proposals(report,True))


def test_source_fallback_and_sequence_wide_margin(tmp_path):
    scene,report = sample()
    settings=at.RefinementSettings()
    src,dst = at.HoldSearch(scene,settings),at.HoldSearch(scene,settings)
    with patch.object(src,'evaluate',return_value=[]):
        audit,ranked,stats=at.geometry_search(report,False,src,dst,1,tmp_path)
    assert audit[0]['used_unrefined_source']
    assert stats['held_all_loads']==1
    assert ranked[0][1]['contacts'][0]['opposite_pad_local_m']==pytest.approx([0,.02,0])
    row=at.fixed_proposal(audit[0]['transferred'],ranked[0][1]['contacts'],0)
    assert row['anchors'][0]['model_contact']['point_index']==0
    export(tmp_path,scene,report,audit,ranked,dict(status='test',motion_executed=False,selected_target=None))
    assert '__CONTACTS__' not in (tmp_path/'contacts.html').read_text()


def test_held_positions_do_not_switch_to_the_per_frame_best():
    scene,report=sample()
    scene['links']['base']['points_m'].append([.006,-.02,0])
    scene['links']['base']['normals'].append([0,-1,0])
    search=at.HoldSearch(scene,at.RefinementSettings())
    def solver(task,transforms,joint,sites,*args):
        # First site wins at the first pose but fails later. Second works throughout.
        first = task is search.loads[0][0]
        margin = (1. if first else 0.) if sites[0]['point_index']==0 else .25
        return dict(rho=margin,certificate=True,status='Solved')
    with patch.object(at,'_solve_at_geometry',solver):
        row=next(at.proposals(report,False))
        best, other=search.evaluate(row)
        assert best['feasible'] and not other['feasible']
        assert best['contacts'][0]['point_index']==3
        assert best['contacts'][0]['displacement_m']==pytest.approx(.006)
        held=at.fixed_proposal(row,best['contacts'],0)
        assert held['anchors'][0]['model_contact']['point_index']==0
        assert held['anchors'][0]['point_index']==3


def test_no_cad_patch_never_starts_robot_or_invents_support(tmp_path):
    scene,report=sample()
    s=at.HoldSearch(scene,at.RefinementSettings(aperture_max_m=.01))
    args=SimpleNamespace(proposals=2,robot_budget=2,max_plans=1)
    with patch.object(at,'PandaWorkcell',return_value=SimpleNamespace(metadata={})), \
            patch.object(at,'replay_opening',side_effect=AssertionError):
        result=at.trial(report,scene,s,s,args,True,tmp_path,tmp_path)
    assert result['status']=='no_target_geometry'
    assert result['passed'] is None and not result['motion_executed']
    assert (tmp_path/'GGP/contacts.html').is_file()


def test_profile_path_and_artifacts(tmp_path):
    scene,report=sample()
    s=at.HoldSearch(scene,at.RefinementSettings())
    args=SimpleNamespace(proposals=1,robot_budget=2,max_plans=1)
    cell=SimpleNamespace(metadata={},check=lambda *a,**k: dict(status='ok',assignments=[],feasible=True))
    def replay(sc,records,workcell,output,reference,max_plans):
        assert len(records)==5
        first=records[0][0]['proposal']
        assert all(r[0]['proposal']['held_candidate']==0 for r in records)
        assert at.material_key(first['anchors'])==at.material_key(records[-1][0]['proposal']['anchors'])
        return dict(status='replay_failed',motion_executed=True,passed=False,selected='replay-001',
                    attempts=[dict(candidate=0,folder='replay-001',status='preflight_accepted')])
    with patch.object(at,'PandaWorkcell',return_value=cell),patch.object(at,'replay_opening',replay):
        result=at.trial(report,scene,s,s,args,False,tmp_path,tmp_path)
    assert result['selected_target']==0 and result['passed'] is False
    assert result['physics_file']=='replay-001/result.json'


def test_bottom_role_rejects_handle_bottom_and_side():
    scene, report = sample()
    # Give the box a lower floor than the downward-facing handle.
    scene['links']['base']['vertices_m'] = np.vstack([
        scene['links']['base']['vertices_m'],[.1, 0, -.04]])
    roles = S2Roles(scene)
    assert not list(at.proposals(report, True, roles))
    assert list(at.proposals(report, False, roles))
    pt = report['parts']['base']['candidates'][0]['points'][1]
    pt['position_part_m'] = [.1, 0, -.04]
    assert not roles.on_handle('base',pt['position_part_m'])
    rows = list(at.proposals(report,True,roles))
    assert rows and all(r['anchors'][2]['point_index']==1 for r in rows)
    assert all(r['bottom_support_required'] for r in rows)
    pt['normal_part'] = [1,0,0]
    assert not list(at.proposals(report, True, roles))


def test_both_complete_pad_faces_must_fit_handle():
    scene, report = sample()
    roles = S2Roles(scene)
    site = dict(kind='G', link='lid', position_local_m=[0.,-.02,0.], rotation_local=np.eye(3),
                pad_centers_local_m=[[0.,-.02,0.],[0.,.02,0.]])
    settings=at.RefinementSettings()
    assert roles.tool_fits(site,settings)
    site['pad_centers_local_m'][1][0]=.018
    assert not roles.tool_fits(site,settings)


def test_support_sign_in_both_geom_orders():
    from replay import vertical_support_N
    axes=np.eye(3)[[2,0,1]]
    assert vertical_support_N(axes,[5,0,0],True)==5
    assert vertical_support_N(-axes,[5,0,0],False)==5
    assert vertical_support_N(axes,[5,0,0],False)==-5
