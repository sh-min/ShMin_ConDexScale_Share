"""Frozen ConDex anchors -> bounded CAD search -> held S1 or S2 contacts with Panda arms.

No contact is inferred from a centre of mass. A G uses one learned anchor;
the opposing pad is derived on the same link. A P is another member of the
same supported-part triple, never an extra surface site invented by the planner.
"""
from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np

from anchor_view import export
from condex_proposals import _anchor, _represented_units, _triplet
from refine import RefinementSettings, _anchor_options, _load_model, _solve_at_geometry, refine_proposal
from robot import PandaWorkcell
from common import TOOLS, write_json
from sequence import replay_opening
from transfer import transfer_proposal


def proposals(report, with_tip, regions=None):
    """Collapse duplicate role locations, retaining their highest-scoring joint origin."""
    options = {}
    first_link, second_link = ('top','leg') if 'top' in report['parts'] else ('base','lid')
    for link in (first_link, second_link):
        rows = {}
        for item in sorted(report['parts'][link]['candidates'], key=lambda c: c['rank']):
            dots = _triplet(link, item)
            for first in dots:
                if (link == first_link and report.get('decode_policy','').endswith('third_slot_bottom')
                        and first['contact_slot']==2):
                    continue
                grip = dict(_anchor(first), kind='G')
                if regions and not regions.eligible(grip):
                    continue
                tips = [p for p in dots if p['point_index'] != first['point_index']
                        and (not report.get('decode_policy','').endswith('third_slot_bottom')
                             or p['contact_slot']==2)] if (
                    link == first_link and with_tip) else [None]
                for other in tips:
                    sites = [grip] + ([_anchor(other)] if other else [])
                    if regions and not all(regions.eligible(a) for a in sites):
                        continue
                    key = tuple(s['point_index'] for s in sites)
                    rows.setdefault(key, (item['joint_log_probability'], sites))
        options[link] = list(rows.values())
    pairs = product(options[first_link], options[second_link])
    for rank, ((bscore, base), (lscore, lid)) in enumerate(
            sorted(pairs, key=lambda pair: -(pair[0][0]+pair[1][0])), 1):
        anchors = [base[0], lid[0], *base[1:]]
        yield dict(proposal_source='original_condex_anchor_cad', network_observation_phase='approach' if first_link=='top' else 'open_start',
                   decode_policy=report.get('decode_policy','observed_group_masks'),
                   bottom_support_required=bool(regions and with_tip),
                   pair_rank=rank, pair_log_probability=bscore+lscore, anchors=anchors,
                   tool_roles=[first_link+'_gripper', second_link+'_gripper']+([first_link+'_tip'] if with_tip else []),
                   unit_groups=[[dict(hand=report['parts'][a['link']]['hand'],anatomy=name)
                                 for name in a['model_contact']['group_units']] if 'hand' in report['parts'][a['link']]
                                else _represented_units(a) for a in anchors],
                   profile=[TOOLS[a['kind']].copy() for a in anchors])


def material_key(contacts):
    return tuple((c['link'], c['kind'], c['point_index']) for c in contacts)


def coincident(sites):
    used = set()
    for site in sites:
        points = [site['position_local_m']]
        if site['kind'] == 'G':
            points.append(site['opposite_pad_local_m'])
        for p in points:
            key = (site['link'], *np.round(p, 6))
            if key in used:
                return True
            used.add(key)
    return False


class HoldSearch:
    """Maximise the minimum certified margin for one contact tuple held through all poses."""
    def __init__(self, scene, settings, *, regions=None):
        self.regions = regions
        self.scene, self.settings = scene, settings
        self.options, self.scores = {}, {}
        self.loads = []
        for f in scene['keyframes']:
            if any('pedestal' in c['other'] and c['normal_force_N'] > 0 for c in f.get('other_contacts', [])):
                raise ValueError('S2 held-opening model cannot assume free space during pedestal contact')
            self.loads.append(_load_model(scene, f, settings)[:3])

    def choices(self, proposal):
        choices = []
        for a, profile in zip(proposal['anchors'], proposal['profile'], strict=True):
            key = (a['link'], a['kind'], a['point_index'])
            if profile != TOOLS[a['kind']] or 'opposite_point_index' in a:
                raise ValueError('Expected one anchor with the shared Panda capability profile')
            if key not in self.options:
                sites = _anchor_options(self.scene['links'][a['link']], a, profile, self.settings)
                self.options[key] = [s for s in sites if not self.regions or self.regions.tool_fits(s, self.settings)]
            choices.append(self.options[key])
        return choices

    def evaluate(self, proposal):
        from contact_transfer.optimization import SolverUnavailableError
        results = []
        for sites in product(*self.choices(proposal)):
            key = material_key(sites)
            if coincident(sites):
                continue
            if key not in self.scores:
                margins, statuses = [], []
                for task, transforms, joint in self.loads:
                    try:
                        sol = _solve_at_geometry(task, transforms, joint, sites, proposal['profile'], self.settings)
                    except SolverUnavailableError:
                        raise
                    except RuntimeError as error:
                        statuses.append('solver_error: '+str(error))
                        margins.append(None)
                        continue
                    statuses.append(sol['status'])
                    margins.append(max(0., float(sol['rho'])) if sol['certificate'] else None)
                self.scores[key] = margins, statuses
            margins, statuses = self.scores[key]
            passes = [m is not None and m + 1e-8 >= self.settings.rho_min for m in margins]
            results.append(dict(contacts=list(sites), rho=margins, statuses=statuses, passes=passes,
                                feasible=all(passes), min_rho=min(margins) if None not in margins else None,
                                displacement_m=sum(c['displacement_m'] for c in sites)))
        return sorted(results, key=quality, reverse=True)


def quality(result):
    return (sum(result['passes']), result['min_rho'] if result['min_rho'] is not None else -1.,
            -result['displacement_m'])


def fixed_proposal(prior, sites, number):
    """Keep both the immutable prediction and the transferred prior for auditing."""
    anchors = []
    for a, site in zip(prior['anchors'], sites, strict=True):
        if (a['kind'], a['link'], a['point_index']) != (site['kind'], site['link'], site['prior_point_index']):
            raise ValueError('Refinement changed the role or lost its prior')
        anchors.append({**a, **{k: site[k] for k in ('point_index','position_local_m','normal_local')}})
    return dict(prior, anchors=anchors, held_candidate=number, transferred_priors=prior['anchors'])


def at_frame(proposal, frame):
    active = {(u['hand'], u['anatomy'], u['link']): i for i,u in enumerate(frame['units'])}
    groups = [[active[key] for u in group if (key := (u['hand'], u['anatomy'], a['link'])) in active]
              for a, group in zip(proposal['anchors'], proposal['unit_groups'], strict=True)]
    return dict(proposal, frame=frame['name'], groups=groups)


def geometry_search(report, with_tip, source, target, limit, output):
    """No early source gate. A source failure transfers the original prior without a certificate."""
    bank, audit, screened = {}, [], Counter()
    if source.regions:
        for link, part in report['parts'].items():
            dots = {p['point_index']:p for c in part['candidates'] for p in c['points']}
            screened[link+'_gripper_predictions'] = sum(
                source.regions.eligible(dict(kind='G',link=link,position_local_m=p['position_part_m'],
                                             normal_local=p['normal_part'])) for p in dots.values())
            if hasattr(source.regions,'on_handle'):
                screened[link+'_handle_predictions'] = screened[link+'_gripper_predictions']
            if link in ('base','top'):
                screened['bottom_predictions'] = sum(
                    source.regions.eligible(dict(kind='P',link=link,position_local_m=p['position_part_m'],
                                                 normal_local=p['normal_part'])) for p in dots.values())
    for proposal in proposals(report, with_tip, source.regions):
        if len(audit) >= limit:
            break
        screened['inspected'] += 1
        source_choices, target_choices = source.choices(proposal), target.choices(proposal)
        for anchor, options in zip(proposal['anchors'],target_choices):
            if not options:
                screened[anchor['link']+'_'+anchor['kind']+'_no_target_patch'] += 1
        if not all(source_choices) and not all(target_choices):
            screened['no_complete_CAD_patch_set_on_either_scale'] += 1
            continue
        local = source.evaluate(proposal)
        prior = local[0] if local else dict(feasible=False, status='no_distinct_source_geometry')
        transferred = transfer_proposal(proposal, prior, target.scene)
        trials = target.evaluate(transferred)
        row_id = len(audit)
        row = dict(id=row_id, proposal=proposal, source_best=prior, source_tested=len(local),
                   used_unrefined_source=not prior['feasible'], transferred=transferred,
                   target_tested=len(trials), target_best=trials[0] if trials else None)
        audit.append(row)
        for trial in trials:
            key = material_key(trial['contacts'])
            if key not in bank or quality(trial) > quality(bank[key][1]):
                bank[key] = row_id, trial
        if len(audit)%8 == 0:
            print(f'{output.name}: {len(audit)}/{limit} proposals, {len(bank)} target geometries', flush=True)
    write_json(output/'anchor_search.json', audit)
    ranked = sorted(bank.values(), key=lambda x: quality(x[1]), reverse=True)
    write_json(output/'target_search.json', [dict(proposal_id=i, **trial) for i,trial in ranked])
    stats = dict(screening=dict(screened), evaluated_proposals=len(audit),
                 source_certified=sum(not a['used_unrefined_source'] for a in audit),
                 unique_target_geometries=len(bank), held_all_loads=sum(t['feasible'] for _,t in ranked),
                 failures_by_pose={f['name']:dict(Counter(
                     t['statuses'][i] if t['rho'][i] is None else 'below_margin'
                     for _,t in ranked if not t['passes'][i])) for i,f in enumerate(target.scene['keyframes'])},
                 target_pass_by_pose={f['name']:sum(t['passes'][i] for _,t in ranked)
                                      for i,f in enumerate(target.scene['keyframes'])})
    return audit, ranked, stats


def trial(report, target_scene_data, search_source, search_target, args, with_tip, root, reference):
    out = root/('GGP' if with_tip else 'GG')
    out.mkdir()
    cell = PandaWorkcell(reference, target_scene_data, two_grippers=not with_tip)
    audit, ranked, stats = geometry_search(report, with_tip, search_source, search_target, args.proposals, out)
    summary = dict(profile=out.name, workcell=cell.metadata, **stats, status='checking_arms',
                   mask=report.get('decode_policy','observed_group_masks'),
                   motion_executed=False, passed=None)
    write_json(out/'summary.json', summary)
    frames = target_scene_data['keyframes']
    records = [[] for _ in frames]
    fixed = replace(search_target.settings, position_radius_m=0., options_per_anchor=1)
    checks = []
    for index,(row_id,trial) in enumerate(ranked):
        if not trial['feasible'] or len(checks) >= args.robot_budget:
            break
        if not len(checks)%4:
            print(f'{out.name}: testing initial arms {len(checks)+1}/{args.robot_budget}',flush=True)
        # Freeze the target material IDs for every subsequent IK and CITO call.
        held = fixed_proposal(audit[row_id]['transferred'], trial['contacts'], index)
        p = at_frame(held, frames[0])
        exact = refine_proposal(target_scene_data, frames[0], p, settings=fixed)
        if not exact['feasible']:
            raise ValueError('Frozen target material geometry failed re-certification')
        robot = cell.check(frames[0], p, exact, settings=fixed)
        checks.append(dict(target_index=index, status=robot['status'], assignments=robot['assignments']))
        if not robot['feasible']:
            continue
        records[0].append(dict(proposal=p, refinement=exact, robot=robot, target_index=index))
        for f, rows in zip(frames[1:], records[1:], strict=True):
            rows.append(dict(proposal=at_frame(held, f)))
    write_json(out/'initial_arms.json', checks)
    summary.update(initial_geometries_checked=len(checks), initial_robot_pass=len(records[0]),
                   status='checking_motion')
    write_json(out/'summary.json', summary)
    print(f'{out.name}: {stats["held_all_loads"]}/{len(ranked)} held load passes, '
          f'{len(records[0])}/{len(checks)} initial robot passes', flush=True)
    # A preliminary view remains available even if a long motion solve is interrupted.
    export(out, target_scene_data, report, audit, ranked, {**summary, 'selected_target':None})
    if not records[0]:
        status = ('no_predicted_bottom_tip' if with_tip and stats['screening'].get('bottom_predictions') == 0 else
                  'no_target_geometry' if not ranked else
                  'no_common_load_certificate' if not stats['held_all_loads'] else 'no_initial_arm_assignment')
        replay = dict(status=status, motion_executed=False, attempts=[])
    else:
        replay = replay_opening(target_scene_data, records, cell, out, reference, max_plans=args.max_plans)
    for attempt in replay['attempts']:
        attempt['target_index'] = records[0][attempt['candidate']]['target_index']
    chosen = next((a['target_index'] for a in replay['attempts']
                   if 'selected' in replay and a.get('folder') == replay['selected']), None)
    summary.update(status=replay['status'], motion_executed=replay['motion_executed'],
                   passed=replay.get('passed') if replay['motion_executed'] else None,
                   selected_target=chosen, replay=replay)
    if replay['motion_executed']:
        summary['physics_file'] = replay['selected']+'/result.json'
    summary['attempt_status_counts'] = dict(Counter(a['status'] for a in replay['attempts']))
    write_json(out/'summary.json', summary)
    export(out, target_scene_data, report, audit, ranked, summary)
    print(out.name, summary['status'], 'physical pass:', summary['passed'], flush=True)
    return summary
