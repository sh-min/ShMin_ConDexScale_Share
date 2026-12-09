"""Matched S2 opening with and without unilateral contact at the third Panda tip."""

import hashlib
import json
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import s2_opening_physics as opening


GRAVITY = 9.81
# Allow room for a transient reaction of twice the assembly's static weight.
# This bounds the wrist's translational drive in addition to its own gravity
# compensation. MuJoCo's impact reaction is measured independently.
SUPPORT_FORCE_LIMIT_N = 2 * sum(opening.MASSES.values()) * GRAVITY
CONTACT_THRESHOLD_N = 0.1
TIP_SLIDING_FRICTION = 1.0  # same Coulomb coefficient as the default object geometry


def load_report(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


class PointSupport:
    """A finite-inertia third wrist holding a physical URDF stem and sphere."""

    def __init__(self, plan, enabled):
        self.enabled = enabled
        self.position = np.array(plan['flange_position_world_m'])
        self.rotation = Rotation.from_quat(plan['flange_orientation_world_xyzw'])
        self.preload_m = float(plan['reference_contact_preload_m'])
        self.inward = self.rotation.apply([0., 0., 1.])
        self.goal = self.position + self.preload_m * self.inward
        self.urdf = ET.parse(opening.ASSETS / 'spherical_tip.urdf')
        self.radius = float(self.urdf.find(".//link[@name='tool']/collision/geometry/sphere").get('radius'))
        mount = self.urdf.find(".//joint[@name='tool_mount']/origin")
        self.center_offset = np.fromstring(mount.get('xyz'), sep=' ')
        self.center0 = self.position + self.rotation.apply(self.center_offset)
        if (not np.allclose(self.center0, plan['sphere_center_world_m'], atol=1e-7, rtol=0)
                or abs(self.radius - plan['sphere_radius_m']) > 1e-8
                or not np.allclose(self.inward, plan['inward_world'], atol=1e-6, rtol=0)):
            raise ValueError('Point support IK and physical tool geometry disagree')

    def add_body(self, world):
        wrist = ET.SubElement(world, 'body', name='point_wrist', pos=opening.vec(self.position),
                              quat=opening.vec(opening.quat(self.rotation)))
        ET.SubElement(wrist, 'freejoint', name='point_wrist_joint')
        ET.SubElement(wrist, 'inertial', mass=str(opening.WRIST_MASS_KG), pos='0 0 0',
                      diaginertia=opening.vec(opening.WRIST_INERTIA))
        self.total_mass = opening.WRIST_MASS_KG
        for name in ('extension', 'tool'):
            link = self.urdf.find(f".//link[@name='{name}']")
            joint = next(j for j in self.urdf.findall('joint') if j.find('child').get('link') == name)
            origin = joint.find('origin')
            body = ET.SubElement(wrist, 'body', name='point_' + name,
                                 pos='0 0 0' if origin is None else origin.get('xyz'))
            inertial = link.find('inertial')
            mass = inertial.find('mass').get('value')
            self.total_mass += float(mass)
            inertia = inertial.find('inertia')
            ET.SubElement(body, 'inertial', mass=mass, pos=inertial.find('origin').get('xyz'),
                          fullinertia=' '.join(inertia.get(k) for k in ('ixx','iyy','izz','ixy','ixz','iyz')))
            collision = link.find('collision')
            shape = collision.find('geometry')[0]
            size = [float(shape.get('radius'))]
            if shape.tag == 'cylinder':
                size.append(.5 * float(shape.get('length')))
            ET.SubElement(body, 'geom', name='point_' + shape.tag, type=shape.tag,
                          pos=collision.find('origin').get('xyz'), size=opening.vec(size),
                          priority='1', mass='0', contype='0', conaffinity='3' if self.enabled else '0',
                          condim='3', friction=f'{TIP_SLIDING_FRICTION} 0 0',
                          solimp='.95 .99 .001', solref='.004 1')
        self.gravity_comp = np.array([0., 0., self.total_mass * GRAVITY])

    def bind(self, model, count):
        self.q = int(model.joint('point_wrist_joint').qposadr[0])
        self.v = int(model.joint('point_wrist_joint').dofadr[0])
        self.wrist = model.body('point_wrist').id
        self.sphere = model.geom('point_sphere').id
        self.stem = model.geom('point_cylinder').id
        self.base = model.body('base').id
        self.normal = np.zeros(count)
        self.force_on_base = np.zeros((count, 3))
        self.unintended = np.zeros(count)
        self.drive_force = np.zeros((count, 3))
        self.tracking = np.zeros((count, 2))
        self.center = np.empty((count, 3))
        self.velocity = np.empty_like(self.center)
        self.max_frame_norm_error = 0.

    def drive(self, data, i):
        wrist = data.qpos[self.q:self.q+7]
        vel = data.qvel[self.v:self.v+6]
        current = Rotation.from_quat(wrist[[4, 5, 6, 3]])
        dp = self.goal - wrist[:3]
        dr = (current.inv() * self.rotation).as_rotvec()
        kx, kr = opening.WRIST_STIFFNESS
        dx, dtheta = opening.WRIST_DAMPING
        force = opening.limited(kx*dp - dx*vel[:3], SUPPORT_FORCE_LIMIT_N)
        torque = opening.limited(kr*dr - dtheta*vel[3:], opening.WRIST_TORQUE_LIMIT_NM)
        data.qfrc_applied[self.v:self.v+3] = force + self.gravity_comp
        data.qfrc_applied[self.v+3:self.v+6] = torque
        self.drive_force[i] = force
        self.tracking[i] = [np.linalg.norm(dp), np.linalg.norm(dr)]

    def measure(self, model, data, i):
        self.center[i] = data.geom_xpos[self.sphere]
        velocity = np.zeros(6)
        mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_GEOM, self.sphere, velocity, 0)
        self.velocity[i] = velocity[3:]
        for j in range(data.ncon):
            contact = data.contact[j]
            a, b = contact.geom1, contact.geom2
            if a not in (self.sphere, self.stem) and b not in (self.sphere, self.stem):
                continue
            wrench = np.zeros(6)
            mj.mj_contactForce(model, data, j, wrench)
            intended = ((a == self.sphere and model.geom_bodyid[b] == self.base)
                        or (b == self.sphere and model.geom_bodyid[a] == self.base))
            if intended:
                self.normal[i] += max(0., wrench[0])
                # Contact frame axes are rows; positive force acts on geom2.
                # Use the bulk view: the scalar contact.frame binding on
                # MuJoCo 2.3.7 can expose a zero-stride nine-element array.
                sign = 1 if a == self.sphere else -1
                frame = data.contact.frame[j].reshape(3, 3)
                world_force = frame.T @ wrench[:3]
                self.force_on_base[i] += sign * world_force
                self.max_frame_norm_error = max(self.max_frame_norm_error,
                                                abs(np.linalg.norm(world_force) - np.linalg.norm(wrench[:3])))
            else:
                self.unintended[i] += max(0., wrench[0])

    def frame(self, data, i):
        rotation = Rotation.from_matrix(data.xmat[self.wrist].reshape(3, 3))
        return {
            'support_pose': opening.pose(data.xpos[self.wrist], rotation),
            'support_center_world_m': self.center[i].tolist(),
            'support_normal_force_N': float(self.normal[i]),
            'support_force_on_base_world_N': self.force_on_base[i].tolist(),
            'support_contact': bool(self.normal[i] > CONTACT_THRESHOLD_N),
        }

    def summary(self, times, duration):
        end_of_motion = opening.SETTLE + duration
        phases = {'settle': times < opening.SETTLE,
                  'opening': (times >= opening.SETTLE) & (times < end_of_motion),
                  'hold': times >= end_of_motion,
                  'opening_and_hold': times >= opening.SETTLE}
        stats = {}
        for phase, mask in phases.items():
            normal = self.normal[mask]
            stats[phase] = {'contact_fraction': float(np.mean(normal > CONTACT_THRESHOLD_N)),
                            'normal_force_mean_N': float(np.mean(normal)),
                            'normal_force_p95_N': float(np.percentile(normal, 95)),
                            'normal_force_max_N': float(np.max(normal)),
                            'mean_force_on_base_world_N': self.force_on_base[mask].mean(axis=0).tolist()}
        speed_error = np.linalg.norm(np.diff(self.center, axis=0)/np.diff(times)[:,None] - self.velocity[1:], axis=1)
        return {
            'collision_enabled': self.enabled, 'phase': stats,
            'max_normal_force_unintended_contacts_N': float(self.unintended.max()),
            'max_drive_force_excluding_tool_gravity_N': float(np.linalg.norm(self.drive_force,axis=1).max()),
            'max_flange_target_position_error_mm': float(1000*self.tracking[:,0].max()),
            'max_flange_target_rotation_error_deg': float(np.rad2deg(self.tracking[:,1].max())),
            'sphere_velocity_error_rms_m_s': float(np.sqrt(np.mean(speed_error**2))),
            'sphere_velocity_error_max_m_s': float(speed_error.max()),
            'max_force_frame_transform_norm_error_N': float(self.max_frame_norm_error),
        }


def main(directory, *, raise_on_validation=True):
    plan, plan_hash = load_report(directory/'opening_plan.json')
    support_plan, support_hash = load_report(directory/'point_support_plan.json')
    baseline, baseline_hash = load_report(directory/'opening_physics.json')
    reach, reach_hash = load_report(directory/'reach_two_grippers.json')
    if (not support_plan['summary']['passed']
            or support_plan['source_two_gripper_plan_sha256'] != plan_hash
            or baseline['opening_plan_sha256'] != plan_hash):
        raise ValueError('Require verified three-arm geometry and a matched two-gripper reference')
    pads, groups = opening.native_pads(reach)
    position = support_plan['support']

    def trial(enabled, disable_lid=False, dt=opening.DT):
        support = PointSupport(position, enabled)
        result, _ = opening.run(plan, reach, pads, groups, disable_lid=disable_lid, dt=dt, support=support)
        return result

    trials = {'support_off': trial(False), 'support_on': trial(True),
              'support_on_no_lid_contact': trial(True, disable_lid=True)}
    refined = trial(True, dt=opening.DT/2)
    refined.pop('frames')
    reference = baseline['trials']['contact']
    off, on = trials['support_off'], trials['support_on']
    keys = ['end_angle_deg', 'peak_angle_deg', 'max_base_displacement_mm', 'max_base_rotation_deg',
            'base_displacement_final_mm', 'base_rotation_final_deg']
    differences = {key: abs(off[key] - reference[key]) for key in keys}
    physical_trials = [*trials.values(), refined]
    control = trials['support_on_no_lid_contact']
    checks = {
        'matched_reference_reproduced': off['checks'] == reference['checks'] and max(differences.values()) < .01,
        'disabled_support_zero_force': all(p['normal_force_max_N'] == 0 for p in off['point_support']['phase'].values()),
        'support_loaded': on['point_support']['phase']['opening']['normal_force_max_N'] > CONTACT_THRESHOLD_N,
        'support_force_frame_verified': all(t['point_support']['max_force_frame_transform_norm_error_N'] < 1e-7
                                            for t in physical_trials),
        'no_unintended_support_force': all(t['point_support']['max_normal_force_unintended_contacts_N'] < .1 for t in physical_trials),
        'control_lid_pads_zero_force': all(control['normal_force_max_N']['left_lid_'+side] == 0 for side in ('left','right')),
        'finite_and_no_warnings': all(not any(t['physics_warning_counts']) and np.isfinite(t['end_angle_deg'])
                                      and t['hinge_angle_from_link_poses_max_error_deg'] < 1e-5 for t in physical_trials),
        'velocity_consistency': all(t['pad_velocity']['max_tangential_velocity_error_m_s'] < .005
                                    and t['pad_velocity']['rms_tangential_velocity_error_m_s'] < .001
                                    and t['point_support']['sphere_velocity_error_max_m_s'] < .005
                                    and t['point_support']['sphere_velocity_error_rms_m_s'] < .001 for t in physical_trials),
        'half_step_consistency': (on['checks'] == refined['checks']
                                  and abs(refined['end_angle_deg'] - on['end_angle_deg']) < 1
                                  and abs(refined['max_base_rotation_deg'] - on['max_base_rotation_deg']) < 1
                                  and abs(refined['max_base_displacement_mm'] - on['max_base_displacement_mm']) < 2),
    }
    if not reach.get('network_inference_executed', False):
        checks['support_force_frame_verified'] &= on['point_support']['phase']['opening']['mean_force_on_base_world_N'][2] > 0
    report = {
        'scope': 'Matched contact-level dynamics at free wrists with finite mass, free box, passive hinge, real pad geometry and physical sphere/stem. Registered joint trajectories are checked by the separate kinematic plan. Full arm torque dynamics, hardware, acquisition of initial contact, and handoffs are outside this replay.',
        'opening_plan_sha256': plan_hash, 'point_support_plan_sha256': support_hash,
        'reference_physics_sha256': baseline_hash, 'reach_two_grippers_sha256': reach_hash,
        'support_model': {
            'geometry_source': 'replay/assets/spherical_tip.urdf', 'planning_role': position['physical_arm'],
            'sphere_radius_m': position['sphere_radius_m'], 'nominal_contact_world_m': position['contact_world_m'],
            'nominal_inward_world': position['inward_world'],
            'preload_displacement_along_inward_m': position['reference_contact_preload_m'],
            'nominal_preload_N_from_stiffness': position['reference_contact_preload_m'] * opening.WRIST_STIFFNESS[0],
            'preload_source': 'free_box_lid.json arm1 displacement along tool +Z, applied as the Cartesian target offset from nominal touch. Real reaction depends on motion and load.',
            'point_contact_model': 'Unilateral sphere/box frictional contact, 3 force components, zero contact torques. The stem can collide with either object. No sticking constraint or object force/weld.',
            'point_contact_sliding_friction': TIP_SLIDING_FRICTION, 'contact_report_threshold_N': CONTACT_THRESHOLD_N,
            'force_on_base_frame': 'World XYZ, including friction. The normal-force statistics sum only compressive components at sphere/base contacts.',
            'third_wrist_stiffness_translation_rotation': opening.WRIST_STIFFNESS,
            'third_wrist_damping_translation_rotation': opening.WRIST_DAMPING,
            'third_wrist_drive_limit_N_excluding_own_gravity': SUPPORT_FORCE_LIMIT_N,
            'third_wrist_torque_limit_Nm': opening.WRIST_TORQUE_LIMIT_NM,
            'force_limit_basis': "Twice the total box/lid static weight. Limit is on the servo drive, not on the transient solver contact reaction.",
            'gravity_compensation': 'Compensates only the third wrist and URDF tool weight.',
            'matched_change': 'support_off uses the same third wrist, inertias, tool, starting pose, controller and target as support_on, but disables tool/object collision.',
        },
        'dt_s': opening.DT, 'settle_s': opening.SETTLE, 'hold_s': opening.HOLD,
        'pass_criteria': opening.PASS_CRITERIA, 'trials': trials,
        'validation': {'passed': bool(all(checks.values())), 'checks': checks,
                       'absolute_differences_off_vs_existing_GG': differences,
                       'half_timestep_s': opening.DT/2, 'half_timestep_support_on': refined},
    }
    out = directory/'opening_point_support_physics.json'
    temp = out.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temp.replace(out)
    print(json.dumps({k: {key: t[key] for key in ('passed','end_angle_deg','max_base_displacement_mm','max_base_rotation_deg')}
                      for k,t in trials.items()}, indent=2))
    print('Validation', checks, flush=True)
    if raise_on_validation and not report['validation']['passed']:
        raise SystemExit('Report written, check the failed validation before using these results')
