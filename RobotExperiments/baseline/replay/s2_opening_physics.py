"""Replay the two planned wrists with driven pad jaws around a freely hinged S2 lid."""

import hashlib
import json
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp



ASSETS = Path(__file__).resolve().parent / 'assets'
COLLISION_GEOMETRY = ASSETS / 'object_collision.json'
ROBOTIQ_MOUNT_ROTATION = Rotation.from_euler('z', -3 * np.pi / 4).as_matrix()
ROLES = ('right_base', 'left_lid')
MASSES = {'base': 1.0, 'lid': 0.1}  # S2 scenario README, component masses at demonstration scale
DT = 0.0005
SETTLE = 0.30
HOLD = 0.60
JAW_FORCE_N = 60.0
JAW_TARGET_M = 0.002
JAW_STIFFNESS_N_M = JAW_FORCE_N / JAW_TARGET_M
JAW_DAMPING_N_S_M = 20.0
WRIST_MASS_KG = 2.0
WRIST_INERTIA = np.array([0.020, 0.020, 0.020])
WRIST_STIFFNESS = (6500.,100.)
WRIST_DAMPING = (2 * np.sqrt(WRIST_MASS_KG * WRIST_STIFFNESS[0]),
                 2 * np.sqrt(WRIST_INERTIA[0] * WRIST_STIFFNESS[1]))
WRIST_FORCE_LIMIT_N = 150.
WRIST_TORQUE_LIMIT_NM = 20.
PASS_CRITERIA = {
    'final_hold_angle_min_deg': 80, 'final_hold_max_error_deg': 5,
    'base_max_translation_m': 0.010, 'base_max_rotation_deg': 5,
    'minimum_bilateral_contact_fraction_each_grip': .90,
    'description': 'Angle throughout last 0.20 s; base drift on entire trial; bilateral contact over opening and hold.',
}


def vec(a):
    return ' '.join(format(float(x), '.13g') for x in a)


def quat(r):
    return r.as_quat()[[3,0,1,2]]


def pose(p, r):
    return {'position_world_m': np.asarray(p).tolist(), 'orientation_world_xyzw': r.as_quat().tolist()}


def read_pose(d):
    return np.asarray(d['position_world_m']), Rotation.from_quat(d['orientation_world_xyzw'])


def native_pads(reach, roles=ROLES):
    result = {}
    meanings = {}
    # Fixed gripper FK from the original PandaReach._native_gripper.
    # Only primitive contact pads and moving-body inertias enter this step.
    xml = ET.parse(ASSETS / '2f85.xml')
    asset = xml.find('asset')
    for mesh in asset.findall('mesh'):
        asset.remove(mesh)
    for body in xml.findall('.//worldbody//body'):
        for geom in body.findall('geom'):
            if geom.get('mesh') is not None:
                body.remove(geom)
    model = mj.MjModel.from_xml_string(ET.tostring(xml.getroot(), encoding='unicode'))
    for role in roles:
        d = mj.MjData(model)
        d.qpos[:] = reach['arms'][role]['jaw_test']['selected_ik']['tool_profile']['native_joint_qpos_rad']
        mj.mj_forward(model,d)
        for side,other in [('left','right'),('right','left')]:
            for idx in (1,2):
                g = d.geom(f'{side}_pad{idx}')
                axis = g.xmat.reshape(3,3)[:,1]
                toward = d.geom(f'{other}_pad{idx}').xpos - g.xpos
                inward = ROBOTIQ_MOUNT_ROTATION @ (axis*np.sign(axis@toward))
                name = f'{role}_{side}_{idx}'
                result[name] = (ROBOTIQ_MOUNT_ROTATION@g.xpos,
                                Rotation.from_matrix(ROBOTIQ_MOUNT_ROTATION@g.xmat.reshape(3,3)),
                                model.geom_size[g.id].copy(), inward,
                                model.geom_friction[g.id].copy())
                meanings[name] = (role,side)
    return result, meanings


def scene(plan, reach, pads, disable_lid, fix_base, dt=DT, support=None, *, roles=ROLES,
          support_gripper=None, support_pad_contact=True):
    root = ET.Element('mujoco',model='S2 pad-driven opening')
    ET.SubElement(root,'compiler',angle='radian', inertiafromgeom='false')
    ET.SubElement(root,'option',timestep=str(dt),gravity='0 0 -9.81', integrator='implicitfast',
                  cone='elliptic',solver='Newton',iterations='100',tolerance='1e-10')
    ET.SubElement(root,'size',njmax='3000',nconmax='512')
    world=ET.SubElement(root,'worldbody')
    ET.SubElement(world,'geom',name='floor',type='plane',size='3 3 .02',contype='4',conaffinity='3')
    first=plan['samples'][0]
    bp,br=read_pose(first['part_poses']['base'])
    lp,lr=read_pose(first['part_poses']['lid'])
    base=ET.SubElement(world,'body',name='base',pos=vec(bp),quat=vec(quat(br)))
    if not fix_base:
        ET.SubElement(base,'freejoint',name='floating_base')
    lid=ET.SubElement(base,'body',name='lid',pos=vec(br.inv().apply(lp-bp)),quat=vec(quat(br.inv()*lr)))
    j=plan['hinge']
    hinge_origin=np.array(plan['hinge_origin_world_m']); hinge_axis=np.array(plan['hinge_axis_world'])
    ET.SubElement(lid,'joint',name='hinge',type='hinge',pos=vec(lr.inv().apply(hinge_origin-lp)),
                  axis=vec(lr.inv().apply(hinge_axis)),ref=str(first['hinge_angle_rad']),limited='true',
                  range=vec([j['lower_rad'],j['upper_rad']]),damping=str(j['damping']),frictionloss=str(j['friction']),
                  solreflimit='.004 1',solimplimit='.99 .999 .001')
    collision = json.loads(COLLISION_GEOMETRY.read_text())
    part_geometry = {}
    for part, body, bit in [('base', base, 1), ('lid', lid, 2)]:
        shape = collision[part]
        scale = reach['observation']['part_poses'][part]['component_scale']
        if shape['component_scale'] != scale or shape['mass_kg'] != MASSES[part]:
            raise ValueError(f"Frozen geometry scale or mass disagrees with the {part} input")
        part_geometry[part] = shape['summary']
        ET.SubElement(body, 'inertial', pos=vec(shape['summary']['center_of_mass_part_m']),
                      mass=str(shape['mass_kg']), fullinertia=vec(shape['fullinertia_kg_m2']))
        for i, box in enumerate(shape['boxes']):
            ET.SubElement(body, 'geom', name=f'{part}_piece_{i}', type='box',
                          size=vec(box['half_extents_m']), pos=vec(box['center_m']),
                          contype=str(bit), conaffinity='4', mass='0')
    motors=ET.SubElement(root,'actuator')
    for role in roles:
        pos,ori=read_pose(first['flange_poses'][role])
        palm=ET.SubElement(world,'body',name=role+'_flange',pos=vec(pos),quat=vec(quat(ori)))
        ET.SubElement(palm,'freejoint',name=role+'_wrist')
        ET.SubElement(palm,'inertial',mass=str(WRIST_MASS_KG),diaginertia=vec(WRIST_INERTIA),pos='0 0 0')
        for side in ('left','right'):
            side_id=f'{role}_{side}'
            center,_,_,inward,_=pads[side_id+'_1']
            jaw=ET.SubElement(palm,'body',name=side_id,pos=vec(center))
            ET.SubElement(jaw,'inertial',mass='.056',diaginertia='.000025 .000025 .000025',pos='0 0 0')
            ET.SubElement(jaw,'joint',name=side_id,type='slide',axis=vec(inward),
                          limited='true',range='-.004 .004',damping='6',solreflimit='.002 1',solimplimit='.99 .999 .0001')
            for idx in (1,2):
                name=side_id+'_'+str(idx);p,r,size,_,friction=pads[name]
                mask=1 if disable_lid and role=='left_lid' else 3
                contact_type=0
                if support_gripper is not None and support_pad_contact:
                    if role==support_gripper:
                        contact_type=8
                    else:
                        mask |= 8  # Other grippers may touch a pad of the pink gripper.
                elif role==support_gripper:
                    mask=0
                ET.SubElement(jaw,'geom',name=name,type='box',pos=vec(p-center),quat=vec(quat(r)),
                              size=vec(size),mass='0',priority='1',contype=str(contact_type),conaffinity=str(mask),
                              friction=vec(friction),condim='4',solimp='.95 .99 .001',solref='.004 1')
            ET.SubElement(motors,'motor',name=side_id,joint=side_id,gear='1',ctrllimited='true',
                          ctrlrange=vec([-JAW_FORCE_N,JAW_FORCE_N]),forcelimited='true',forcerange=vec([-JAW_FORCE_N,JAW_FORCE_N]))
    if support is not None:
        support.add_body(world)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')),part_geometry


def limited(x, max_norm):
    return x * min(1., max_norm/max(np.linalg.norm(x), 1e-12))


def run(plan, reach, pads, groups, disable_lid=False, fix_base=False, dt=DT, support=None, *,
        roles=ROLES, support_gripper=None, support_pad_contact=True):
    model,geom=scene(plan,reach,pads,disable_lid,fix_base,dt,support, roles=roles,
                     support_gripper=support_gripper, support_pad_contact=support_pad_contact)
    data=mj.MjData(model)
    samples=plan['samples'];times=np.array([s['t_s'] for s in samples]); duration=times[-1]
    n=int(np.ceil((SETTLE+duration+HOLD)/dt));sim_t=np.arange(n+1)*dt
    pt=np.clip(sim_t-SETTLE,0.,duration)
    cmds={}
    for role in roles:
        coords=[read_pose(s['flange_poses'][role]) for s in samples]
        pos=np.stack([p for p,_ in coords]); rotations=Rotation.from_quat([r.as_quat() for _,r in coords])
        xyz=np.array([np.interp(pt,times,c) for c in pos.T]).T
        orientation=Slerp(times,rotations)(pt).as_quat()[:,[3,0,1,2]]
        segment = np.clip(np.searchsorted(times, pt, side='right')-1, 0, len(times)-2)
        linear = (np.diff(pos,axis=0)/np.diff(times)[:,None])[segment]
        angular = ((rotations[:-1].inv()*rotations[1:]).as_rotvec()/np.diff(times)[:,None])[segment]
        velocity = np.column_stack((linear,angular))
        velocity[(sim_t < SETTLE) | (sim_t >= SETTLE+duration)] = 0
        joint=model.joint(role+'_wrist')
        cmds[role]=(int(joint.qposadr[0]),int(joint.dofadr[0]),np.column_stack((xyz,orientation)),velocity)
    jaws = [model.joint(f'{role}_{side}') for role in roles for side in ('left','right')]
    jaw_q = np.array([j.qposadr[0] for j in jaws])
    jaw_v = np.array([j.dofadr[0] for j in jaws])
    assert [model.actuator(i).name for i in range(model.nu)] == [j.name for j in jaws]
    wrist_stats = {role:np.zeros((n+1,4)) for role in roles}
    ng=len(pads)
    pad_centers=np.empty((n+1,ng,3));pad_velocities=np.empty_like(pad_centers);pad_normals=np.empty_like(pad_centers)
    wrist_gravity = np.array([0.,0.,(WRIST_MASS_KG+2*.056)*9.81])
    max_jaw_force = 0.
    mj.mj_forward(model,data)
    if support is not None:
        support.bind(model, n+1)
    base0,rot0=read_pose(samples[0]['part_poses']['base'])
    target=np.rad2deg(samples[-1]['hinge_angle_rad'])
    src_angle=np.rad2deg(samples[0]['hinge_angle_rad'])
    assert abs(np.rad2deg(data.joint('hinge').qpos[0])-src_angle)<1e-6
    ids=[model.body(name).id for name in ('base','lid')]
    padmap={model.geom(name).id:(name,groups[name][0],groups[name][1]) for name in pads}
    gids={k:model.geom(k).id for k in pads}
    intended_body={role:ids[1] if role=='left_lid' else ids[0] for role in roles}
    sides=[role+'_'+side for role in roles for side in ['left','right']]
    forces=np.zeros((n+1,len(sides)));angles=np.empty(n+1);base_dist=np.empty(n+1);base_rot=np.empty(n+1)
    frames=[]
    wrong=np.zeros(n+1)
    support_wrong=np.zeros(n+1)
    pad_pair_forces=np.zeros(n+1)
    lid0=read_pose(samples[0]['part_poses']['lid'])[1]
    initial_relative=rot0.inv()*lid0
    axis_part=rot0.inv().apply(plan['hinge_axis_world'])
    angle_independent_error_deg=0.
    for i in range(n+1):
        # Each tool acts through its wrist and fingers. Integrate the floating
        # box and passive hinge from the resulting contact forces.
        for role,(qaddr,vaddr,qpos,qvel) in cmds.items():
            wrist=data.qpos[qaddr:qaddr+7];vel=data.qvel[vaddr:vaddr+6]
            goal=qpos[i];goal_v=qvel[i]
            current_rot=Rotation.from_quat(wrist[[4,5,6,3]])
            desired_rot=Rotation.from_quat(goal[[4,5,6,3]])
            relative=current_rot.inv()*desired_rot
            error=goal[:3]-wrist[:3];error_rot=relative.as_rotvec()
            f=limited(WRIST_STIFFNESS[0]*error + WRIST_DAMPING[0]*(goal_v[:3]-vel[:3]) + wrist_gravity,WRIST_FORCE_LIMIT_N)
            tau=limited(WRIST_STIFFNESS[1]*error_rot + WRIST_DAMPING[1]*(relative.apply(goal_v[3:])-vel[3:]),WRIST_TORQUE_LIMIT_NM)
            data.qfrc_applied[vaddr:vaddr+6]=np.r_[f,tau]
            wrist_stats[role][i]=[np.linalg.norm(error),np.linalg.norm(error_rot),np.linalg.norm(f),np.linalg.norm(tau)]
        data.ctrl[:]=np.clip(JAW_STIFFNESS_N_M*(JAW_TARGET_M-data.qpos[jaw_q])-JAW_DAMPING_N_S_M*data.qvel[jaw_v],-JAW_FORCE_N,JAW_FORCE_N)
        max_jaw_force=max(max_jaw_force,np.max(np.abs(data.ctrl)))
        if support is not None:
            support.drive(data, i)
        mj.mj_forward(model,data)
        if support is not None:
            support.measure(model, data, i)
        for j,(name,gid) in enumerate(gids.items()):
            spatial=np.zeros(6)
            mj.mj_objectVelocity(model,data,mj.mjtObj.mjOBJ_GEOM,gid,spatial,0)
            pad_centers[i,j]=data.geom_xpos[gid]
            pad_velocities[i,j]=spatial[3:]
            pad_normals[i,j]=data.geom_xmat[gid].reshape(3,3)[:,1]
        angles[i]=np.rad2deg(data.joint('hinge').qpos[0])
        bp=data.xpos[ids[0]];br=Rotation.from_matrix(data.xmat[ids[0]].reshape(3,3))
        base_dist[i]=np.linalg.norm(bp-base0);base_rot[i]=np.rad2deg((rot0.inv()*br).magnitude())
        for c in range(data.ncon):
            contact=data.contact[c];g1,g2=contact.geom1,contact.geom2
            if g1 in padmap and g2 in padmap:
                f=np.zeros(6);mj.mj_contactForce(model,data,c,f)
                pad_pair_forces[i]+=max(0.,f[0])
                continue
            if g2 in padmap: g1,g2=g2,g1
            if g1 not in padmap: continue
            _,role,side=padmap[g1]
            f=np.zeros(6);mj.mj_contactForce(model,data,c,f)
            if model.geom_bodyid[g2]==intended_body[role]:
                forces[i,sides.index(role+'_'+side)]+=max(0.,f[0])
            else:
                wrong[i]+=max(0.,f[0])
                if role==support_gripper:
                    support_wrong[i]+=max(0.,f[0])
        if i%round(.02/dt)==0 or i==n:  # 50 Hz, including start and final endpoint
            lid_rot=Rotation.from_matrix(data.xmat[ids[1]].reshape(3,3))
            relative_change=br.inv()*lid_rot*initial_relative.inv()
            angle_from_poses=src_angle+np.rad2deg(relative_change.as_rotvec()@axis_part)
            angle_independent_error_deg=max(angle_independent_error_deg,abs(angle_from_poses-angles[i]))
            frames.append({'t_s':float(sim_t[i]), 'plan_t_s':float(pt[i]), 'angle_deg':float(angles[i]),
                           'part_poses':{name:pose(data.xpos[bid],Rotation.from_matrix(data.xmat[bid].reshape(3,3))) for name,bid in zip(('base','lid'),ids)},
                           'pad_poses':{name:pose(data.geom_xpos[gid],Rotation.from_matrix(data.geom_xmat[gid].reshape(3,3))) for name,gid in gids.items()},
                           'normal_forces_N': dict(zip(sides,forces[i].tolist()))})
            if support is not None:
                frames[-1].update(support.frame(data, i))
        if i<n: mj.mj_step(model,data)
    move=sim_t>=SETTLE;final=sim_t>=sim_t[-1]-.20;peak=float(np.max(angles))
    contact_fractions={r:float(np.mean(np.all(forces[move,2*j:2*j+2]>.1,axis=1))) for j,r in enumerate(roles)}
    checks={'final_angle':bool(np.min(angles[final]) >= PASS_CRITERIA['final_hold_angle_min_deg'] and np.max(abs(angles[final]-target))<=PASS_CRITERIA['final_hold_max_error_deg']),
            'base_support':bool(base_dist.max()<PASS_CRITERIA['base_max_translation_m'] and base_rot.max()<PASS_CRITERIA['base_max_rotation_deg']),
            'both_grips':bool(min(contact_fractions[r] for r in ROLES)>=PASS_CRITERIA['minimum_bilateral_contact_fraction_each_grip'])}
    # Semi-implicit Euler uses the advanced velocity to integrate position.
    # Compare the contact solver's tangent-plane velocity with independent
    # backward differences of the actual material pad centers in world.
    finite_velocity=np.diff(pad_centers,axis=0)/dt
    actual=pad_velocities[1:]
    normals=pad_normals[1:]
    def tangential(v):
        return v-normals*np.sum(v*normals,axis=-1,keepdims=True)
    tangential_errors=np.linalg.norm(tangential(actual-finite_velocity),axis=-1)
    tangent_ref=np.linalg.norm(tangential(finite_velocity),axis=-1)
    tracking={role:dict(max_position_error_mm=float(a[:,0].max()*1000),max_orientation_error_deg=float(np.rad2deg(a[:,1]).max()),
                        max_wrist_force_N=float(a[:,2].max()),max_wrist_torque_Nm=float(a[:,3].max())) for role,a in wrist_stats.items()}
    result = {'passed':all(checks.values()), 'checks':checks,
            'wrist_tracking':tracking, 'max_applied_jaw_force_N':float(max_jaw_force),
            'pad_velocity':{'peak_tangential_speed_m_s':float(tangent_ref.max()),
                            'rms_tangential_speed_m_s':float(np.sqrt(np.mean(tangent_ref**2))),
                            'max_tangential_velocity_error_m_s':float(tangential_errors.max()),
                            'rms_tangential_velocity_error_m_s':float(np.sqrt(np.mean(tangential_errors**2)))},'base_fixed':fix_base,'lid_pad_collision_enabled':not disable_lid,
            'start_angle_deg':float(angles[0]),'peak_angle_deg':peak,'end_angle_deg':float(angles[-1]),
            'final_hold_min_angle_deg':float(min(angles[final])), 'final_hold_max_abs_angle_error_deg':float(max(abs(angles[final]-target))),
            'max_base_displacement_mm':float(1000*base_dist.max()),'max_base_rotation_deg':float(base_rot.max()),
            'max_wrong_part_normal_force_N':float(wrong.max()),'bilateral_contact_fraction':contact_fractions,
            'normal_force_p95_N':dict(zip(sides,np.percentile(forces,95,axis=0).tolist())),
            'normal_force_max_N':dict(zip(sides,forces.max(axis=0).tolist())),
            'hinge_angle_from_link_poses_max_error_deg':float(angle_independent_error_deg),
            'max_base_displacement_time_s':float(sim_t[base_dist.argmax()]),
            'base_displacement_end_of_settle_mm':float(1000*base_dist[np.searchsorted(sim_t,SETTLE)]),
            'base_rotation_end_of_settle_deg':float(base_rot[np.searchsorted(sim_t,SETTLE)]),
            'angle_end_of_settle_deg':float(angles[np.searchsorted(sim_t,SETTLE)]),
            'base_displacement_final_mm':float(1000*base_dist[-1]), 'base_rotation_final_deg':float(base_rot[-1]),
            'physics_warning_counts':[int(w.number) for w in data.warning],'frames':frames}
    if support is not None:
        result['point_support'] = support.summary(sim_t, duration)
    if support_gripper is not None:
        result['support_pad_collision_enabled'] = support_pad_contact
        result['max_support_wrong_part_normal_force_N'] = float(support_wrong.max())
        result['max_inter_gripper_pad_normal_force_N'] = float(pad_pair_forces.max())
        result['canonical_two_gripper_passed'] = result['passed']
        if support_pad_contact:
            checks['support_grip'] = contact_fractions[support_gripper] >= PASS_CRITERIA['minimum_bilateral_contact_fraction_each_grip']
            result['passed'] = all(checks.values())
    return result,geom


def main(directory):
    plan_bytes=(directory/'opening_plan.json').read_bytes()
    plan_hash=hashlib.sha256(plan_bytes).hexdigest()
    plan=json.loads(plan_bytes)
    if len(plan['samples'])!=plan['summary']['num_ik_passed'] or len(plan['samples'])!=plan['summary']['num_collision_clear']:
        raise ValueError('Requires an accepted sampled trajectory')
    reach=json.loads((directory/'reach_two_grippers.json').read_text())
    pads,groups=native_pads(reach)
    main_trial,geom=run(plan,reach,pads,groups)
    control,_=run(plan,reach,pads,groups,disable_lid=True)
    trials={'contact':main_trial,'no_lid_contact':control}
    if not main_trial['passed']:
        fixture,_=run(plan,reach,pads,groups,fix_base=True)
        fixture_control,_=run(plan,reach,pads,groups,fix_base=True,disable_lid=True)
        trials.update(fixed_base_contact=fixture,fixed_base_no_lid_contact=fixture_control)
    refinement={}
    for name, options in [('contact', {}), ('no_lid_contact', {'disable_lid':True})]:
        refined,_=run(plan,reach,pads,groups,dt=DT/2,**options)
        refinement[name]={k:v for k,v in refined.items() if k!='frames'}
    velocity_ok=all(
        t['pad_velocity']['peak_tangential_speed_m_s']>.05
        and t['pad_velocity']['rms_tangential_velocity_error_m_s']<.001
        and t['pad_velocity']['max_tangential_velocity_error_m_s']<.005
        for t in [*trials.values(),*refinement.values()])
    tracking_ok=all(all(w['max_position_error_mm']<10 and w['max_orientation_error_deg']<5
                        for w in t['wrist_tracking'].values()) for t in [*trials.values(),*refinement.values()])
    controls_ok=all(t['normal_force_max_N']['left_lid_left']==0 and t['normal_force_max_N']['left_lid_right']==0
                    for k,t in trials.items() if 'no_lid_contact' in k)
    numerics_ok=all(not any(t['physics_warning_counts']) and t['hinge_angle_from_link_poses_max_error_deg']<1e-5
                    for t in [*trials.values(),*refinement.values()])
    timestep_ok=all(refinement[k]['checks']==trials[k]['checks'] and
                    abs(refinement[k]['end_angle_deg']-trials[k]['end_angle_deg'])<1 and
                    abs(refinement[k]['max_base_displacement_mm']-trials[k]['max_base_displacement_mm'])<2
                    for k in refinement)
    verified = all((velocity_ok,tracking_ok,controls_ok,numerics_ok,timestep_ok))
    if not verified and not reach.get('network_inference_executed'):
        raise ValueError(f'Physics validation failure: {velocity_ok=} {tracking_ok=} {controls_ok=} {numerics_ok=} {timestep_ok=}')
    report={'scope':'Contact-level simulation with finite-inertia force-controlled wrists and jaws, free box base and passive hinge in primary trial.',
            'method':'dynamic_cartesian_wrist_servo_v1',
            'plan_sha256':plan_hash,'opening_plan_sha256':plan_hash,
            'validation':{'passed':verified,
                'wrist_velocity_verified':velocity_ok,'wrist_tracking_verified':tracking_ok,
                'control_lid_pads_zero_force':controls_ok, 'relative_link_angle_verified_and_no_solver_warning':numerics_ok,
                'timestep_verified':timestep_ok,'half_timestep_s':DT/2,'half_timestep_trials':refinement,
                'velocity_test':'Native world pad-center velocity projected into actual pad plane vs backward difference of measured world pad positions each step; gate RMS <0.001 and max <0.005 m/s with demonstrated tangential motion >0.05 m/s.',
                'tracking_test':'Each independently simulated wrist stays within 10 mm and 5 deg of the prescribed Cartesian reference.',
            },
            'pass_criteria':PASS_CRITERIA,'dt_s':DT,'settle_s':SETTLE,'hold_s':HOLD,'gravity_m_s2':9.81,'component_masses_kg':MASSES,
            'inertia_source':'Uniform-density real component mesh rescaled to S2 README mass for each part.',
            'collision_geometry':'Axis-aligned solid cells from original scaled meshes; coordinates rounded to 0.1 mm, small bevels approximated. No arm links or non-pad hand collisions in dynamics.',
            'collision_geometry_details':geom,'pad_half_extents_m':{k:p[2].tolist() for k,p in pads.items()},
            'pad_friction_slide_twist_roll':{k:p[4].tolist() for k,p in pads.items()},
            'jaw_force_limit_N_each_side':JAW_FORCE_N,'jaw_slide_travel_m':[-.004,.004],
            'jaw_squeeze_travel_target_m_each_side':JAW_TARGET_M,'jaw_motor_stiffness_N_m':JAW_STIFFNESS_N_M,
            'jaw_motor_damping_Ns_m':JAW_DAMPING_N_S_M,'jaw_mass_kg':.056,
            'wrist_mass_kg':WRIST_MASS_KG,'wrist_inertia_kg_m2':WRIST_INERTIA.tolist(),
            'wrist_PD_stiffness_translation_rotation':WRIST_STIFFNESS,
            'wrist_PD_damping_translation_rotation':WRIST_DAMPING,
            'wrist_force_limit_N':WRIST_FORCE_LIMIT_N,'wrist_torque_limit_Nm':WRIST_TORQUE_LIMIT_NM,
            'hinge_limit_solref_s_damping':[.004,1], 'hinge_limit_solimp':[.99,.999,.001],
            'hinge':plan['hinge'],'hinge_axis_world_initial':plan['hinge_axis_world'],
            'hinge_origin_world_m_initial':plan['hinge_origin_world_m'],
            'command':'A Cartesian PD force/torque tracks each interpolated planned flange pose and velocity. All free joints, jaw slides and the hinge are forward-integrated with gravity and contact. Only four bounded finger forces and two bounded wrist wrenches are applied. The hinge receives no actuator, pose drive, weld or VR grasp assist.',
            'support':'Starts with established grasp, gravity, floor at z=0, no table support. Soft hinge limits. Wrist parameters are reduced-model assumptions. Articulated-arm motor torques, arm collisions, gripper transmission and hardware power limits are not modeled.',
            'trials':trials}
    dest=directory/'opening_physics.json'
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=dest.parent, delete=False) as out:
        json.dump(report,out,allow_nan=False,separators=(',',':'))
        out.write('\n')
        staging=Path(out.name)
    staging.replace(dest)
    for name,t in trials.items():
        print(name, t['checks'], 'final', round(t['end_angle_deg'],2), 'peak',round(t['peak_angle_deg'],2),
              'base',round(t['max_base_displacement_mm'],2),round(t['max_base_rotation_deg'],2),'contact',t['bilateral_contact_fraction'])
    print(dest)
