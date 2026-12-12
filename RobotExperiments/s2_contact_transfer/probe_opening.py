"""Try the first S2 opening interval with motor commands and a free object."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from contact_transfer.contracted import numerical_pose_ik
from preview_opening import opening_setup
from replay import _contacts
from run import write_json


def probe(run, output):
    arms = ["arm0", "arm2"]
    frames, static_pass, model, workcell, postures, sites = opening_setup(run, arms)
    data, guide = mj.MjData(model), mj.MjData(model)
    base = [workcell.registration @ f["world_from_link"]["base"] for f in frames]
    rotations = Slerp([0., 1.], Rotation.from_matrix([pose[:3, :3] for pose in base]))
    angles = np.array([f["hinge_rad"] for f in frames])
    qpos, dofs, motors, limits, q0, offsets, locked, seeds = [], [], [], [], [], [], [], []
    for p in postures:
        arm, link, finger = p["arm"], p["link"], p["finger_joint_m"]
        robot = workcell.arms[arm]["model"]
        q0.extend([*p["q"], finger, finger])
        limits.extend([*robot.effort[:7], 18., 18.])
        offsets.append(np.linalg.solve(workcell.registration @ frames[0]["world_from_link"][link], p["tcp_world"]))
        locked.append(workcell._locked(arm, finger))
        seeds.append(np.asarray(p["q"]))
        for name in robot.joint_names:
            joint = model.joint(f"{arm}_{name}")
            qpos.append(joint.qposadr.item())
            dofs.append(joint.dofadr.item())
            motors.append(model.actuator(f"{arm}_motor_{name}").id)
    data.qpos[qpos] = q0
    mj.mj_forward(model, data)

    # IK follows the recorded path in an independent guide state. Only actuators
    # receive commands in the physical state. Its free and hinge joints evolve.
    targets = []
    for u in np.linspace(0., 1., 31):
        xyz = (1-u)*base[0][:3, 3] + u*base[1][:3, 3]
        guide.joint("s2_free").qpos[:] = np.r_[xyz, np.roll(rotations(u).as_quat(), 1)]
        guide.joint("s2_hinge").qpos[:] = (1-u)*angles[0] + u*angles[1]
        mj.mj_forward(model, guide)
        target = []
        for i, p in enumerate(postures):
            body = guide.body("s2_" + p["link"])
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = body.xmat.reshape(3, 3), body.xpos
            seeds[i] = numerical_pose_ik(locked[i], "tip", pose @ offsets[i], seeds[i])
            finger = p["finger_joint_m"] - .003
            target.extend([*seeds[i], finger, finger])
        targets.append(target)
    targets = np.array(targets)
    settle = .35
    stamps = np.linspace(settle, settle + frames[1]["st"] - frames[0]["st"], len(targets))
    kp, kd = np.tile([400.]*7+[6000.]*2, 2), np.tile([30.]*7+[10.]*2, 2)
    geom_names = [model.geom(i).name for i in range(model.ngeom)]
    samples = []
    first_event = {}
    initial_z = float(data.body("s2_base").xpos[2])
    for step in range(int(np.ceil(stamps[-1] / model.opt.timestep))):
        target = np.array([np.interp(data.time, stamps, series) for series in targets.T])
        torque = data.qfrc_bias[dofs] + kp*(target - data.qpos[qpos]) - kd*data.qvel[dofs]
        data.ctrl[motors] = np.clip(torque, -np.array(limits), limits)
        mj.mj_step(model, data)
        mj.mj_forward(model, data)
        loaded, force, collisions = _contacts(model, data, sites, geom_names, measure=True)
        drop = initial_z - data.body("s2_base").xpos[2]
        t = float(data.time)
        for arm in arms:
            if loaded[arm]:
                first_event.setdefault(f"{arm}_both_pads_loaded_s", t)
        if drop >= .02:
            first_event.setdefault("box_dropped_20mm_s", t)
        if collisions:
            first_event.setdefault("unexpected_collision_s", t)
        if step % 10 == 0 or t >= stamps[-1]:
            samples.append(dict(t_s=t, box_drop_m=drop,
                                lid_deg=float(np.degrees(data.joint("s2_hinge").qpos.item())),
                                goal_deg=float(np.degrees(np.interp(t, stamps[[0,-1]], angles))),
                                both_pads_loaded=loaded, pad_normal_force_N=force, collisions=collisions))
    result = dict(controller="Gravity-compensated joint PD with effort limits", object_actuated=False,
                  simulated=True, settle_duration_s=settle, static_load_pass=static_pass,
                  first_events=first_event, final=samples[-1], trace=samples)
    if output.exists():
        raise FileExistsError(output)
    write_json(output, result)
    print(result["first_events"])
    print(result["final"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    probe(args.run, args.output or args.run / "free_opening_probe.json")
