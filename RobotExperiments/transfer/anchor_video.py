"""Render archived measured states of anchor_transfer.py, never a prescribed pose."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def render(folder, profile, result):
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont

    desk = 'final_pair' in result
    prefix='s1' if desk else 's2'
    model = mj.MjModel.from_xml_path(str(folder/f'{prefix}_replay_scene.xml'))
    with np.load(folder/f'{prefix}_replay_trace.npz') as trace:
        t, states = trace['time_s'], trace['qpos']
    if len(t)<2:
        print(folder, 'No integrated frame was recorded. See result.json.')
        return
    if states.shape!=(len(t),model.nq) or not np.all(np.diff(t)>0):
        raise ValueError('Missing or incompatible measured states')
    width,height,fps = 1280,720,30
    model.vis.global_.offwidth, model.vis.global_.offheight = width,height
    model.vis.headlight.ambient[:] = [.5,.5,.5]
    model.vis.headlight.diffuse[:] = [.75,.75,.75]
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name.startswith(('s2_base_','s1_top_')):
            model.geom_rgba[i] = [.19,.46,.65,1.]
        elif name.startswith(('s2_lid_','s1_leg')):
            model.geom_rgba[i] = [1.,.63,.18,1.]
        elif 'finger_collision' in name or 'hand_collision' in name:
            model.geom_rgba[i] = [.96,.32,.59,1.]
        elif 'tool_collision' in name:
            model.geom_rgba[i] = [.1,.73,.57,1.]
    d = mj.MjData(model)
    d.qpos[:] = states[0]
    mj.mj_forward(model,d)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = d.body('s1_top' if desk else 's2_base').xpos + [0.,0.,.12]
    cam.distance,cam.azimuth,cam.elevation = (1.3 if desk else .82),58.,-21.
    tmp = folder/'measured.partial.mp4'
    cmd = ['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264',
           '-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',23)
    indices = np.searchsorted(t,np.arange(0,t[-1]+1/fps,1/fps)).clip(max=len(t)-1)
    with mj.Renderer(model,height=height,width=width) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in indices:
            d.qpos[:] = states[i]
            mj.mj_forward(model,d)
            renderer.update_scene(d,camera=cam)
            image=Image.fromarray(renderer.render())
            draw=ImageDraw.Draw(image)
            label=(f'{folder.parents[2].name} / {folder.parents[1].name}' if desk
                   else f"S2 / {np.degrees(d.joint('s2_hinge').qpos.item()):.1f} deg")
            draw.rectangle((0,0,width,51),fill='#142c40')
            draw.text((20,10),f'{label}   /   {profile}   /   MuJoCo   /   {t[i]:.3f} s   /   '+result['status'],
                      font=font,fill='white')
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')
    tmp.replace(folder/'measured.mp4')
    print(folder/'measured.mp4')


def main(root):
    report = json.loads((root/'summary.json').read_text())
    if 'rows' in report:
        for row in report['rows']:
            if row['motion_executed']:
                main(root/row['folder'])
            else:
                print(row['folder'],row['status'],'- no measured motion')
        return
    for profile, trial in report['profiles'].items():
        if not trial['motion_executed']:
            print(profile,trial['status'],'- no rollout. See',root/profile/'contacts.html')
            continue
        path = root/profile/trial['physics_file']
        result = json.loads(path.read_text())
        if not result['motion_executed'] or result['object_actuated'] or not result['cito_trajectory_used']:
            raise ValueError('Expected an unactuated object and measured CITO rollout')
        render(path.parent,profile,result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    main(parser.parse_args().run)
