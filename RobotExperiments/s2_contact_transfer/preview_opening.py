"""Render the prescribed S2 opening and the two grippers' IK tracking."""

import argparse
import json
import os
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

from contact_transfer.contracted import numerical_pose_ik
from replay import _compile, _contacts
from robot import PandaWorkcell


def opening_setup(run, arms, *, full=False):
    def read(name):
        return json.loads((run / f"{name}.json").read_text())

    scene_name = "target_scene" if (run / "target_scene.json").exists() else "scene"
    scene = read(scene_name)
    frames = scene["keyframes"] if full else scene["keyframes"][:2]
    first = frames[0]
    record, = read(first["name"])
    load_pass = [read(frame["name"])[0]["refinement"]["feasible"] for frame in frames]
    assignment = next(a for a in record["robot"]["assignments"] if a["feasible"] and a["arms"] == arms)
    reference = Path(os.environ["S2_REFERENCE"])
    workcell = PandaWorkcell(reference, scene)
    workcell.arms = {arm: workcell.arms[arm] for arm in arms}
    postures = assignment["postures"]
    sites = {arm: dict(kind="G", link=c["link"], friction=.8,
                       points=np.asarray([c["position_local_m"], c["opposite_pad_local_m"]]),
                       tool_centers=np.asarray(c["pad_centers_local_m"]))
             for arm, c in zip(arms, record["refinement"]["contacts"], strict=True)}
    model, _, _ = _compile(scene, first, workcell, reference, sites)
    return frames, load_pass, model, workcell, postures, sites


def render(run, arms, output, *, full=False, camera_distance=1.03):
    frames, load_pass, model, workcell, postures, sites = opening_setup(run, arms, full=full)
    first = frames[0]
    data = mj.MjData(model)
    geom_names = [model.geom(i).name for i in range(model.ngeom)]
    seeds, offsets, locked = {}, {}, {}
    for p in postures:
        arm, link, finger = p["arm"], p["link"], p["finger_joint_m"]
        locked[arm] = workcell._locked(arm, finger)
        seeds[arm] = np.asarray(p["q"])
        link_pose = workcell.registration @ first["world_from_link"][link]
        offsets[arm] = np.linalg.solve(link_pose, p["tcp_world"])

    poses = np.array([workcell.registration @ f["world_from_link"]["base"] for f in frames])
    stamps = np.arange(len(frames), dtype=float)
    rotation = Slerp(stamps, Rotation.from_matrix(poses[:, :3, :3]))
    angles = [frame["hinge_rad"] for frame in frames]
    for i in range(model.ngeom):
        name = model.geom(i).name
        if "finger_collision_" in name:
            model.geom_rgba[i] = [.08, .56, .97, 1] if name.startswith(arms[0] + "_") else [1, .36, .10, 1]
        elif name.startswith("s2_lid_"):
            model.geom_rgba[i] = [.79, .73, .54, 1.]
    width, height, fps = 1000, 670, 20
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.headlight.ambient[:] = [.57, .57, .57]
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = poses[0, :3, 3]
    camera.azimuth, camera.elevation, camera.distance = 145, -27, camera_distance
    output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output)]
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 21) if font_path.exists() else ImageFont.load_default()
    with mj.Renderer(model, height=height, width=width) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        steps = 30 if full else 39
        samples = np.linspace(0., stamps[-1], steps*(len(frames)-1)+1)
        for u in np.r_[np.zeros(14), samples, np.repeat(stamps[-1], 20)]:
            position = [np.interp(u, stamps, poses[:, axis, 3]) for axis in range(3)]
            angle = np.interp(u, stamps, angles)
            data.joint("s2_free").qpos[:] = np.r_[position, np.roll(rotation(u).as_quat(), 1)]
            data.joint("s2_hinge").qpos[:] = angle
            mj.mj_forward(model, data)
            failed = []
            for p in postures:
                arm, link = p["arm"], p["link"]
                body = data.body(f"s2_{link}")
                pose = np.eye(4)
                pose[:3, :3], pose[:3, 3] = body.xmat.reshape(3, 3), body.xpos
                try:
                    seeds[arm] = numerical_pose_ik(locked[arm], "tip", pose @ offsets[arm], seeds[arm])
                except RuntimeError:
                    failed.append(arm)
                q = [*seeds[arm], *([p["finger_joint_m"]] * 2)]
                for joint, value in zip(workcell.arms[arm]["model"].joint_names, q, strict=True):
                    data.joint(f"{arm}_{joint}").qpos[:] = value
            mj.mj_forward(model, data)
            _, _, collisions = _contacts(model, data, sites, geom_names, measure=False)
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, width, 104), fill="#101a26")
            draw.text((18, 11), "Prescribed opening preview | No force-driven motion", font=font, fill="white")
            status = f"Lid angle {np.degrees(angle):.1f} deg"
            if failed:
                status += "   IK lost: " + ", ".join(failed)
            if collisions:
                status += f"   Collision pairs: {len(collisions)}"
            draw.text((18, 45), status, font=font, fill="#e9bd7b")
            last_key = int(np.floor(u + 1e-10))
            if not load_pass[last_key]:
                draw.text((18, 74), "Static load check failed at the last keyframe", font=font, fill="#f1a09c")
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg could not save the preview")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--arms", nargs=2, default=["arm0", "arm2"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full", action="store_true", help="Render through the last recorded opening keyframe")
    parser.add_argument("--camera-distance", type=float, default=1.03,
                        help="Camera distance from the box in metres (default: 1.03)")
    args = parser.parse_args()
    if not np.isfinite(args.camera_distance) or args.camera_distance <= 0:
        parser.error("--camera-distance must be positive and finite")
    name = "opening_preview_full.mp4" if args.full else "opening_preview.mp4"
    render(args.run, args.arms, args.output or args.run / name, full=args.full,
           camera_distance=args.camera_distance)
