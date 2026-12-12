"""Render an off-origin fixture and inspect the two native camera images before any captions."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def check_native_views(tabletop_tool):
    import mujoco as mj
    import numpy as np
    from preview_video import PhysicsPreviewVideo

    # Distinct, nonzero world coordinates expose incorrect multi-axis camera assignments.
    support = ('<geom name="left_support_tip" type="sphere" size=".025" pos=".13 -.08 .471"/>'
               if tabletop_tool == "tip" else "")
    scene = f"""<mujoco><compiler fusestatic="false"/><worldbody>
    <body name="top" pos=".13 -.08 .5"><freejoint/><geom type="box" size=".14 .09 .004"/>
      <body name="socket" pos=".1 -.05 .014"><geom type="box" size=".014 .014 .012"/></body>
    </body>
    <body name="leg" pos=".26 -.13 .56"><freejoint/><geom type="box" size=".01 .01 .041"/></body>
    {support}
    </worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(scene)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "preview.mp4"
        with PhysicsPreviewVideo(path, top="top", leg="leg", socket="socket", fps=1,
                                 tabletop_tool=tabletop_tool) as video:
            camera_images = []
            render = video._view

            def read_pixels(data, camera):
                image = render(data, camera)
                camera_images.append(np.asarray(image).copy())
                return image

            with patch.object(video, "_view", side_effect=read_pixels):
                video.capture(model, data, 0.)
        assert len(camera_images) == 2, "Expected the overview and the socket close-up"
        for name, rgb in zip(("overview", "socket close-up"), camera_images):
            # The real panels must contain the coloured objects. Text overlays and legend
            # are composited later and cannot satisfy this check on a black render.
            coloured = np.ptp(rgb.astype(int), axis=2) > 20
            coverage = np.count_nonzero(coloured) / coloured.size
            assert coverage > .01, f"{name}: coloured geometry covers just {coverage:.3%} of the frame"
        if tabletop_tool == "tip":
            red, green, blue = camera_images[0].astype(int).transpose(2, 0, 1)
            lime = (green > red + 22) & (red > blue + 22)
            assert np.count_nonzero(lime) > 100, "The support sphere is hidden in the assembly view"


class PreviewVisibilityTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("ffmpeg"), "Needs Linux EGL and ffmpeg")
    def test_initial_objects_visible_in_both_camera_panels(self):
        # EGL must be selected before importing MuJoCo, independent of test discovery order.
        subprocess.run([sys.executable, "-B", __file__, "--check-native-views", "gripper"], check=True,
                       env={**os.environ, "MUJOCO_GL": "egl"}, timeout=30)

    def test_support_sphere_visible_under_tabletop(self):
        subprocess.run([sys.executable, "-B", __file__, "--check-native-views", "tip"], check=True,
                       env={**os.environ, "MUJOCO_GL": "egl"}, timeout=30)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check-native-views":
        check_native_views(sys.argv[2])
    else:
        unittest.main()
