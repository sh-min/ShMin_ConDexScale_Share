"""Record simulated desk parts and tool contacts using headless MuJoCo."""
from pathlib import Path
from itertools import product
import shutil
import subprocess
from tempfile import NamedTemporaryFile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Both panels use the native collision geometry and the same simulation instant.
VIEW_W, VIEW_H = 560, 376
WIDTH, HEIGHT = 2 * VIEW_W + 6, VIEW_H + 100
COLORS = {
    "top": (118, 166, 208), "leg": (255, 174, 83), "socket": (74, 221, 211),
    "pads": (255, 122, 173), "tip": (165, 244, 87), "attached": (134, 143, 153),
}


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _set_visual_vector(field, values):
    # MjvCamera.lookat and MjvGeom.rgba are contiguous fixed C arrays. MuJoCo
    # 2.3.7 can expose these two fields with a zero stride under NumPy 2.
    if field.strides == (0,):
        field = np.lib.stride_tricks.as_strided(field, shape=field.shape, strides=(field.itemsize,))
    field[:] = values


class PhysicsPreviewVideo:
    """Accept finite samples from one MuJoCo model; publish an MP4 only after the encoder closes."""

    def __init__(self, path, *, leg, socket, top, fps=24, peg_local=None, hole_local=None,
                 tabletop_tool="gripper", fixed_distance=None, elevation_offset=0.):
        self.path = Path(path)
        if not isinstance(fps, int) or not 1 <= fps <= 120:
            raise ValueError("fps must be an integer between 1 and 120")
        if (peg_local is None) != (hole_local is None):
            raise ValueError("Provide both part-local anchors or neither")
        if tabletop_tool not in {"gripper", "tip"}:
            raise ValueError("Tabletop tool must be gripper or tip")
        if fixed_distance is not None and (not np.isfinite(fixed_distance) or fixed_distance <= 0):
            raise ValueError("Fixed camera distance must be positive and finite")
        self.leg, self.socket, self.top = leg, socket, top
        self.tabletop_tool = tabletop_tool
        self.fixed_distance = fixed_distance
        self.elevation_offset = elevation_offset
        self.peg = None if peg_local is None else np.asarray(peg_local, dtype=float).reshape(3)
        self.hole = None if hole_local is None else np.asarray(hole_local, dtype=float).reshape(3)
        self.fps = fps
        self.renderer = self.encoder = self.temp = self.model = None
        self.last_t = None
        self.last_image = None
        self.font = _font(16)
        self.title_font = _font(20)

    def __enter__(self):
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not shutil.which("ffmpeg"):
            raise FileNotFoundError("ffmpeg is required for the MuJoCo preview video")
        return self

    def _open(self, model, data):
        self.model = model
        self.renderer = mj.Renderer(model, height=VIEW_H, width=VIEW_W)
        bodies = {k: model.body(v).id for k, v in
                  (("top", self.top), ("leg", self.leg), ("socket", self.socket))}
        self.bodies = bodies
        self.colors = []
        tip_geoms = []
        for i, body in enumerate(model.geom_bodyid):
            role = next((k for k, v in bodies.items() if v == body), "attached")
            name = model.geom(i).name or ""
            if name.endswith("_support_tip") and model.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE:
                role = "tip"
                tip_geoms.append(i)
            elif "_pad" in name:
                role = "pads"
            self.colors.append(np.array([*COLORS[role], 255], dtype=float) / 255)
        self.active_geoms = np.flatnonzero(np.isin(model.geom_bodyid, list(bodies.values())))
        if self.tabletop_tool == "tip":
            if len(tip_geoms) != 1:
                raise ValueError("Tip preview expects one simulated spherical tabletop support")
            self.active_geoms = np.r_[self.active_geoms, tip_geoms]
        self.leg_mask = model.geom_bodyid[self.active_geoms] == bodies["leg"]
        aabbs = model.geom_aabb[self.active_geoms]
        signs = np.array(list(product((-1., 1.), repeat=3)))
        self.local_corners = aabbs[:, None, :3] + signs * aabbs[:, None, 3:]
        self.initial_span = None
        self.overview, self.detail = mj.MjvCamera(), mj.MjvCamera()
        mj.mjv_defaultCamera(self.overview)
        mj.mjv_defaultCamera(self.detail)
        # Look towards the center from the side of the active socket.
        offset = data.xpos[bodies["socket"]] - data.xpos[bodies["top"]]
        azimuth = float(np.degrees(np.arctan2(-offset[1], -offset[0])))
        top_axes = data.xmat[bodies["top"]].reshape(3, 3)
        normal = top_axes[:, 2].copy()
        if normal @ (data.xpos[bodies["leg"]] - data.xpos[bodies["top"]]) < 0:
            normal *= -1
        radial = offset - (offset @ normal) * normal
        norm = np.linalg.norm(radial)
        radial = radial / norm if norm > 1e-8 else top_axes[:, 0]
        # A lower angle shows the underside support while the other panel
        # keeps its existing view of the insertion socket.
        angle = np.deg2rad(-8. if self.tabletop_tool == "tip" else 35.)
        view = np.cos(angle) * radial + np.sin(angle) * normal
        forward = -view
        heading = np.arctan2(forward[1], forward[0])
        right = np.array([np.sin(heading), -np.cos(heading), 0.])
        self.view_axes = np.stack((right, np.cross(right, forward), view))
        self.overview.azimuth = np.rad2deg(heading)
        self.overview.elevation = np.rad2deg(np.arcsin(np.clip(forward[2], -1., 1.)))
        self.half_fov_tan = np.tan(np.deg2rad(model.vis.global_.fovy / 2)) * np.array([VIEW_W / VIEW_H, 1.])
        self.detail.azimuth, self.detail.elevation = azimuth - 25, -32
        self.detail.distance = .145
        if self.fixed_distance is not None:
            center = (data.xpos[bodies["top"]] + data.xpos[bodies["leg"]]) / 2
            for camera in (self.overview, self.detail):
                _set_visual_vector(camera.lookat, center)
                camera.distance = self.fixed_distance
                camera.elevation = float(np.clip(camera.elevation + self.elevation_offset, -89., 89.))
        with NamedTemporaryFile(dir=self.path.parent, prefix=".video-", suffix=".mp4", delete=False) as out:
            self.temp = Path(out.name)
        self.encoder = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
            "-framerate", str(self.fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "2", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.temp),
        ], stdin=subprocess.PIPE)

    def _view(self, data, camera):
        self.renderer.update_scene(data, camera=camera)
        for g in self.renderer.scene.geoms[:self.renderer.scene.ngeom]:
            if g.objtype == mj.mjtObj.mjOBJ_GEOM and 0 <= g.objid < len(self.colors):
                _set_visual_vector(g.rgba, self.colors[g.objid])
                g.emission = .15
        return Image.fromarray(self.renderer.render())

    def capture(self, model, data, t_s):
        """Render each supplied sample once. The trial schedules cadence and its terminal frame."""
        if self.last_t is not None and t_s <= self.last_t:
            return
        if not np.isfinite(t_s) or not np.isfinite(data.xpos).all() or not np.isfinite(data.geom_xpos).all():
            return
        if self.model is None:
            self._open(model, data)
        if model is not self.model:
            raise ValueError("Each preview must contain samples from one MuJoCo trial")
        overview_title, detail_title = "Fixed assembly view", "Fixed side view"
        if self.fixed_distance is None:
            overview_title, detail_title = self._frame_overview(data), "Socket close-up"
        socket, leg = self.bodies["socket"], self.bodies["leg"]
        center = data.xpos[socket].copy()
        gap = ""
        if self.hole is not None:
            center += data.xmat[socket].reshape(3, 3) @ self.hole
            peg = data.xpos[leg] + data.xmat[leg].reshape(3, 3) @ self.peg
            gap = f"   |   PEG to HOLE  {1000 * np.linalg.norm(peg - center):.1f} mm"
        if self.fixed_distance is None:
            _set_visual_vector(self.detail.lookat, center)
        image = Image.new("RGB", (WIDTH, HEIGHT), (21, 28, 36))
        image.paste(self._view(data, self.overview), (0, 64))
        image.paste(self._view(data, self.detail), (VIEW_W + 6, 64))
        draw = ImageDraw.Draw(image)
        title = "Tip-supported insertion" if self.tabletop_tool == "tip" else "Diagnostic insertion"
        draw.text((14, 6), f"MuJoCo  |  {title}  |  {self.leg} into {self.socket}",
                  fill="white", font=self.title_font)
        draw.text((14, 37), overview_title, fill=(211, 219, 228), font=self.font)
        draw.text((VIEW_W + 20, 37), detail_title, fill=(211, 219, 228), font=self.font)
        y = HEIGHT - 28
        legend = [(14, "top", "tabletop"), (110, "leg", "active leg"),
                  (222, "socket", "socket"), (307, "pads", "gripper pads")]
        if self.tabletop_tool == "tip":
            legend.append((455, "tip", "support tip"))
        for x, role, label in legend:
            draw.ellipse((x, y + 4, x + 10, y + 14), fill=COLORS[role])
            draw.text((x + 16, y), label, fill="white", font=self.font)
        draw.text((VIEW_W + 20, y), f"Simulation  {t_s:.2f} s{gap}", fill="white", font=self.font)
        self.encoder.stdin.write(image.tobytes())
        self.last_t = float(t_s)
        self.last_image = image

    def _frame_overview(self, data):
        rotations = data.geom_xmat[self.active_geoms].reshape(-1, 3, 3)
        corners = self.local_corners @ rotations.transpose(0, 2, 1) + data.geom_xpos[self.active_geoms, None]
        span = float(np.ptp(corners.reshape(-1, 3), axis=0).max())
        if self.initial_span is None:
            self.initial_span = span
        title = "Assembly view"
        if span > 1.75 * self.initial_span:
            corners = corners[self.leg_mask]
            title = "Active leg close-up  |  parts separated"
        projected = corners.reshape(-1, 3) @ self.view_axes.T
        middle = (projected.min(axis=0) + projected.max(axis=0)) / 2
        _set_visual_vector(self.overview.lookat, middle @ self.view_axes)
        relative = projected - middle
        required = relative[:, 2:3] + 1.10 * np.abs(relative[:, :2]) / self.half_fov_tan
        self.overview.distance = max(.15, float(required.max()))
        return title

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.encoder is not None:
                try:
                    if exc_type is None and self.last_image is not None:
                        # A short diagnostic may stop after a single usable state.
                        draw = ImageDraw.Draw(self.last_image)
                        draw.rectangle((6, 70, 267, 100), fill=(21, 28, 36))
                        draw.text((14, 73), "Last sampled state (held)", fill="white", font=self.font)
                        still = self.last_image.tobytes()
                        for _ in range(self.fps):
                            self.encoder.stdin.write(still)
                finally:
                    try:
                        self.encoder.stdin.close()
                    finally:
                        code = self.encoder.wait()
                if exc_type is None:
                    if code:
                        raise RuntimeError(f"ffmpeg exited with code {code}")
                    self.temp.replace(self.path)
        finally:
            if self.temp is not None:
                self.temp.unlink(missing_ok=True)
            if self.renderer is not None:
                if hasattr(self.renderer, "close"):
                    self.renderer.close()
                else:
                    # MuJoCo 2.3.7 doesn't expose Renderer.close().
                    self.renderer._mjr_context.free()
                    self.renderer._gl_context.free()
