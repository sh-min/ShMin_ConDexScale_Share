"""Synthetic coverage for the recorded assembly adapter, no learned checkpoint required."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from transfer_inputs import frames_for_segment, geometry


class AdapterTests(unittest.TestCase):
    def test_terminates_at_seat_without_welded_samples(self):
        frames = [
            dict(t_s=i, st_s=i, frame_i=i, poses=dict(top=[0, 0, 0, 0, 0, 0, 1], leg4=[0, 0, i, 0, 0, 0, 1]))
            for i in range(8)
        ]
        seg = dict(top_part="top", leg="leg4", seat_t_s=4.0, frames=frames)
        result = frames_for_segment(seg, dict(hold_s=0.5))
        self.assertEqual([f["frame_i"] for f in result], [0, 1, 2, 3, 4, 4])
        self.assertAlmostEqual(result[-1]["st"], 4.6)

    def test_native_surface_is_kept_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "meshes").mkdir()
            trimesh.creation.box().export(path / "meshes/top.obj")
            asset = geometry(dict(mesh_name="top", scale=0.3, anchors={}), path, path)
            with np.load(asset["full_cad"]) as mesh:
                np.testing.assert_allclose(np.ptp(mesh["vertices"], axis=0), [0.3] * 3)
            self.assertEqual(len(asset["pieces"]), 1)
