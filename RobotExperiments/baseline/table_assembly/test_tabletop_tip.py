"""Check tabletop support geometry independently of any controller or network."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from robot import _pose
from tabletop_tip import START_CLEARANCE_M, plan_tabletop_tip


class TabletopTipTest(unittest.TestCase):
    def test_support_moves_with_table_and_avoids_socket_under_centre(self):
        q = Rotation.from_euler("y", 14, degrees=True).as_quat().tolist()
        top_initial = [0, 0, .5, *q]
        top_shifted = [.04, 0, .52, *q]
        top = trimesh.creation.box(extents=(.16, .12, .01))
        socket = trimesh.creation.box(extents=(.006, .006, .015))
        leg = trimesh.creation.box(extents=(.012, .012, .09))
        named_meshes = {"top": top, "socket": socket, "leg": leg}
        registration = np.eye(4)
        socket_initial = [0, 0, .486, *q]
        leg_initial = [0, .12, .53, 0, 0, 0, 1]
        segment = {"top_part": "top", "leg": "leg", "socket": "socket", "initial_seated_pairs": [],
                   "initial_poses": {"top": top_initial, "socket": socket_initial, "leg": leg_initial}}
        frames = [{"poses": {"top": pose, "leg": leg_initial}} for pose in (top_initial, top_shifted)]
        ep = {"parts": {name: {"mesh_name": name, "scale": 1., "mass_kg": .5 if name == "top" else .01}
                        for name in named_meshes}, "weld_on_seat": True}
        ep["parts"]["socket"]["glue_to"] = "top"

        def collision(path, _scale, _dir):
            model = named_meshes[path.stem]
            return model, [("mesh", model)], "convex_source"

        with patch("physics._collision", side_effect=collision), patch("physics._support_tip_radius", return_value=.01):
            targets, support = plan_tabletop_tip(ep, segment, frames, Path("."), None, registration)

        np.testing.assert_allclose(targets[1][:3, 3] - targets[0][:3, 3], [.04, 0, .02], atol=1e-12)
        local_tip = np.linalg.inv(_pose(top_initial)) @ targets[0]
        point = np.asarray(support["part_local_contact_m"])
        outward = np.asarray(support["part_local_outward_normal"])
        self.assertAlmostEqual(point[2], -.005)
        np.testing.assert_allclose(local_tip[:3, 3], point + (.01 + START_CLEARANCE_M) * outward, atol=1e-12)
        self.assertGreater(support["horizontal_contact_to_com_distance_m"], 0.)
        self.assertGreater(support["obstacle_surface_clearance_lower_bounds_m"]["socket"], 0.)


if __name__ == "__main__":
    unittest.main()
