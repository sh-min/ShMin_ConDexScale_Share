"""Frame and anatomical identity regressions for the two-link S2 input."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scene import _units


class SceneContactsTest(unittest.TestCase):
    def test_local_contacts_are_scaled_once_and_split_by_hand_anatomy_link(self):
        fields = "a b plx ply plz px py pz nx ny nz fn".split()
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        T[:3, 3] = [0.1, 0.2, 0.3]
        # UE world [10,-24,30] cm -> RH metres [0.1,0.24,0.3].
        coords = [10, 0, 0, 10, -24, 30, 0, -1, 0, 2.0]
        rows = [[p, f"hand:{h}:pinky_03", *coords] for p, h in (
            ("base", "left"), ("lid", "left"), ("base", "right"))]
        rows.append(["base", "part:pedestal", *coords])
        parts = {p: {"scale": 0.4} for p in ["base", "lid"]}
        units, other, residual = _units(rows, {p: T for p in parts}, parts, fields)
        self.assertEqual({(u["hand"], u["anatomy"], u["link"]) for u in units},
                         {("left", "little", "base"), ("left", "little", "lid"), ("right", "little", "base")})
        np.testing.assert_allclose(units[0]["points_m"], [[0.04, 0, 0]])
        np.testing.assert_allclose(units[0]["normals"], [[1, 0, 0]], atol=1e-14)
        self.assertEqual(other[0]["other"], "part:pedestal")
        self.assertLess(residual, 1e-12)
