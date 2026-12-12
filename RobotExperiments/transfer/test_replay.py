"""No S2 experimental data are used here. Native asset integration is opt-in."""
import os
from pathlib import Path
import unittest

import numpy as np

from replay import _compile, _mass_and_boxes, _path, _Blocked, _CitoReference, _geometry_residuals, _contacts


def cuboid(mass, d):
    x, y, z = np.asarray(d) / 2
    vertices = np.array([[-x,-y,-z], [x,-y,-z], [x,y,-z], [-x,y,-z],
                         [-x,-y,z], [x,-y,z], [x,y,z], [-x,y,z]])
    faces = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
             [3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]]
    return {"vertices_m": vertices.tolist(), "faces": faces, "mass_kg": mass}


def fixture():
    base, lid = np.eye(4), np.eye(4)
    base[2, 3], lid[2, 3] = .55, .605
    frame = {"name": "open_start", "st": .8, "hinge_rad": .12,
             "world_from_link": {"base": base, "lid": lid}, "base_from_lid": np.linalg.solve(base, lid)}
    scene = {"keyframes": [frame], "gravity_world_m_s2": [0,0,-9.81],
             "registration_reference": {"phase": "open_start", "world_from_base": base},
             "links": {"base": cuboid(1., [.4,.3,.1]), "lid": cuboid(.1, [.4,.3,.01])},
             "hinge": {"axis_parent": [0,1,0], "origin_parent_m": [.2,0,.055],
                       "lower_rad": 0., "upper_rad": 1.5, "damping_Nm_s_rad": .05, "friction_Nm": .03}}
    return scene, frame


class NativeReplayTests(unittest.TestCase):
    def test_uniform_cuboid(self):
        box = cuboid(3., [.1,.2,.3])
        center, inertia, boxes, error = _mass_and_boxes(box)
        np.testing.assert_allclose(center, np.zeros(3), atol=1e-9)
        np.testing.assert_allclose(np.diag(inertia), np.array([.13,.10,.05]) *3/12)
        self.assertEqual(len(boxes), 1)
        self.assertLess(error, 1e-9)

    def test_missing_opening_phases_rejected(self):
        with self.assertRaisesRegex(_Blocked, "consecutive"):
            _path({}, [{"frame": "open_start"}, {"frame": "open_done"}], None)

    @unittest.skipUnless(os.environ.get("S2_REFERENCE"), "set S2_REFERENCE to test the pinned native model")
    def test_native_model_passthrough(self):
        import mujoco as mj
        from robot import PandaWorkcell
        scene, frame = fixture()
        root = Path(os.environ["S2_REFERENCE"])
        cell = PandaWorkcell(root, scene)
        sites = {"arm1": {"kind":"P","link":"base","friction":.7, "points":np.array([[0,0,0.]])},
                 "arm2": {"kind":"G","link":"lid","friction":.8, "points":np.array([[0,0,0.],[0,.01,0]])}}
        model, geometry, xml = _compile(scene, frame, cell, root, sites)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        self.assertEqual(model.nu, 25)
        self.assertEqual(model.nv, 25+7)
        self.assertEqual(model.joint("s2_free").type.item(), int(mj.mjtJoint.mjJNT_FREE))
        self.assertEqual(model.joint("s2_hinge").type.item(), int(mj.mjtJoint.mjJNT_HINGE))
        self.assertEqual(model.neq, 0)
        np.testing.assert_allclose(data.body("s2_base").xpos, np.array(cell.registration @ frame["world_from_link"]["base"])[:3,3])
        np.testing.assert_allclose(data.body("s2_lid").xpos, np.array(cell.registration @ frame["world_from_link"]["lid"])[:3,3])
        self.assertAlmostEqual(data.qpos[model.joint("s2_hinge").qposadr.item()], frame["hinge_rad"])
        self.assertEqual(geometry["lid"]["mass_kg"], .1)
        self.assertNotIn('joint="s2_hinge"', xml)
        self.assertTrue(all(np.isfinite(v) for v in _geometry_residuals(data, sites).values()))
        flags, normal, _ = _contacts(model, data, sites, [model.geom(i).name for i in range(model.ngeom)], measure=True)
        self.assertEqual(set(flags), set(sites))
        self.assertEqual(len(normal["arm2"]), 2)

        poses = np.stack([np.asarray(cell.registration) @ frame["world_from_link"]["base"]] * 2)
        path = (["open_start","opening"], np.array([0., .5]), np.zeros((2,25)), None, sites,
                [frame, frame], poses, None)
        seed = {arm:np.array(cell.arms[arm]["spec"]["q_seed"]) for arm in sites}
        seed["arm1"][1] += 1e-4  # reference seed lies within numerical tolerance of joint bound
        tr = {"accepted":True, "time_s":[0.,.5], "object_world_from_base":poses,
              "hinge_rad":[.12,.12],"arm_q":{arm:np.stack([v,v]) for arm,v in seed.items()},
              "arm_dq":{a:np.zeros((2,7)) for a in sites}, "arm_tau":{a:np.ones((1,7)) for a in sites}}
        cito = _CitoReference(tr, path, cell)
        self.assertEqual(len(cito.sample(.25)[0]), 25)
        self.assertTrue(np.all(cito.sample(.25)[2][cito.feed_torque] == 1.))
        with self.assertRaisesRegex(_Blocked, "did not accept"):
            _CitoReference({**tr, "accepted":False}, path, cell)


if __name__ == "__main__":
    unittest.main()
