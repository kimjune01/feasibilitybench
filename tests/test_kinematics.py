# SPDX-License-Identifier: GPL-3.0-only
import unittest
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from bench.kinematics import export_model, forward, solve_ik

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'


class KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = export_model(ROBOT)

    def test_zero_joint_link_pose_matches_authored_usd(self):
        stage = Usd.Stage.Open(str(ROBOT))
        path = str(stage.GetDefaultPrim().GetPath()) + '/arm/link_6'
        expected = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)).T
        actual = forward(self.model, np.zeros(6), base=[0, 0, 0], tcp=False)
        np.testing.assert_allclose(actual, expected, atol=2e-6)

    def test_ik_recovers_reachable_pose_without_access_to_scene(self):
        q = np.array([.35, 1.4, 1.25, -.9, .2, -.3])
        target = forward(self.model, q, side='right')
        result = solve_ik(self.model, target[:3, 3], target[:3, :3], q + .1, side='right')
        actual = forward(self.model, result['joints'], side='right')
        self.assertTrue(result['converged'])
        np.testing.assert_allclose(actual, target, atol=.002)

    def test_out_of_reach_target_is_not_reported_solved(self):
        result = solve_ik(self.model, [2., 0., .9], np.diag([1., -1., -1.]),
                          [.5, 1., 1., -.6, 0., 0.], side='right', attempts=1)
        self.assertFalse(result['converged'])

    def test_outer_bound_covers_all_robot_links_including_fingers_and_cameras(self):
        self.assertGreater(self.model['reach_upper_bound_m'], .8)
        self.assertLess(self.model['reach_upper_bound_m'], 1.15)
        self.assertIn('camera_d405', self.model['link_bounds_m'])
        self.assertIn('right_finger', self.model['link_bounds_m'])


if __name__ == '__main__': unittest.main()
