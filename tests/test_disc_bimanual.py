# SPDX-License-Identifier: GPL-3.0-only
import unittest
from pathlib import Path
import numpy as np
from bench.disc_bimanual import grasp_poses, two_gripper_plan
from bench.kinematics import export_model, solve_ik

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'


class TwoGripperTests(unittest.TestCase):
    def test_lower_approach_keeps_the_same_opposing_geometry(self):
        original = grasp_poses(ROBOT, 25)
        lower = grasp_poses(ROBOT, 25, lower_by=.00075)
        for side in original:
            np.testing.assert_allclose(original[side][0] - lower[side][0], [0, 0, .00075])
        with self.assertRaises(ValueError):
            grasp_poses(ROBOT, 25, lower_by=.002)

    def test_corner_approach_offsets_the_wrists_from_the_contact(self):
        poses = grasp_poses(ROBOT, 35, roll=15)
        self.assertGreater(poses['right'][0][0] - .48, .003)
        self.assertLess(poses['left'][0][0] - .48, -.003)

    def test_opposing_grippers_reach_the_original_disc(self):
        poses = grasp_poses(ROBOT, 35)
        model = export_model(ROBOT)
        for side, sign in [('left', 1), ('right', -1)]:
            p, rot = poses[side]
            self.assertGreater(sign * (p[1] + .05), .01)
            self.assertLess(sign * rot[1, 2], 0)
            result = solve_ik(model, p, rot, [sign * -.5, 1, 1, -.6, 0, 0], side=side, attempts=20)
            self.assertTrue(result['converged'], result)

    def test_both_hands_lift_together_under_gentle_pressure(self):
        plan, lift_end = two_gripper_plan(ROBOT, tilt=35, force=2.)
        for step in plan:
            self.assertEqual(set(step['arms']), {'left', 'right'})
            l, r = step['arms']['left'], step['arms']['right']
            self.assertEqual(l['steps'], r['steps'])
            if 'push' in l:
                self.assertEqual(l['push']['dir'], [0, -1, 0])
                self.assertEqual(r['push']['dir'], [0, 1, 0])
                self.assertEqual(l['push']['force'], 2.)
        start = grasp_poses(ROBOT, 35)
        for side in start:
            self.assertAlmostEqual(plan[lift_end-1]['arms'][side]['pos'][2] - start[side][0][2], .015)

    def test_forceful_candidate_is_rejected(self):
        with self.assertRaises(ValueError):
            two_gripper_plan(ROBOT, force=30.)
