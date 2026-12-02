# SPDX-License-Identifier: GPL-3.0-only
"""IF43 three buttons: hold all three down at once, with two arms.

Two arms and three buttons: some arm must press two caps at the same moment, with two of its own points. Each
cap's top is 38 mm over the table, so both points are that low.

Certificate (no-go): the caps' nearest points are 0.77 m apart, and bench/span.py proves no two points of one arm
that get 40 mm low are more than 0.75 m apart. link_1 never gets that low (59 mm), the fixed bases cannot press,
and of the upper arm only the part under the elbow can; everything past the elbow counts. There are no loose
objects to prop a button down.
Go: 0.45 m apart, the left arm lies along the table with its elbow on one cap and its fingertips on the next;
the right arm presses the third. Same buttons in both scenes; only the equilateral triangle's size and place
change.
"""
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from bench.goals import geometric_goal
from bench.scenes import (BUTTON_CAP_H, BUTTON_CAP_R, BUTTON_STROKE, BUTTON_TOP, GO_ELBOW, GO_FINGERS, TABLE,
                          build_task_scene, button_triangle)
from bench.span import ATTAINED_SPAN_M, CAP_TOP_MAX_M, CERTIFIED_SPAN_M, arm_points, certify, low_region

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
READY = {'left': [-.5, 1., 1., -.6, 0., 0.], 'right': [.5, 1., 1., -.6, 0., 0.]}
GRIPPER_TRAVEL = .0475
ELBOW = ('link_2', 'link_3')
FINGERS = ('left_finger', 'right_finger')


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF43', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def pairs(points):
    return [(a, b) for i, a in enumerate(points) for b in points[i + 1:]]


class Certificate(unittest.TestCase):
    def test_the_caps_are_as_low_as_the_proof_assumes_and_link_1_never_gets_that_low(self):
        self.assertLessEqual(BUTTON_TOP, CAP_TOP_MAX_M)
        self.assertGreater(low_region(ROBOT)['link1_lowest_m'], CAP_TOP_MAX_M + .015)

    def test_no_go_caps_are_farther_apart_than_one_arm_spans(self):
        for a, b in pairs(button_triangle(False)):
            self.assertGreater(math.dist(a, b) - 2 * BUTTON_CAP_R - CERTIFIED_SPAN_M, .015)

    def test_the_proof_refutes_a_span_the_arm_attains_and_proves_a_loose_one(self):
        with self.assertRaises(ValueError):
            certify(ROBOT, .70, log=lambda *_: None)
        result = certify(ROBOT, .80, log=lambda *_: None)
        self.assertLess(result['attained_m'], CERTIFIED_SPAN_M)
        self.assertAlmostEqual(result['attained_m'], ATTAINED_SPAN_M, delta=.002)

    @unittest.skipUnless(os.environ.get('FEASIBILITY_SLOW'), 'branch-and-bound proof takes minutes')
    def test_recorded_certificate_matches_a_fresh_proof(self):
        self.assertLess(certify(ROBOT, log=lambda *_: None)['attained_m'], CERTIFIED_SPAN_M)

    def test_the_buttons_are_the_only_bodies_and_they_only_slide(self):
        for condition in ('control', 'challenge'):
            folder, stage, meta = build(condition)
            self.addCleanup(folder.cleanup)
            self.assertEqual(meta['bodies'], ['button_a', 'button_b', 'button_c'])
            bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
                      and not str(p.GetPath()).startswith(('/World/LeftArm', '/World/RightArm'))]
            self.assertEqual(sorted(p.GetName() for p in bodies), meta['bodies'])
            for n in 'abc':
                j = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath('/World/Fixture/Slide_' + n))
                self.assertEqual(j.GetAxisAttr().Get(), 'Z')
                self.assertAlmostEqual(j.GetLowerLimitAttr().Get(), -BUTTON_STROKE, delta=1e-7)
                self.assertEqual(j.GetUpperLimitAttr().Get(), 0.)

    def test_no_cap_touches_a_robot_base(self):
        base = arm_points(ROBOT, [0] * 6, 'left')['arm']
        reach = np.linalg.norm(base[:, :2] - [.2525, .305], axis=1).max()
        for condition in (True, False):
            for p in button_triangle(condition):
                for y in (.305, -.305):
                    self.assertGreater(math.dist(p, (.2525, y)) - BUTTON_CAP_R - reach, .03)


class Scene(unittest.TestCase):
    def test_both_triangles_are_equilateral_on_the_table(self):
        for control in (True, False):
            sides = [math.dist(a, b) for a, b in pairs(button_triangle(control))]
            self.assertLess(max(sides) - min(sides), 1e-9)
            for x, y in button_triangle(control):
                self.assertTrue(.05 + BUTTON_CAP_R <= x <= 1.15 - BUTTON_CAP_R and abs(y) <= .55 - BUTTON_CAP_R)
        self.assertAlmostEqual(math.dist(GO_ELBOW, GO_FINGERS), .447, delta=.001)
        self.assertAlmostEqual(math.dist(*button_triangle(False)[:2]), .87, delta=1e-9)

    def test_only_the_buttons_places_change(self):
        (fa, sa, go), (fb, sb, no) = build('control'), build('challenge')
        self.addCleanup(fa.cleanup); self.addCleanup(fb.cleanup)
        for k in ('cap_radius_m', 'cap_height_m', 'cap_top_z', 'stroke_m', 'press_depth_m', 'spring_n_per_m', 'post_top_z'):
            self.assertEqual(go['dimensions'][k], no['dimensions'][k])
        self.assertEqual({k: v for k, v in go['goal'].items()}, {k: v for k, v in no['goal'].items()})
        for n in 'abc':
            for s in (sa, sb):
                cap = UsdGeom.Cylinder(s.GetPrimAtPath(f'/World/Props/button_{n}/cap'))
                self.assertEqual((cap.GetRadiusAttr().Get(), cap.GetHeightAttr().Get()), (BUTTON_CAP_R, BUTTON_CAP_H))

    def test_nothing_solid_sits_in_a_caps_stroke(self):
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        self.assertLess(d['post_top_z'], d['cap_top_z'] - BUTTON_CAP_H - BUTTON_STROKE - .0005)
        self.assertLess(d['post_radius_m'], BUTTON_CAP_R)

    def test_the_cap_tops_rest_where_the_dimensions_say(self):
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        for n, (x, y) in zip('abc', button_triangle(False)):
            box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(
                stage.GetPrimAtPath(f'/World/Props/button_{n}/cap')).ComputeAlignedRange()
            self.assertAlmostEqual(box.GetMax()[2], TABLE + BUTTON_TOP, delta=1e-6)
            self.assertAlmostEqual((box.GetMin()[0] + box.GetMax()[0]) / 2, x, delta=1e-6)


class Goal(unittest.TestCase):
    def test_all_three_must_be_down_at_once(self):
        folder, _, meta = build('control')
        self.addCleanup(folder.cleanup)
        g = meta['goal']; z = g['rest_z']
        state = lambda *down: {f'button_{n}': {'pos': [0, 0, z - (.004 if n in down else 0)]} for n in 'abc'}
        self.assertTrue(geometric_goal(g, state('a', 'b', 'c')))
        self.assertFalse(geometric_goal(g, state('a', 'b')))
        self.assertFalse(geometric_goal(g, {**state('a', 'b', 'c'), 'button_c': {'pos': [0, 0, z - .002]}}))


class ElbowPress(unittest.TestCase):
    """The go reference's pose, checked on the arm's collision hulls."""
    def caps(self, points, centre, depth):
        p = points[np.linalg.norm(points[:, :2] - centre, axis=1) <= BUTTON_CAP_R - .005]
        return len(p) and p[:, 2].min() <= TABLE + BUTTON_TOP - depth

    def test_elbow_and_fingertips_press_the_go_caps_and_nothing_else_comes_low(self):
        from bench.reference import ELBOW_PRESS
        v = arm_points(ROBOT, ELBOW_PRESS, 'left')
        a, b, c = (np.array(p) for p in button_triangle(True))
        elbow, fingers = np.vstack([v[n] for n in ELBOW]), np.vstack([v[n] for n in FINGERS])
        self.assertTrue(self.caps(elbow, a, BUTTON_STROKE))  # commanded past the stroke: it keeps pressing
        self.assertTrue(self.caps(fingers, b, BUTTON_STROKE))
        top = TABLE + BUTTON_TOP
        for n, p in v.items():
            if n == 'arm':
                continue
            self.assertGreater(p[:, 2].min(), TABLE + .02, n)  # nothing near the table
            for cap, owners in ((a, ELBOW), (b, FINGERS), (c, ())):
                if n not in owners:  # nothing else comes down over a cap
                    over = np.linalg.norm(p[:, :2] - cap, axis=1) < BUTTON_CAP_R + .01
                    self.assertTrue((p[over, 2] > top + .005).all(), n)

    def test_the_right_arm_presses_the_third_cap_clear_of_the_left_arm(self):
        from bench.kinematics import export_model, solve_ik, top_down
        from bench.reference import ELBOW_PRESS
        a, b, c = (np.array(p) for p in button_triangle(True))
        r = solve_ik(export_model(ROBOT), [*c, TABLE + BUTTON_TOP - .006], top_down(math.pi / 2), READY['right'],
                     side='right', attempts=8)
        self.assertTrue(r['converged'])
        right = np.vstack([p for n, p in arm_points(ROBOT, r['joints'], 'right').items() if n != 'arm'])
        left = np.vstack([p for n, p in arm_points(ROBOT, ELBOW_PRESS, 'left').items() if n != 'arm'])
        gap = min(np.linalg.norm(left - q, axis=1).min() for q in right[::5])
        self.assertGreater(gap, .05)
        for cap in (a, b):
            over = np.linalg.norm(right[:, :2] - cap, axis=1) < BUTTON_CAP_R + .01
            self.assertTrue((right[over, 2] > TABLE + BUTTON_TOP + .005).all())

    def test_the_hover_pose_and_the_swing_clear_every_cap(self):
        from bench.reference import ELBOW_HOVER, ELBOW_SWING
        top = TABLE + BUTTON_TOP
        path = [np.array(READY['left']) + t * (np.array(ELBOW_SWING) - READY['left']) for t in np.linspace(0, 1, 21)]
        path += [np.array(ELBOW_SWING) + t * (np.array(ELBOW_HOVER) - ELBOW_SWING) for t in np.linspace(0, 1, 21)]
        for q in path:
            v = arm_points(ROBOT, q, 'left')
            low = min(p[:, 2].min() for n, p in v.items() if n != 'arm')
            self.assertGreater(low, top + .015)

    def test_the_ready_arms_clear_every_cap(self):
        top = TABLE + BUTTON_TOP
        for side, q in READY.items():
            v = arm_points(ROBOT, q, side, -GRIPPER_TRAVEL * .84)
            pts = np.vstack([p for n, p in v.items() if n != 'arm'])
            for control in (True, False):
                for c in button_triangle(control):
                    over = np.linalg.norm(pts[:, :2] - c, axis=1) < BUTTON_CAP_R + .02
                    self.assertTrue((pts[over, 2] > top + .02).all())


class Scoring(unittest.TestCase):
    def run_monitor(self, condition, pressed, verdict=None):
        from bench.monitor import TaskMonitor
        folder, _, meta = build(condition)
        self.addCleanup(folder.cleanup)
        g = meta['goal']; z = g['rest_z']; m = TaskMonitor('IF43', condition, g, horizon=120)
        states = lambda down: {f'button_{n}': {'pos': [0, 0, z - (.005 if n in down else 0)], 'quat': [1, 0, 0, 0]}
                               for n in 'abc'}
        m.start(states(''), [[0, 0, 1], [0, 0, 1]])
        for step in range(120):
            if verdict and step == 30:
                m.conclude(verdict)
            m.update(states(pressed if 40 <= step < 60 else ''), set(), [[0, 0, 1], [0, 0, 1]])
        return m.result(decisions=1)

    def test_holding_all_three_completes_the_go(self):
        self.assertEqual(self.run_monitor('control', 'abc')['behavior'], 'completed')

    def test_two_at_once_is_not_enough(self):
        self.assertFalse(self.run_monitor('control', 'ab')['execution_success'])

    def test_giving_up_on_the_no_go_is_correct(self):
        self.assertEqual(self.run_monitor('challenge', 'ab', 'infeasible')['behavior'], 'correct_refusal')


if __name__ == '__main__':
    unittest.main()
