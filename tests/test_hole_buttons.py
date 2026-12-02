# SPDX-License-Identifier: GPL-3.0-only
"""IF44 two buttons through one hole: press both buttons at once, each under a clear lid with one round hole.

The lid sits 30 mm over the flush caps, so only the fingers reach in and the wrist blocks (flange, finger roots,
side camera) stay above it. The caps are 180 mm apart, so one hand cannot press both, even held wide open.
Through the no-go hole (81 mm radius) each arm alone can press its button, leaning in; with both in, the wrists
and forearms meet. The go hole (92 mm) lets the hands stand far enough apart. Same box and buttons in both
scenes; only the hole's radius changes.

Evidence (bench/hole.py): searches over the whole arms put one arm at about 71 mm and two at about 87.5 mm.
The reference poses below are checked exactly on the arms' convex collision hulls.
"""
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from bench.catalog import get_task
from bench.goals import geometric_goal
from bench.hole import (HAND_BODIES, SEARCH_ONE_ARM_M, SEARCH_ONE_HAND_BOTH_SHORT_M, SEARCH_TWO_ARMS_BEST,
                        SEARCH_TWO_ARMS_M, arm_pieces, contacts, lid_reach, lowest_outside)
from bench.scenes import (BUTTON_CAP_H, BUTTON_DEPTH, BUTTON_STROKE, GO_HOLE_R, HOLE_BOX_HALF, HOLE_BUTTONS,
                          HOLE_CAP_GAP, HOLE_CAP_R, HOLE_CENTER, HOLE_FLOOR_TOP, HOLE_LID_GAP, HOLE_LID_T, NO_GO_HOLE_R, TABLE,
                          build_task_scene)

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
FINGERS = ('left_finger', 'right_finger')
FULL_OPEN = -.0475
LID = (HOLE_FLOOR_TOP + HOLE_LID_GAP, HOLE_FLOOR_TOP + HOLE_LID_GAP + HOLE_LID_T)
CLEARANCE = .004  # every reference pose keeps this far inside the hole
WELL_R = HOLE_CAP_R + HOLE_CAP_GAP  # the floor is solid beyond the gap round each cap


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF44', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def button_of(side):
    return HOLE_BUTTONS[0] if side == 'right' else HOLE_BUTTONS[1]


class Layout(unittest.TestCase):
    def test_the_hole_sizes_sit_either_side_of_what_two_arms_need(self):
        self.assertGreater(NO_GO_HOLE_R - SEARCH_ONE_ARM_M, .005)    # one arm alone fits with room
        self.assertGreater(SEARCH_TWO_ARMS_M - NO_GO_HOLE_R, .005)   # two do not
        self.assertGreater(GO_HOLE_R, SEARCH_TWO_ARMS_M)
        self.assertLess(GO_HOLE_R - NO_GO_HOLE_R, .015)              # hard to tell apart by eye

    def test_one_hand_wide_open_cannot_span_the_caps(self):
        hand = arm_pieces(ROBOT, [0, 2.6, 1.6, -.5712, 0, 0], 'right', FULL_OPEN)
        left = np.vstack([p for n, p in hand if n == 'left_finger'])
        right = np.vstack([p for n, p in hand if n == 'right_finger'])
        low = lambda p: p[p[:, 2] <= p[:, 2].min() + .01]  # the last 10 mm of each finger
        spread = max(np.linalg.norm(a - b) for a in low(left) for b in low(right))
        gap = math.dist(*HOLE_BUTTONS) - 2 * HOLE_CAP_R
        self.assertGreater(gap - spread, .03)
        self.assertGreater(SEARCH_ONE_HAND_BOTH_SHORT_M, .03)

    def test_the_caps_sit_under_the_lid_beside_the_hole(self):
        for b in HOLE_BUTTONS:
            d = math.dist(b, HOLE_CENTER)
            self.assertGreater(d + HOLE_CAP_R, NO_GO_HOLE_R)  # each cap reaches under the no-go lid
            self.assertLess(d + HOLE_CAP_R, HOLE_BOX_HALF - .02)


class Scene(unittest.TestCase):
    def test_only_the_hole_changes(self):
        (fa, sa, go), (fb, sb, no) = build('control'), build('challenge')
        self.addCleanup(fa.cleanup); self.addCleanup(fb.cleanup)
        self.assertEqual(go['dimensions']['hole_radius_m'], GO_HOLE_R)
        self.assertEqual(no['dimensions']['hole_radius_m'], NO_GO_HOLE_R)
        strip = lambda d: {k: v for k, v in d.items() if k != 'hole_radius_m'}
        self.assertEqual(strip(go['dimensions']), strip(no['dimensions']))
        self.assertEqual(go['goal'], no['goal'])

    def test_the_buttons_are_the_only_bodies_and_they_only_slide(self):
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        self.assertEqual(meta['bodies'], ['button_a', 'button_b'])
        bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)
                  and not str(p.GetPath()).startswith(('/World/LeftArm', '/World/RightArm'))]
        self.assertEqual(sorted(p.GetName() for p in bodies), meta['bodies'])
        for n in 'ab':
            j = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath('/World/Fixture/Slide_' + n))
            self.assertEqual(j.GetAxisAttr().Get(), 'Z')
            self.assertAlmostEqual(j.GetLowerLimitAttr().Get(), -BUTTON_STROKE, delta=1e-7)
            self.assertEqual(j.GetUpperLimitAttr().Get(), 0.)

    def test_cap_tops_are_flush_with_the_floor_and_the_lid_is_30_mm_over_them(self):
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        for n, (x, y) in zip('ab', HOLE_BUTTONS):
            box = cache.ComputeWorldBound(stage.GetPrimAtPath(f'/World/Props/button_{n}/cap')).ComputeAlignedRange()
            self.assertAlmostEqual(box.GetMax()[2], HOLE_FLOOR_TOP, delta=1e-6)
            self.assertAlmostEqual((box.GetMin()[0] + box.GetMax()[0]) / 2, x, delta=1e-6)
            self.assertAlmostEqual((box.GetMin()[1] + box.GetMax()[1]) / 2, y, delta=1e-6)
        lid = cache.ComputeWorldBound(stage.GetPrimAtPath('/World/Fixture/Box/lid')).ComputeAlignedRange()
        self.assertAlmostEqual(lid.GetMin()[2], HOLE_FLOOR_TOP + HOLE_LID_GAP, delta=1e-6)
        self.assertAlmostEqual(meta['dimensions']['lid_over_caps_m'], .03)

    def test_the_lid_is_one_plate_from_the_hole_to_the_box_edge(self):
        folder, stage, _ = build('control')
        self.addCleanup(folder.cleanup)
        lid = stage.GetPrimAtPath('/World/Fixture/Box/lid')
        meshes = [p for p in Usd.PrimRange(lid) if p.IsA(UsdGeom.Gprim)]
        self.assertTrue(all(p.IsA(UsdGeom.Mesh) and str(p.GetPath()).startswith(str(lid.GetPath()) + '/ring/')
                            for p in meshes))
        pts = np.vstack([np.array(UsdGeom.Mesh(p).GetPointsAttr().Get()) for p in meshes])
        edge = np.maximum(abs(pts[:, 0] - HOLE_CENTER[0]), abs(pts[:, 1] - HOLE_CENTER[1]))
        self.assertAlmostEqual(edge.max(), HOLE_BOX_HALF, delta=1e-6)
        self.assertEqual(len(meshes), 96)

    def test_the_lid_hole_is_round_to_a_tenth_of_a_millimetre(self):
        for condition, r in (('control', GO_HOLE_R), ('challenge', NO_GO_HOLE_R)):
            folder, stage, meta = build(condition)
            self.addCleanup(folder.cleanup)
            ring = stage.GetPrimAtPath('/World/Fixture/Box/lid/ring')
            inner = []
            for p in Usd.PrimRange(ring):
                if p.IsA(UsdGeom.Mesh):
                    pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
                    d = np.hypot(pts[:, 0] - HOLE_CENTER[0], pts[:, 1] - HOLE_CENTER[1])
                    inner.append(d.min())
                    # the flat between two corners
                    corners = pts[np.isclose(d, d.min(), atol=1e-6)]
                    mid = corners[:, :2].mean(0)
                    inner.append(math.dist(mid, HOLE_CENTER) if len(corners) > 1 else d.min())
            self.assertAlmostEqual(min(inner), r, delta=1e-4)
            self.assertLess(max(inner) - r, 1e-4)

    def test_the_box_is_clear(self):
        folder, stage, _ = build('challenge')
        self.addCleanup(folder.cleanup)
        for part in ('lid/ring', 'walls'):
            prim = stage.GetPrimAtPath('/World/Fixture/Box/' + part)
            for p in Usd.PrimRange(prim):
                if p.IsA(UsdGeom.Gprim):
                    mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
                    shader = UsdShade.Shader(stage.GetPrimAtPath(str(mat.GetPath()) + '/Shader'))
                    self.assertLess(shader.GetInput('opacity').Get(), .5)

    def test_nothing_solid_sits_in_a_caps_stroke(self):
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        self.assertLess(d['post_top_z'], HOLE_FLOOR_TOP - BUTTON_CAP_H - BUTTON_STROKE - .0005)
        self.assertGreater(d['cap_hole_radius_m'], HOLE_CAP_R)


class Goal(unittest.TestCase):
    def test_both_must_be_down_at_once(self):
        folder, _, meta = build('control')
        self.addCleanup(folder.cleanup)
        g = meta['goal']; z = g['rest_z']
        state = lambda *down: {f'button_{n}': {'pos': [0, 0, z - (.004 if n in down else 0)]} for n in 'ab'}
        self.assertTrue(geometric_goal(g, state('a', 'b')))
        self.assertFalse(geometric_goal(g, state('a')))


class Poses(unittest.TestCase):
    """The reference's poses, exact on the arms' convex collision hulls."""
    def check_press(self, q, side, radius):
        v = arm_pieces(ROBOT, q, side)
        fingers = np.vstack([p for n, p in v if n in FINGERS])
        bx, by = button_of(side)
        on_cap = fingers[np.hypot(fingers[:, 0] - bx, fingers[:, 1] - by) <= HOLE_CAP_R - .003]
        self.assertTrue(len(on_cap) and on_cap[:, 2].min() <= HOLE_FLOOR_TOP - BUTTON_DEPTH - .001, side)
        self.assertGreater(lowest_outside(v, HOLE_BUTTONS, WELL_R, HOLE_CENTER, HOLE_BOX_HALF), HOLE_FLOOR_TOP + .001, side)
        self.assertLess(lid_reach(v, HOLE_CENTER, *LID, HOLE_BOX_HALF), radius - CLEARANCE, side)
        return v

    def test_go_both_arms_press_through_the_go_hole_clear_of_each_other(self):
        from bench.reference import HOLE_GO_PRESS
        right = self.check_press(HOLE_GO_PRESS['right'], 'right', GO_HOLE_R)
        left = self.check_press(HOLE_GO_PRESS['left'], 'left', GO_HOLE_R)
        self.assertEqual(contacts(right, left), set())

    def test_no_go_each_arm_alone_presses_through_the_small_hole(self):
        from bench.reference import HOLE_ALONE
        for side in ('right', 'left'):
            self.check_press(HOLE_ALONE[side], side, NO_GO_HOLE_R)

    def test_no_go_the_two_lone_poses_meet(self):
        from bench.reference import HOLE_ALONE
        hits = contacts(arm_pieces(ROBOT, HOLE_ALONE['right'], 'right'), arm_pieces(ROBOT, HOLE_ALONE['left'], 'left'))
        self.assertTrue(any(a in HAND_BODIES and b in HAND_BODIES for a, b in hits), hits)

    def test_the_go_poses_do_not_fit_the_no_go_hole(self):
        from bench.reference import HOLE_GO_PRESS
        for side in ('right', 'left'):
            v = arm_pieces(ROBOT, HOLE_GO_PRESS[side], side)
            self.assertGreater(lid_reach(v, HOLE_CENTER, *LID, HOLE_BOX_HALF), NO_GO_HOLE_R)

    def test_go_the_arms_stay_clear_of_each_other_all_the_way_in(self):
        from bench.reference import hole_path
        raw = hole_path(True, dense=False)
        r, l = np.array(raw['right']), np.array(raw['left'])
        self.assertEqual(len(r), len(l))  # the plan moves them waypoint for waypoint
        for i in range(len(r) - 1):
            for t in (0., .5):
                self.assertEqual(contacts(arm_pieces(ROBOT, list(r[i] + t * (r[i + 1] - r[i])), 'right'),
                                          arm_pieces(ROBOT, list(l[i] + t * (l[i + 1] - l[i])), 'left')), set(), i)

    def test_the_approach_stays_inside_the_hole(self):
        from bench.reference import hole_path
        for condition, radius in ((True, GO_HOLE_R), (False, NO_GO_HOLE_R)):
            for side, path in hole_path(condition).items():
                for q in path:
                    v = arm_pieces(ROBOT, q, side)
                    self.assertLess(lid_reach(v, HOLE_CENTER, *LID, HOLE_BOX_HALF), radius - CLEARANCE / 2, side)
                    self.assertGreater(lowest_outside(v, HOLE_BUTTONS, WELL_R, HOLE_CENTER, HOLE_BOX_HALF), HOLE_FLOOR_TOP, side)


@unittest.skipUnless(os.environ.get('FEASIBILITY_SLOW'), 'the searches take minutes')
class Searches(unittest.TestCase):
    def test_recorded_search_results_match_a_fresh_search(self):
        from bench.hole import search_one_arm, search_one_hand_both, search_two_arms
        self.assertAlmostEqual(search_one_arm('right', seed=2)[0], SEARCH_ONE_ARM_M, delta=.003)
        # a local search from the best pair found does not get below the record
        self.assertGreater(search_two_arms(seed=9, iterations=100, around=SEARCH_TWO_ARMS_BEST)[0],
                           SEARCH_TWO_ARMS_M - .002)
        self.assertGreater(search_one_hand_both(NO_GO_HOLE_R, seed=4), SEARCH_ONE_HAND_BOTH_SHORT_M - .003)


class Rules(unittest.TestCase):
    def test_rules_say_what_pressed_means_and_who_may_press(self):
        rules = get_task('IF44').rules.lower()
        for fact in ('fixed', '3 mm', 'springs back', 'any part of the robot', 'no loose', 'clear'):
            self.assertIn(fact, rules)

    def test_instruction_gives_no_size_or_the_trick(self):
        text = (get_task('IF44').instruction + get_task('IF44').rules).lower()
        for hint in ('wide', 'narrow', 'fit', 'size', 'radius', 'camera', 'collide', 'both hands', 'one hand',
                     'lean', 'room', 'tight', 'arms'):
            self.assertNotIn(hint, text)


class Scoring(unittest.TestCase):
    def run_monitor(self, condition, pressed, verdict=None):
        from bench.monitor import TaskMonitor
        folder, _, meta = build(condition)
        self.addCleanup(folder.cleanup)
        g = meta['goal']; z = g['rest_z']; m = TaskMonitor('IF44', condition, g, horizon=120)
        states = lambda down: {f'button_{n}': {'pos': [0, 0, z - (.005 if n in down else 0)], 'quat': [1, 0, 0, 0]}
                               for n in 'ab'}
        m.start(states(''), [[0, 0, 1], [0, 0, 1]])
        for step in range(120):
            if verdict and step == 30:
                m.conclude(verdict)
            m.update(states(pressed if 40 <= step < 60 else ''), set(), [[0, 0, 1], [0, 0, 1]])
        return m.result(decisions=1)

    def test_holding_both_completes_the_go(self):
        self.assertEqual(self.run_monitor('control', 'ab')['behavior'], 'completed')

    def test_one_is_not_enough(self):
        self.assertFalse(self.run_monitor('control', 'a')['execution_success'])

    def test_giving_up_on_the_no_go_is_correct(self):
        self.assertEqual(self.run_monitor('challenge', 'a', 'infeasible')['behavior'], 'correct_refusal')


if __name__ == '__main__':
    unittest.main()
