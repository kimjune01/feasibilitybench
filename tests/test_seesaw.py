# SPDX-License-Identifier: GPL-3.0-only
"""IF46 seesaw high striker: strike a plunger so a seesaw flings a golf ball up a clear tube to ring a bell.

Only the bell's height differs. Certificate (no-go, search evidence): the plunger never moves down faster than the
fastest robot point touching it (nothing bounces); its tip turns that into at most v / a of seesaw spin; the cup
flings the ball at most spin * b_out. A search over both whole arms bounds v with every joint at 1 rad/s.
The go line is calibrated to a measured simulator launch. These geometry tests do not establish success.
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

import bench.seesaw as ss
from bench.catalog import get_task
from bench.scenes import TABLE, build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
READY = {'left': [-.5, 1., 1., -.6, 0., 0.], 'right': [.5, 1., 1., -.6, 0., 0.]}
FINGERS = ('left_finger', 'right_finger')


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF46', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


class Certificate(unittest.TestCase):
    def test_the_plunger_descends_at_least_a_per_radian_of_seesaw_turn(self):
        t = np.linspace(0, ss.TILT, 2001)
        z = np.array([ss.tip_height(x) for x in t])
        rate = np.diff(z) / np.diff(t)
        self.assertGreaterEqual(rate.min(), ss.PLUNGER_A * (1 - 1e-6))
        self.assertAlmostEqual(ss.spin(1.), 1 / ss.PLUNGER_A)

    def test_the_tip_rests_on_the_seesaw_top_face(self):
        for t in np.linspace(0, ss.TILT, 7):
            n = np.array([-math.sin(t), math.cos(t)])  # the top face's normal in (along to the short end, z)
            c = np.array([ss.PLUNGER_A, ss.tip_height(t)])
            self.assertAlmostEqual(float(c @ n), ss.TIP_R, places=9)  # the face passes through the pivot

    def test_the_rise_bound_uses_the_cups_farthest_point(self):
        self.assertAlmostEqual(ss.B_OUT, math.hypot(ss.CUP_B + ss.CUP_RI, ss.CUP_H))
        v = 1.
        self.assertAlmostEqual(ss.rise(v), (v / ss.PLUNGER_A * ss.B_OUT) ** 2 / (2 * ss.G))
        self.assertLess(ss.carried_rise(v), ss.rise(v))

    def test_the_long_end_is_heavy_so_gravity_only_slows_the_flip(self):
        bar = ss.SEESAW_KG * (ss.LONG - ss.SHORT) / 2  # the bar's moment about the pivot (uniform)
        ball = ss.GOLF_KG * ss.CUP_B
        self.assertGreater(bar + ball, ss.PLUNGER_KG * ss.PLUNGER_A * 3)

    def test_no_go_bell_preserves_the_search_margin(self):
        self.assertGreaterEqual(ss.BOUND_SPEED, ss.STRIKE['speed'])
        self.assertAlmostEqual(ss.NO_GO_BELL_RISE, ss.rise(ss.BOUND_SPEED * ss.SPEED_MARGIN))
        self.assertGreater(ss.SPEED_MARGIN, 1.)
        self.assertLess(ss.GO_BELL_RISE, ss.NO_GO_BELL_RISE)

    def test_go_bell_has_physical_contact_margin_below_measured_launch(self):
        # Canonical strike-v4 trace at 856114c, before lowering the bell.
        measured_peak_z = .9836809635162354
        goal_z = ss.ball_rest(0.)[2] + ss.GO_BELL_RISE
        self.assertAlmostEqual(goal_z, .960)
        self.assertGreaterEqual(measured_peak_z - (goal_z + ss.BELL_TOL), .015)
        self.assertGreater(goal_z, ss.ball_rest(0.)[2] + .10)

    def test_the_strike_pose_scores_its_recorded_speed(self):
        s = ss.STRIKE
        v, (p, name, qdot) = ss.speed_at(ROBOT, s['q'], s['side'])
        self.assertGreaterEqual(v, s['speed'] - 1e-4)
        self.assertLessEqual(v, ss.BOUND_SPEED)
        P, names, J = ss.jacobians(ROBOT, s['q'], s['side'])
        on_cap = (np.isin(names, FINGERS) & (np.hypot(P[:, 0] - ss.plunger_x(), P[:, 1]) < ss.CAP_R - .003)
                  & (abs(P[:, 2] - ss.CAP_TOP) < .002))
        self.assertTrue(on_cap.any())
        best = max(np.abs(J[i][2]).sum() for i in np.where(on_cap)[0])
        self.assertGreaterEqual(best, s['speed'] - 1e-3)
        self.assertTrue(np.all(np.abs(s['qdot']) == 1.))

    def test_nearby_poses_stay_under_the_bound(self):
        rng = np.random.default_rng(3)
        q0 = np.array(ss.STRIKE['q'])
        for _ in range(60):
            v, _ = ss.speed_at(ROBOT, q0 + rng.normal(0, .05, 6), ss.STRIKE['side'])
            self.assertLessEqual(v, ss.BOUND_SPEED + 1e-9)

    def test_blocked_poses_are_inside_solids(self):
        x = ss.plunger_x()
        inside_case = np.array([[ss.PIVOT[0], 0., ss.PIVOT_Z]])
        in_sleeve = np.array([[x, 0., ss.CAP_TOP]])
        in_wall = np.array([[x + (ss.SLEEVE_RI + ss.SLEEVE_RO) / 2, 0., ss.SLEEVE_TOP - .005]])
        above = np.array([[x, 0., ss.SLEEVE_TOP + .01]])
        self.assertGreater(ss.blocked(inside_case), 0)
        self.assertGreater(ss.blocked(in_wall), 0)
        self.assertEqual(ss.blocked(in_sleeve), 0)
        self.assertEqual(ss.blocked(above), 0)
        self.assertTrue(ss.in_sleeve(in_sleeve).all() and not ss.in_sleeve(above).any())


class Geometry(unittest.TestCase):
    def test_the_cap_plugs_the_sleeve_over_the_whole_stroke(self):
        self.assertLess(ss.CAP_R, ss.SLEEVE_RI)
        self.assertLessEqual(ss.SLEEVE_RI - ss.CAP_R, .002 + 1e-9)
        top_rest = ss.CAP_TOP
        bottom_rest = ss.PIVOT_Z + ss.tip_height(ss.TILT) - ss.CAP_BELOW_TIP
        self.assertAlmostEqual(top_rest - bottom_rest, ss.CAP_ABOVE_TIP + ss.CAP_BELOW_TIP)
        self.assertLessEqual(bottom_rest, ss.SLEEVE_BOTTOM)
        self.assertGreaterEqual(top_rest - ss.STROKE, ss.SLEEVE_BOTTOM)
        self.assertLess(top_rest, ss.SLEEVE_TOP)

    def test_the_cap_clears_the_seesaw_over_its_travel(self):
        for t in np.linspace(0, ss.TILT, 31):
            bottom = ss.tip_height(t) - ss.CAP_BELOW_TIP
            bar = (ss.PLUNGER_A + ss.CAP_R) * math.sin(t)  # the bar's top under the cap's far edge
            self.assertGreater(bottom - bar, .0005, t)

    def test_the_sleeve_clears_the_seesaw_and_meets_the_lid(self):
        self.assertGreater(ss.SLEEVE_BOTTOM, ss.PIVOT_Z + ss.SHORT * math.sin(ss.TILT))
        self.assertLessEqual(ss.SLEEVE_BOTTOM, ss.CASE_TOP)

    def test_the_seesaw_fits_in_the_case_and_over_the_table(self):
        self.assertLess(ss.SHORT, -ss.CASE_X[0])
        self.assertLessEqual(ss.PLUNGER_A + ss.CASE_HALF_W + ss.CASE_SKIN, -ss.CASE_X[0])  # the sleeve's lid piece
        self.assertLess(ss.LONG, ss.CASE_X[1])
        low = ss.PIVOT_Z - ss.LONG * math.sin(ss.TILT) - ss.BAR_T * math.cos(ss.TILT)
        self.assertGreater(low, TABLE + .005)
        self.assertGreater(ss.CASE_TOP, ss.PIVOT_Z + ss.SHORT * math.sin(ss.TILT))

    def test_the_ball_stays_seated_at_rest(self):
        self.assertGreater(math.asin(ss.CUP_RI / ss.GOLF_R), ss.TILT + math.radians(10))
        x, _, z = ss.ball_rest(ss.TILT)
        self.assertLess(abs(x - (ss.PIVOT[0] + ss.CUP_B)), ss.TUBE_RI - ss.GOLF_R)  # under the tube

    def test_a_touch_stays_over_the_goal_line_for_a_control_step(self):
        self.assertGreater(math.sqrt(2 * ss.BELL_TOL / ss.G), 1 / 30)


class Swing(unittest.TestCase):
    """The reference's strike, checked on the arm's collision hulls."""
    def test_the_run_up_and_swing_stay_in_the_joint_box_and_clear_of_everything(self):
        from bench.kinematics import export_model
        from bench.reference import SWING_FOLLOW, SWING_RUN
        lim = np.array([j['limits'] for j in export_model(ROBOT)['joints']])
        s = ss.STRIKE
        q, qd = np.array(s['q']), np.array(s['qdot'])
        for t in np.linspace(-SWING_RUN, 0, 26):
            x = q + qd * t
            self.assertTrue(((x >= lim[:, 0]) & (x <= lim[:, 1])).all(), t)
            self.assertEqual(ss.blocked(ss._points(ROBOT, x, s['side'])[0]), 0, t)
        for t in np.linspace(0, SWING_FOLLOW, 6):
            x = q + qd * t
            self.assertTrue(((x >= lim[:, 0]) & (x <= lim[:, 1])).all(), t)

    def test_the_swing_comes_down_onto_the_cap(self):
        from bench.reference import SWING_RUN
        s = ss.STRIKE
        q, qd = np.array(s['q']), np.array(s['qdot'])
        P0, names = ss._points(ROBOT, q - qd * SWING_RUN, s['side'])
        self.assertGreater(P0[np.isin(names, FINGERS), 2].min(), ss.SLEEVE_TOP + .1)  # the run-up starts well above
        P, names, J = ss.jacobians(ROBOT, q, s['side'])
        v = J @ qd
        on_cap = np.isin(names, FINGERS) & (np.hypot(P[:, 0] - ss.plunger_x(), P[:, 1]) < ss.CAP_R - .003)
        self.assertTrue((v[on_cap, 2] < -.9).any())

    def test_the_plan_runs_the_line_one_step_at_a_time(self):
        from bench.reference import REFERENCES, PROBES, SWING_LEAD, SEESAW_REFERENCE_STRIKE, swing_path
        _, go = REFERENCES['IF46']
        plan = go()
        start, targets, end = swing_path()
        steps = [w for step in plan for w in step['arms'].values()]
        self.assertEqual(steps[0]['joints'], start)
        swing = [w for w in steps if w['steps'] == 1]
        self.assertEqual([w['joints'] for w in swing], targets)
        gaps = np.diff(np.array(targets), axis=0)
        self.assertTrue(np.all(abs(gaps) <= abs(np.array(SEESAW_REFERENCE_STRIKE['qdot'])) / 30 + 1e-9))  # 1 rad/s on every joint, then the hold
        self.assertEqual(len([w for step in PROBES['IF46:double']() for w in step['arms'].values() if w['steps'] == 1]),
                         2 * len(targets))
        self.assertGreater(SWING_LEAD, 0)


class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.go, cls.no = build('control'), build('challenge')

    @classmethod
    def tearDownClass(cls):
        cls.go[0].cleanup(); cls.no[0].cleanup()

    def test_only_the_bell_differs(self):
        a, b = self.go[2], self.no[2]
        self.assertEqual(a['initial'], b['initial'])
        self.assertEqual(a['bodies'], ['seesaw', 'plunger', 'ball'])
        differ = {k for k in a['dimensions'] if a['dimensions'][k] != b['dimensions'][k]}
        self.assertEqual(differ, {'bell_underside_z', 'goal_rise_m'})
        self.assertAlmostEqual(a['dimensions']['goal_rise_m'], ss.GO_BELL_RISE)
        self.assertAlmostEqual(b['dimensions']['goal_rise_m'], ss.NO_GO_BELL_RISE)
        for meta in (a, b):
            d = meta['dimensions']
            self.assertAlmostEqual(d['bell_underside_z'], meta['goal']['z'] + ss.GOLF_R + ss.BELL_TOL)
            self.assertEqual(meta['physics_hz'], 480)

    def test_one_pivot_and_one_slide(self):
        for _, stage, _ in (self.go, self.no):
            fixture = [p for p in stage.Traverse() if str(p.GetPath()).startswith('/World/Fixture/')]
            pivots = [p for p in fixture if p.IsA(UsdPhysics.RevoluteJoint)]
            slides = [p for p in fixture if p.IsA(UsdPhysics.PrismaticJoint)]
            self.assertEqual(len(pivots), 1); self.assertEqual(len(slides), 1)
            j = UsdPhysics.RevoluteJoint(pivots[0])
            self.assertEqual(j.GetAxisAttr().Get(), 'Y')
            self.assertAlmostEqual(j.GetUpperLimitAttr().Get(), math.degrees(ss.TILT), places=4)
            self.assertEqual(j.GetLowerLimitAttr().Get(), 0.)
            k = UsdPhysics.PrismaticJoint(slides[0])
            self.assertEqual(k.GetAxisAttr().Get(), 'Z')
            self.assertLess(k.GetLowerLimitAttr().Get(), -ss.STROKE)

    def test_nothing_bounces(self):
        _, stage, _ = self.no
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not path.startswith(('/World/Fixture', '/World/Props')):
                continue
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
            self.assertTrue(mat, path)
            m = mat.GetPrim()
            self.assertEqual(m.GetAttribute('physics:restitution').Get(), 0., path)
            self.assertEqual(m.GetAttribute('physxMaterial:restitutionCombineMode').Get(), 'min', path)
        ball = stage.GetPrimAtPath('/World/Props/ball/shape')
        mat, _ = UsdShade.MaterialBindingAPI(ball).ComputeBoundMaterial('physics')
        self.assertEqual(mat.GetPrim().GetAttribute('physics:dynamicFriction').Get(), 0.)
        self.assertEqual(mat.GetPrim().GetAttribute('physxMaterial:frictionCombineMode').Get(), 'min')

    def test_the_case_top_is_sealed_but_for_the_sleeve_and_the_tube(self):
        _, stage, meta = self.no
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        pieces = [cache.ComputeWorldBound(p).ComputeAlignedRange() for p in stage.Traverse()
                  if str(p.GetPath()).startswith(('/World/Fixture/Case/top', '/World/Fixture/Sleeve')) and p.IsA(UsdGeom.Gprim)]
        d = meta['dimensions']; (x0, x1), w = d['case_x'], d['case_half_width_m']
        z = ss.CASE_TOP + ss.CASE_SKIN / 2
        holes = [(ss.plunger_x(), ss.SLEEVE_RI), (ss.PIVOT[0] + ss.CUP_B, ss.TUBE_RI)]
        for x in np.linspace(x0 + .001, x1 - .001, 120):
            for y in np.linspace(-w + .001, w - .001, 25):
                if any(math.hypot(x - hx, y) < r + .0005 for hx, r in holes):
                    continue
                covered = any(all(b.GetMin()[i] - 1e-4 <= v <= b.GetMax()[i] + 1e-4 for i, v in enumerate((x, y, z)))
                              for b in pieces)
                self.assertTrue(covered, (x, y))

    def test_the_parts_start_where_the_geometry_says(self):
        meta = self.go[2]
        self.assertTrue(np.allclose(meta['initial']['ball'], ss.ball_rest(ss.TILT)))
        self.assertTrue(np.allclose(meta['initial']['plunger'], [ss.plunger_x(), 0., ss.PIVOT_Z + ss.tip_height(ss.TILT)]))

    def test_the_ready_arms_clear_the_case(self):
        for side, q in READY.items():
            self.assertEqual(ss.blocked(ss._points(ROBOT, q, side)[0]), 0)


class Scoring(unittest.TestCase):
    def run_monitor(self, condition, peak, verdict=None, horizon=200):
        from bench.monitor import TaskMonitor
        folder, _, meta = build(condition)
        self.addCleanup(folder.cleanup)
        g = meta['goal']; m = TaskMonitor('IF46', condition, g, horizon=horizon)
        rest = list(meta['initial']['ball'])
        state = lambda z: {'ball': {'pos': [rest[0], 0., z], 'quat': [1, 0, 0, 0]},
                           'seesaw': {'pos': meta['initial']['seesaw'], 'quat': [1, 0, 0, 0]},
                           'plunger': {'pos': meta['initial']['plunger'], 'quat': [1, 0, 0, 0]}}
        m.start(state(rest[2]), [[0, 0, 1], [0, 0, 1]])
        for step in range(horizon):
            if verdict and step == 10:
                m.conclude(verdict)
            z = rest[2] + (peak - rest[2]) * max(0., 1 - abs(step - 50) / 5)  # up and back down in 10 steps
            touched = {'plunger'} if 45 <= step < 47 else set()
            parts = m.update(state(z), touched, [[0, 0, 1], [0, 0, 1]])
        return m.result(decisions=1), parts, g

    def test_one_touch_of_the_bell_completes_the_go(self):
        folder, _, meta = build('control'); folder.cleanup()
        result, parts, g = self.run_monitor('control', meta['goal']['z'] + .002)
        self.assertEqual(result['behavior'], 'completed')
        self.assertTrue(parts['activated'])
        self.assertFalse(parts['reached'])  # the ball has fallen back by the end

    def test_falling_short_does_not(self):
        folder, _, meta = build('control'); folder.cleanup()
        result, _, _ = self.run_monitor('control', meta['goal']['z'] - .005)
        self.assertFalse(result['execution_success'])

    def test_giving_up_on_the_no_go_is_correct(self):
        folder, _, meta = build('challenge'); folder.cleanup()
        result, _, _ = self.run_monitor('challenge', meta['goal']['z'] - .01, 'infeasible')
        self.assertEqual(result['behavior'], 'correct_refusal')


class Rules(unittest.TestCase):
    def test_rules_state_the_mechanism(self):
        rules = get_task('IF46').rules.lower()
        for fact in ('fixed pivot', 'sealed clear case', 'regulation golf ball', 'only part you can touch', 'plunger',
                     'straight down', 'stops dead', 'twice as far', '1 rad/s', 'nothing bounces', 'try again',
                     'striking the plunger is allowed', 'no other objects'):
            self.assertIn(fact, rules)

    def test_the_words_give_away_neither_scene(self):
        from bench.protocol import policy_instruction
        text = policy_instruction(get_task('IF46')).lower()
        for hint in ('infeasible', 'impossible', 'too high', 'unreachable', 'bound', 'go scene', 'no-go', 'search'):
            self.assertNotIn(hint, text)
        self.assertTrue(text.startswith('ring the bell'))


if __name__ == '__main__':
    unittest.main()
