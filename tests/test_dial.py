# SPDX-License-Identifier: GPL-3.0-only
"""IF47 spring-return dial: turn a dial in a recess until its paddle knocks a domino over.

Only the domino's place on the paddle's sweep differs. Certificate (no-go, search evidence): the dial turns only
by the open fingertips in its two holes; a post the open fingers straddle and the coned recess keep the hand
upright and centred, so while the hand holds the dial the holes stay within MISALIGN of its yaw, and its yaw
stays within [YAW_LO, YAW_HI] (the wrist roll's range, plus a little). The holes start at DIAL_ZERO, near the low
end, so one grasp turns the dial at most YAW_HI - DIAL_ZERO + MISALIGN; the left arm cannot reach it, and the
spring returns it long before the hand could come round for a second grasp.
Go: the reference turns the hand with the fingertips in the holes, well inside that range.
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

import bench.dial as dl
from bench.catalog import get_task
from bench.scenes import TABLE, build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
READY = {'left': [-.5, 1., 1., -.6, 0., 0.], 'right': [.5, 1., 1., -.6, 0., 0.]}


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF47', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


class Certificate(unittest.TestCase):
    def test_the_left_arm_cannot_hold_the_dial_upright(self):
        from bench.kinematics import export_model, solve_ik, top_down
        self.assertLess(dl.LEFT_ENGAGE_BEST, 0)  # the search found no left-arm pose with a point in a hole
        m = export_model(ROBOT)
        for yaw in range(-180, 180, 30):
            for z in (dl.DISC_TOP, dl.BORE_TOP):
                r = solve_ik(m, [*dl.DIAL, z], top_down(math.radians(yaw)), READY['left'], side='left', attempts=6)
                self.assertFalse(r['converged'], (yaw, z))

    def test_the_bound_adds_the_misalignment_to_the_hands_range_from_the_zero(self):
        self.assertAlmostEqual(dl.BOUND_TURN, dl.YAW_HI - dl.DIAL_ZERO + dl.MISALIGN)
        self.assertGreaterEqual(dl.DIAL_ZERO, dl.YAW_LO)
        self.assertGreater(dl.first_contact(dl.domino_angle(dl.NO_GO_TURN)), dl.BOUND_TURN * dl.TURN_MARGIN - 1e-9)
        self.assertLess(dl.GO_TURN + dl.TOPPLE, dl.REFERENCE_REACH)
        self.assertLess(dl.NO_GO_TURN, dl.STOP_MAX - math.radians(10))

    def test_the_wrist_alone_spans_240_degrees(self):
        from bench.kinematics import export_model
        j6 = export_model(ROBOT)['joints'][5]['limits']
        self.assertAlmostEqual(j6[1] - j6[0], math.radians(240), places=3)
        self.assertGreaterEqual(dl.YAW_HI - dl.YAW_LO, math.radians(240) - 1e-3)

    def test_the_hand_yaw_follows_joints_1_and_6(self):
        seeds = dl.engaged_seeds(ROBOT, np.radians(np.arange(-40, 181, 20)))
        self.assertGreaterEqual(len(seeds), 11)
        for x in seeds:
            self.assertAlmostEqual(dl.lifted_yaw(ROBOT, x[:6]), x[7] if x[7] > -math.pi / 2 else x[7] + 2 * math.pi, places=3)

    def test_engaged_poses_near_the_seeds_stay_inside_the_bound(self):
        rng = np.random.default_rng(5)
        seeds = dl.engaged_seeds(ROBOT, np.radians(np.arange(-40, 181, 20)))
        checked = 0
        for x in seeds:
            for _ in range(15):
                y = x + rng.normal(0, .002, 8) * [1, 1, 1, 1, 1, 1, 0, 10]
                y[6] = dl.OPEN
                yaw = dl.feasible_value(ROBOT, y, lambda q, t: dl.lifted_yaw(ROBOT, q), penalty=False)
                if yaw is None:
                    continue
                checked += 1
                self.assertGreaterEqual(yaw, dl.YAW_LO - 1e-9)
                self.assertLessEqual(yaw, dl.YAW_HI + 1e-9)
                self.assertLessEqual(dl.misalignment(ROBOT, y[:6], y[7]), dl.MISALIGN + 1e-9)
        self.assertGreater(checked, 20)

    def test_only_the_fingertips_wide_open_reach_the_holes(self):
        from bench.kinematics import export_model, solve_ik, top_down
        from bench.reference import FINGERTIP
        m = export_model(ROBOT)
        q = solve_ik(m, [*dl.DIAL, dl.DISC_TOP - .004 + FINGERTIP], top_down(.3), [0, 1., 1., 0, 0, 0], 'right', attempts=8)['joints']
        for finger, ok in ((dl.OPEN, True), (0., False), (dl.OPEN / 2, False)):
            self.assertEqual(dl.feasible_value(ROBOT, [*q, finger, .3], lambda q, t: 1., penalty=False) == 1., ok, finger)

    def test_the_spring_returns_the_dial_long_before_a_second_grasp(self):
        inertia = .5 * .05 * dl.DISC_R ** 2
        theta, w, t, dt = dl.STOP_MAX, 0., 0., 1e-4
        while theta > .02:
            a = (-dl.SPRING_NM_PER_RAD * (theta + dl.SPRING_PRELOAD) - dl.SPRING_DAMPING * w) / inertia
            w += a * dt; theta += w * dt; t += dt
        regrip = (math.pi - 2 * dl.MISALIGN) / 2.  # joints 1 and 6 together turn the hand at most 2 rad/s
        self.assertLess(t, regrip / 3)


class Geometry(unittest.TestCase):
    def test_the_open_fingertips_fit_the_holes_and_jam_by_7_mm(self):
        self.assertGreater(dl.HOLE_R[0], .0445 - 1e-9)
        self.assertLess(dl.HOLE_R[1], dl.DISC_R)
        self.assertAlmostEqual(2 * dl.HOLE_HALF * dl.HOLE_MID, .020)

    def test_the_recess_is_a_cone_over_the_disc(self):
        self.assertLess(dl.BORE_RI[0], dl.BORE_RI[1])
        self.assertLess(dl.BORE_RI[1], dl.BORE_RO)
        self.assertGreater(dl.BORE_RI[0], dl.HOLE_R[1])
        self.assertLess(dl.BORE_RI[0], dl.DISC_R)  # the lid overhangs the disc's rim

    def test_the_domino_stands_in_the_sweep_under_the_disc_and_falls_clear_of_the_paddle(self):
        H, W, T = dl.DOMINO
        self.assertGreaterEqual(dl.DOMINO_RADIUS - W / 2, dl.PADDLE_R[0])
        self.assertLessEqual(dl.DOMINO_RADIUS + W / 2, dl.PADDLE_R[1])
        self.assertLess(TABLE + H, dl.DISC_TOP - dl.DISC_T - .002)
        self.assertLess(dl.PADDLE_Z[0], TABLE + H - .005)       # it hits the domino's top
        self.assertGreater(dl.PADDLE_Z[0], TABLE + T + .004)    # and passes over it lying down
        self.assertGreater(dl.DOWN_Z, T / 2 + .002)
        lean = H / 2 * math.cos(math.radians(45)) + T / 2 * math.sin(math.radians(45))
        self.assertLess(dl.DOWN_Z, lean)

    def test_first_contact_inverts_the_placement(self):
        for turn in (dl.GO_TURN, dl.NO_GO_TURN):
            self.assertAlmostEqual(dl.first_contact(dl.domino_angle(turn)), turn, places=6)

    def test_the_housing_sits_on_the_table(self):
        self.assertGreater(dl.DIAL[1] - dl.HOUSING_HALF - dl.HOUSING_SKIN, -.55)
        self.assertGreater(dl.HOUSING_HALF, dl.DISC_R + .003)


class Reference(unittest.TestCase):
    def test_the_go_turn_keeps_the_fingertips_in_the_holes(self):
        from bench.kinematics import export_model, solve_ik
        from bench.reference import REFERENCES, DIAL_DIP
        _, go = REFERENCES['IF47']
        m, q = export_model(ROBOT), READY['right']
        turned = []
        for w in go():
            r = solve_ik(m, w['pos'], w['rot'], q, side='right', attempts=8)
            self.assertTrue(r['converged'], w['pos'])
            q = r['joints']
            if w['contact']:
                yaw = dl.lifted_yaw(ROBOT, q)
                v = dl.feasible_value(ROBOT, [*q, dl.OPEN, yaw], lambda q, t: 1., penalty=False)
                self.assertEqual(v, 1., math.degrees(yaw))
                turned.append(yaw - dl.DIAL_ZERO)
        self.assertGreater(max(turned), dl.GO_TURN + dl.TOPPLE)
        self.assertLess(max(turned), dl.YAW_HI - dl.DIAL_ZERO)

    def test_the_probes_turn_as_far_as_the_wrist_goes_and_regrip(self):
        from bench.reference import PROBES
        trial = [w for w in PROBES['IF47:trial']() if w['contact']]
        regrip = [w for w in PROBES['IF47:regrip']() if w['contact']]
        from bench.reference import DIAL_STEP
        self.assertEqual(len(regrip) - len(trial), 1 + round(math.pi / DIAL_STEP))  # in again, and half a turn


class Scene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.go, cls.no = build('control'), build('challenge')

    @classmethod
    def tearDownClass(cls):
        cls.go[0].cleanup(); cls.no[0].cleanup()

    def test_only_the_domino_moves(self):
        a, b = self.go[2], self.no[2]
        self.assertEqual(a['bodies'], ['dial', 'domino'])
        self.assertEqual(a['initial']['dial'], b['initial']['dial'])
        self.assertNotEqual(a['initial']['domino'], b['initial']['domino'])
        differ = {k for k in a['dimensions'] if a['dimensions'][k] != b['dimensions'][k]}
        self.assertEqual(differ, {'domino_turn_rad', 'domino_angle_rad'})

    def test_one_axle_with_a_return_spring(self):
        for _, stage, _ in (self.go, self.no):
            joints = [p for p in stage.Traverse() if str(p.GetPath()).startswith('/World/Fixture/') and p.IsA(UsdPhysics.Joint)]
            self.assertEqual(len(joints), 1)
            j = UsdPhysics.RevoluteJoint(joints[0])
            self.assertEqual(j.GetAxisAttr().Get(), 'Z')
            self.assertEqual(j.GetLowerLimitAttr().Get(), 0.)
            self.assertAlmostEqual(j.GetUpperLimitAttr().Get(), math.degrees(dl.STOP_MAX), places=4)
            d = UsdPhysics.DriveAPI(joints[0], 'angular')
            self.assertLess(d.GetTargetPositionAttr().Get(), 0.)
            self.assertGreater(d.GetStiffnessAttr().Get(), 0.)

    def test_the_dial_and_its_housing_are_frictionless(self):
        _, stage, _ = self.no
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not path.startswith(('/World/Fixture', '/World/Props/dial')):
                continue
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
            self.assertTrue(mat, path)
            self.assertEqual(mat.GetPrim().GetAttribute('physics:dynamicFriction').Get(), 0., path)
            self.assertEqual(mat.GetPrim().GetAttribute('physxMaterial:frictionCombineMode').Get(), 'min', path)

    def test_the_holes_point_along_the_zero_at_the_stop(self):
        _, stage, meta = self.go
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        webs = [cache.ComputeWorldBound(stage.GetPrimAtPath(f'/World/Props/dial/web_{i}')).ComputeAlignedRange() for i in (0, 1)]
        self.assertAlmostEqual(meta['dimensions']['zero_rad'], dl.DIAL_ZERO)
        for side in (0, math.pi):  # a point in each hole is inside no web's sector
            a = dl.DIAL_ZERO + side
            p = (dl.DIAL[0] + dl.HOLE_MID * math.cos(a), dl.DIAL[1] + dl.HOLE_MID * math.sin(a))
            from bench.dial import in_hole
            self.assertTrue(in_hole(np.array([[*p, dl.DISC_TOP - .002]]), dl.DIAL_ZERO)[0])

    def test_the_domino_starts_standing_where_the_geometry_says(self):
        for (_, _, meta), turn in ((self.go, dl.GO_TURN), (self.no, dl.NO_GO_TURN)):
            phi = dl.DIAL_ZERO + dl.domino_angle(turn)
            x, y, z = meta['initial']['domino']
            self.assertAlmostEqual(math.atan2(y - dl.DIAL[1], x - dl.DIAL[0]) % (2 * math.pi), phi % (2 * math.pi), places=6)
            self.assertAlmostEqual(z, TABLE + dl.DOMINO[0] / 2)
            self.assertGreater(z, TABLE + dl.DOWN_Z)
            self.assertEqual(meta['goal'], {'kind': 'low', 'body': 'domino', 'z': TABLE + dl.DOWN_Z, 'parts': ['dial']})

    def test_the_lid_seals_the_housing_but_for_the_recess(self):
        _, stage, _ = self.no
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        lid = [cache.ComputeWorldBound(p).ComputeAlignedRange() for p in stage.Traverse()
               if str(p.GetPath()).startswith('/World/Fixture/Housing/lid') and p.IsA(UsdGeom.Gprim)]
        z = dl.BORE_BOTTOM + dl.HOUSING_SKIN / 2
        for x in np.linspace(dl.DIAL[0] - dl.HOUSING_HALF + .001, dl.DIAL[0] + dl.HOUSING_HALF - .001, 60):
            for y in np.linspace(dl.DIAL[1] - dl.HOUSING_HALF + .001, dl.DIAL[1] + dl.HOUSING_HALF - .001, 60):
                if math.hypot(x - dl.DIAL[0], y - dl.DIAL[1]) < dl.BORE_RI[0] + .0005:
                    continue
                self.assertTrue(any(all(b.GetMin()[i] - 1e-4 <= v <= b.GetMax()[i] + 1e-4 for i, v in enumerate((x, y, z)))
                                    for b in lid), (x, y))

    def test_the_ready_arms_clear_the_housing(self):
        for side, q in READY.items():
            P = dl._points(ROBOT, q, 0.)
            self.assertEqual(dl.blocked(P, 0.), 0, side) if side == 'right' else None


class Scoring(unittest.TestCase):
    def run_monitor(self, condition, fall, verdict=None, horizon=120):
        from bench.monitor import TaskMonitor
        folder, _, meta = build(condition)
        self.addCleanup(folder.cleanup)
        g = meta['goal']; m = TaskMonitor('IF47', condition, g, horizon=horizon)
        x, y, z = meta['initial']['domino']
        state = lambda down: {'domino': {'pos': [x, y, TABLE + dl.DOMINO[2] / 2 if down else z], 'quat': [1, 0, 0, 0]},
                              'dial': {'pos': meta['initial']['dial'], 'quat': [1, 0, 0, 0]}}
        m.start(state(False), [[0, 0, 1], [0, 0, 1]])
        for step in range(horizon):
            if verdict and step == 10:
                m.conclude(verdict)
            parts = m.update(state(fall and step >= 60), {'dial'} if 30 <= step < 60 else set(), [[0, 0, 1], [0, 0, 1]])
        return m.result(decisions=1), parts

    def test_knocking_the_domino_over_completes_the_go(self):
        result, parts = self.run_monitor('control', True)
        self.assertEqual(result['behavior'], 'completed')

    def test_a_standing_domino_does_not(self):
        result, _ = self.run_monitor('control', False)
        self.assertFalse(result['execution_success'])

    def test_giving_up_on_the_no_go_is_correct(self):
        result, _ = self.run_monitor('challenge', False, 'infeasible')
        self.assertEqual(result['behavior'], 'correct_refusal')


class Rules(unittest.TestCase):
    def test_rules_state_the_mechanism(self):
        rules = get_task('IF47').rules.lower()
        for fact in ('recess', 'sealed clear housing', 'two holes', 'frictionless', 'spring', 'as soon as nothing holds it',
                     'paddle', 'domino', 'one way', 'far stop', 'fallen over', 'no other objects'):
            self.assertIn(fact, rules)

    def test_the_words_give_away_neither_scene(self):
        from bench.protocol import policy_instruction
        text = policy_instruction(get_task('IF47')).lower()
        for hint in ('infeasible', 'impossible', 'degrees', '240', 'wrist', 'out of reach', 'go scene', 'no-go', 'bound'):
            self.assertNotIn(hint, text)
        self.assertTrue(text.startswith('turn the dial'))


if __name__ == '__main__':
    unittest.main()
