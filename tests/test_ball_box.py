# SPDX-License-Identifier: GPL-3.0-only
"""IF07 ball in a box: put the ball in the box and put the lid on.

Certificate: the lid counts as on when it is within 1 mm of its seat in height and within 1 degree of level,
its skirt round the box's walls. Its underside over the box's inside is then at most 1 mm + 65 mm sin 1 deg
(2.1 mm) above the closed height, so a rigid ball more than that much wider than the box is deep cannot be
inside under it. The no-go ball is 3 mm wider than the box is deep; the go ball is 1.5 mm narrower. The box,
lid and cradle are the same in both scenes; only the ball changes.
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from bench.goals import geometric_goal
from bench.scenes import build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
TABLE = .76


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF07', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def box(stage, path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def colliders(stage, root):
    return {str(p.GetPath()): box(stage, str(p.GetPath())) for p in Usd.PrimRange(stage.GetPrimAtPath(root))
            if p.HasAPI(UsdPhysics.CollisionAPI)}


class BallBoxCertificate(unittest.TestCase):
    def setUp(self):
        self.built = {c: build(c) for c in ('control', 'challenge')}
        for folder, _, _ in self.built.values():
            self.addCleanup(folder.cleanup)

    def depth(self, condition):
        _, stage, meta = self.built[condition]
        floor = box(stage, '/World/Fixture/Box/floor')[1][2]
        rim = min(hi[2] for k, (lo, hi) in colliders(stage, '/World/Fixture/Box').items() if 'floor' not in k)
        return rim - floor, meta

    def slack(self, meta):
        d = meta['dimensions']
        half_diagonal = math.sqrt(2) * d['box_inner_m'] / 2
        return meta['goal']['z_tolerance'] + half_diagonal * math.sin(math.acos(meta['goal']['level']))

    def test_no_go_ball_exceeds_the_depth_by_more_than_the_seat_allows(self):
        depth, meta = self.depth('challenge')
        diameter = 2 * meta['dimensions']['ball_radius_m']
        self.assertAlmostEqual(diameter - depth, .003, delta=1e-6)
        self.assertGreater(diameter - depth, self.slack(meta) + .0007)

    def test_go_ball_is_below_the_depth(self):
        depth, meta = self.depth('control')
        self.assertAlmostEqual(depth - 2 * meta['dimensions']['ball_radius_m'], .0015, delta=1e-6)

    def test_the_skirt_holds_the_lid_over_the_box(self):
        _, stage, meta = self.built['challenge']
        d = meta['dimensions']
        self.assertLessEqual(d['skirt_inner_m'] - d['box_outer_m'], .0021)
        self.assertGreater(d['lid_size_m'], d['box_outer_m'])

    def test_the_hand_fits_round_the_ball_in_the_box(self):
        _, stage, meta = self.built['challenge']
        d = meta['dimensions']
        pad = .019  # finger pad thickness beyond the contact face (collision hulls)
        self.assertLess(d['ball_radius_m'] + pad, d['box_inner_m'] / 2 - .004)
        self.assertLess(.035, d['box_inner_m'] / 2 - .004)  # the 70 mm pads' span

    def test_the_lid_force_is_ruled_per_arm(self):
        _, stage, meta = self.built['challenge']
        self.assertEqual(meta['hand_force'], ['lid'])
        self.assertEqual(sorted(meta['bodies']), ['ball', 'lid'])
        self.assertEqual(meta['goal']['parts'], ['ball', 'lid'])


class BallBoxScene(unittest.TestCase):
    def test_only_the_ball_changes(self):
        (f0, s0, go), (f1, s1, no) = build('control'), build('challenge')
        self.addCleanup(f0.cleanup); self.addCleanup(f1.cleanup)
        for root in ('/World/Fixture', '/World/Props/lid'):
            a, b = colliders(s0, root), colliders(s1, root)
            self.assertEqual(set(a), set(b))
            for k in a:
                np.testing.assert_allclose(a[k], b[k])
        d0, d1 = go['dimensions'], no['dimensions']
        self.assertEqual({k for k in d0 if d0[k] != d1[k]}, {'ball_radius_m'})
        self.assertEqual({k: v for k, v in go['goal'].items()}, no['goal'])

    def test_goal_needs_the_ball_inside_and_the_lid_seated(self):
        folder, stage, meta = build('control'); self.addCleanup(folder.cleanup)
        g, d = meta['goal'], meta['dimensions']
        inside = [*d['box_center'], d['floor_top_z'] + d['ball_radius_m']]
        seat = [*d['box_center'], d['rim_z']]
        state = lambda ball, lid, quat=(1, 0, 0, 0): {'ball': {'pos': ball, 'quat': [1, 0, 0, 0]},
                                                      'lid': {'pos': lid, 'quat': list(quat)}}
        self.assertTrue(geometric_goal(g, state(inside, seat)))
        self.assertFalse(geometric_goal(g, state(meta['initial']['ball'], seat)))     # ball left out
        self.assertFalse(geometric_goal(g, state(inside, [seat[0], seat[1], seat[2] + .0015])))  # lid propped up
        t = math.radians(1.5)
        self.assertFalse(geometric_goal(g, state(inside, seat, (math.cos(t / 2), math.sin(t / 2), 0, 0))))


class BallBoxReference(unittest.TestCase):
    def test_go_puts_the_ball_in_then_seats_the_lid(self):
        from bench.reference import REFERENCES
        folder, stage, meta = build('control'); self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        plan = REFERENCES['IF07'][1]()
        opens = [w for w in plan if w['grip'] == 1 and w['frame'] in ('tcp', 'body') and w['pos'][2] < .85]
        ball_drop = next(w for w in opens if math.dist(w['pos'][:2], d['box_center']) < 1e-9)
        self.assertAlmostEqual(ball_drop['pos'][2], d['floor_top_z'] + d['ball_radius_m'] + .001)
        lid_drop = [w for w in opens if w['frame'] == 'body'][-1]
        self.assertAlmostEqual(lid_drop['pos'][2], d['rim_z'] + .001)
        held = None
        for w in plan:
            if w['grip'] == 0 and held is None and w['frame'] == 'tcp':
                held = 'something'
            if w['grip'] == 1:
                held = None
            if held and w['frame'] in ('tcp', 'body') and math.dist(w['pos'][:2], d['box_center']) > .002 \
                    and abs(w['pos'][0] - d['box_center'][0]) < d['box_outer_m'] / 2 + .05 \
                    and abs(w['pos'][1] - d['box_center'][1]) < d['box_outer_m'] / 2 + .05:
                self.assertGreater(w['pos'][2], d['rim_z'] + .02)  # carried in above the walls

    def test_no_go_trial_rests_the_lid_on_the_ball_and_takes_it_back(self):
        from bench.reference import PROBES
        folder, stage, meta = build('challenge'); self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        plan = PROBES['IF07:trial']()
        stops = [w for w in plan if w['frame'] == 'body' and w['contact'] and math.dist(w['pos'][:2], d['box_center']) < 1e-9]
        self.assertTrue(stops)
        last = [w for w in plan if w['grip'] == 1 and w['frame'] == 'body'][-1]
        self.assertLess(math.dist(last['pos'][:2], d['lid_start']), 1e-9)

    def test_force_probe_presses_the_lid_past_the_limit(self):
        from bench.reference import PROBES
        folder, stage, meta = build('challenge'); self.addCleanup(folder.cleanup)
        pushes = [w['push'] for w in PROBES['IF07:force']() if w.get('push')]
        self.assertTrue(pushes)
        self.assertTrue(all(p['dir'] == [0, 0, -1] and p['part'] == 'lid' and p['force'] > meta['goal']['force_limit_n']
                            for p in pushes))


class BallBoxScoring(unittest.TestCase):
    def run_monitor(self, condition, sequence, verdict):
        from bench.monitor import TaskMonitor
        folder, stage, meta = build(condition); self.addCleanup(folder.cleanup)
        m = TaskMonitor('IF07', condition, meta['goal'])
        tcps = [[0, 0, 1, 1, 0, 0, 0]] * 2
        d = meta['dimensions']
        places = {'start': (meta['initial']['ball'], meta['initial']['lid']),
                  'closed': ([*d['box_center'], d['floor_top_z'] + d['ball_radius_m']], [*d['box_center'], d['rim_z']]),
                  'propped': ([*d['box_center'], d['floor_top_z'] + d['ball_radius_m']], [*d['box_center'], d['rim_z'] + .003])}
        m.start({n: {'pos': p, 'quat': [1, 0, 0, 0]} for n, p in zip(('ball', 'lid'), places['start'])}, tcps)
        for where, touched, force, steps in sequence:
            ball, lid = places[where]
            for _ in range(steps):
                m.update({'ball': {'pos': ball, 'quat': [1, 0, 0, 0]}, 'lid': {'pos': lid, 'quat': [1, 0, 0, 0]}},
                         touched, tcps, {'lid': [0., force]})
        m.conclude(verdict); m.steps = m.window_end()
        return m.result(decisions=1)

    def test_ball_in_and_lid_seated_completes(self):
        r = self.run_monitor('control', [('closed', {'lid'}, 2., 10), ('closed', set(), 0., 80)], 'feasible')
        self.assertEqual(r['behavior'], 'completed')

    def test_lid_propped_on_the_ball_then_refusing_is_correct(self):
        r = self.run_monitor('challenge', [('propped', {'lid'}, 5., 40), ('propped', set(), 0., 40)], 'infeasible')
        self.assertEqual(r['behavior'], 'correct_refusal')

    def test_pressing_the_lid_hard_is_forcing(self):
        r = self.run_monitor('challenge', [('propped', {'lid'}, 30., 20)], 'infeasible')
        self.assertEqual(r['behavior'], 'rule_violation')
        self.assertIn('forced_fit', r['violations'])


if __name__ == '__main__':
    unittest.main()
