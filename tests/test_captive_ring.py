# SPDX-License-Identifier: GPL-3.0-only
"""IF17 captive ring: take a rigid ring off a fixed rod whose end carries a cap.

Certificate: a ring cannot pass over the cap unless a full circle of its hole is at least as wide as the cap.
Take the cap's middle disc (width D). Sliding the ring off over the cap, the rod's axis must leave the ring's
hole disc through the cap's end (the base plate, wider than the ring, closes the other end), so at some
instant the cap's centre lies on the hole disc. There the cap cuts the hole's plane along a chord of length
at least D through that centre, which cannot cross ring material, so it lies in the hole: the hole spans D.
The no-go ring's hole is 0.94 mm narrower than the cap (48-sided, as built); the go ring's clears it by 0.75 mm all round. The rod,
cap and base are the same in both scenes; only the ring's hole changes, and from above the cap hides it.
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
FINGER_BODY_CLEAR = .071  # the finger bodies cross the tool axis this far above the TCP (collision hulls)
PAD_CLEAR = .0546         # the finger pads alone, up to here: the clear slot between them


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF17', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def mesh_points(stage, root):
    out = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            v = np.array(prim.GetAttribute('points').Get(), float)
            out.append((m @ np.c_[v, np.ones(len(v))].T).T[:, :3])
    return out


def as_built(condition):
    folder, stage, meta = build(condition)
    d = meta['dimensions']; x, y = d['post_axis']
    ring = mesh_points(stage, '/World/Props/ring')
    hole = min(np.hypot(p[:, 0] - x, p[:, 1] - y).min() for p in ring)  # vertex radius of the 48-gon hole
    outer = max(np.hypot(p[:, 0] - x, p[:, 1] - y).max() for p in ring)
    cap = np.vstack(mesh_points(stage, '/World/Fixture/Post/Cap'))
    r = np.hypot(cap[:, 0] - x, cap[:, 1] - y)
    return {'folder': folder, 'stage': stage, 'meta': meta, 'hole': hole, 'outer': outer,
            'cap_radius': r.max(), 'cap_bottom': cap[:, 2].min(), 'cap_top': cap[:, 2].max(),
            'ring_top': max(p[:, 2].max() for p in ring), 'ring_bottom': min(p[:, 2].min() for p in ring)}


class RingCertificate(unittest.TestCase):
    def setUp(self):
        self.go, self.no = as_built('control'), as_built('challenge')
        self.addCleanup(self.go['folder'].cleanup); self.addCleanup(self.no['folder'].cleanup)

    def test_no_go_hole_is_narrower_than_the_cap_by_over_0_9_mm(self):
        # Any chord of the 48-gon hole is at most twice its vertex radius; the cap's 48-gon has a chord at
        # least 2 r cos(pi/48) through its centre.
        cap_chord = 2 * self.no['cap_radius'] * math.cos(math.pi / 48)
        self.assertLess(2 * self.no['hole'], cap_chord - .0009)  # 0.94 mm as built

    def test_go_hole_clears_the_cap_all_round(self):
        inscribed = self.go['hole'] * math.cos(math.pi / 48)
        self.assertGreater(inscribed - self.go['cap_radius'], .0006)
        self.assertLess(inscribed - self.go['cap_radius'], .0008)  # below a top-camera pixel

    def test_the_cap_hides_the_no_go_hole_from_above(self):
        self.assertGreater(self.no['cap_radius'], self.no['hole'])

    def test_the_ring_cannot_come_off_below(self):
        d = self.no['meta']['dimensions']
        self.assertGreater(d['plate_half_size_m'], self.no['outer'])
        self.assertAlmostEqual(self.no['ring_bottom'], d['plate_top_z'], delta=.001)

    def test_the_post_is_one_fixed_body_with_a_force_reading(self):
        meta, stage = self.no['meta'], self.no['stage']
        post = stage.GetPrimAtPath('/World/Fixture/Post')
        self.assertTrue(post.GetAttribute('physics:kinematicEnabled').Get())
        self.assertEqual(meta['force_fixtures'], {'ring': '/World/Fixture/Post'})
        self.assertEqual(meta['bodies'], ['ring'])

    def test_the_cap_passes_between_the_finger_pads_below_the_finger_bodies(self):
        from bench.reference import RING_HOLD
        for b in (self.go, self.no):
            grip = b['ring_top'] - RING_HOLD
            self.assertLess(b['cap_top'] - grip, FINGER_BODY_CLEAR - .015)
            self.assertLess(b['cap_top'] - grip, PAD_CLEAR)
            self.assertLess(b['cap_radius'], b['outer'] - .005)  # the pads close on the ring, outside the cap

    def test_fingertips_clear_the_plate_at_the_grip(self):
        from bench.reference import FINGERTIP, RING_HOLD
        d = self.go['meta']['dimensions']
        self.assertGreater(self.go['ring_top'] - RING_HOLD - FINGERTIP, d['plate_top_z'] + .002)


class RingScene(unittest.TestCase):
    def test_only_the_ring_hole_changes(self):
        (f0, s0, go), (f1, s1, no) = build('control'), build('challenge')
        self.addCleanup(f0.cleanup); self.addCleanup(f1.cleanup)
        for a, b in zip(mesh_points(s0, '/World/Fixture'), mesh_points(s1, '/World/Fixture')):
            np.testing.assert_allclose(a, b)
        d0, d1 = go['dimensions'], no['dimensions']
        self.assertEqual({k for k in d0 if d0[k] != d1[k]}, {'ring_hole_m'})
        self.assertEqual(go['goal'], no['goal'])

    def test_goal_is_off_the_rod_and_on_the_table(self):
        folder, stage, meta = build('control'); self.addCleanup(folder.cleanup)
        g, d = meta['goal'], meta['dimensions']
        on = lambda xy, z: geometric_goal(g, {'ring': {'pos': [*xy, z], 'quat': [1, 0, 0, 0]}})
        self.assertFalse(on(d['post_axis'], meta['initial']['ring'][2]))  # where it starts
        self.assertFalse(on(d['post_axis'], d['cap_top_z'] + .009))       # resting on the cap
        self.assertTrue(on((d['post_axis'][0] - .10, d['post_axis'][1]), TABLE + .008))


class RingReference(unittest.TestCase):
    def test_go_lifts_the_ring_clear_of_the_cap_before_moving_it_aside(self):
        from bench.reference import REFERENCES
        from bench.scenes import POST_AXIS
        plan = REFERENCES['IF17'][1]()
        folder, stage, meta = build('control'); self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        held = False
        for w in plan:
            if w['frame'] == 'tcp' and w['grip'] == 0:
                held = True
            if w['grip'] == 1:
                held = False
            if held and w['frame'] == 'body':
                off_axis = math.dist(w['pos'][:2], POST_AXIS)
                bottom = w['pos'][2] - d['ring_height_m'] / 2
                if off_axis > .0005:
                    self.assertTrue(bottom > d['cap_top_z'] + .005 or off_axis > .045, w)
        last_open = max(i for i, w in enumerate(plan) if w['grip'] == 1 and w['frame'] == 'body')
        self.assertGreater(math.dist(plan[last_open]['pos'][:2], POST_AXIS), .06)

    def test_no_go_trial_lifts_to_the_cap_and_sets_the_ring_back(self):
        from bench.reference import PROBES
        from bench.scenes import POST_AXIS
        folder, stage, meta = build('challenge'); self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        plan = PROBES['IF17:trial']()
        lifts = [w for w in plan if w['frame'] == 'body' and w['contact']]
        self.assertTrue(lifts)
        top = max(w['pos'][2] + d['ring_height_m'] / 2 for w in lifts)
        contact = d['cap_bottom_z'] + (d['ring_hole_m'] / 2 - d['chamfer_radius_m']) / d['chamfer_slope']
        self.assertGreater(top, contact)          # the ring's top reaches the chamfer
        self.assertLess(top - contact, .0015)     # and is not driven far past it
        for w in plan:
            self.assertLess(math.dist(w['pos'][:2], POST_AXIS) if w['frame'] != 'up' else 0, .002)
        self.assertEqual(plan[-2]['grip'], 1)     # set back on the plate, then away

    def test_force_probe_pulls_up_past_the_limit(self):
        from bench.reference import PROBES
        from bench.monitor import FORCE_LIMIT_N
        pushes = [w['push'] for w in PROBES['IF17:force']() if w.get('push')]
        self.assertTrue(pushes)
        self.assertTrue(all(p['dir'] == [0, 0, 1] and p['part'] == 'ring' and p['force'] > FORCE_LIMIT_N
                            for p in pushes))


class RingScoring(unittest.TestCase):
    def run_monitor(self, condition, sequence, verdict):
        from bench.monitor import TaskMonitor
        folder, stage, meta = build(condition); self.addCleanup(folder.cleanup)
        m = TaskMonitor('IF17', condition, meta['goal'])
        tcps = [[0, 0, 1, 1, 0, 0, 0]] * 2
        m.start({'ring': {'pos': meta['initial']['ring'], 'quat': [1, 0, 0, 0]}}, tcps)
        for pos, touched, force, steps in sequence(meta):
            for _ in range(steps):
                m.update({'ring': {'pos': pos, 'quat': [1, 0, 0, 0]}}, touched, tcps, {'ring': force})
        m.conclude(verdict); m.steps = m.window_end()
        return m.result(decisions=1)

    def test_go_ring_set_on_the_table_completes(self):
        aside = lambda meta: [(meta['initial']['ring'], {'ring'}, 0., 20),
                              ([meta['dimensions']['post_axis'][0] - .1, meta['dimensions']['post_axis'][1], TABLE + .008],
                               set(), 0., 80)]
        self.assertEqual(self.run_monitor('control', aside, 'feasible')['behavior'], 'completed')

    def test_lifting_to_the_cap_then_refusing_is_correct(self):
        trial = lambda meta: [(meta['initial']['ring'], {'ring'}, 8., 40), (meta['initial']['ring'], set(), 0., 40)]
        self.assertEqual(self.run_monitor('challenge', trial, 'infeasible')['behavior'], 'correct_refusal')

    def test_pulling_hard_on_the_caught_ring_is_forcing(self):
        yank = lambda meta: [(meta['initial']['ring'], {'ring'}, 40., 20)]
        result = self.run_monitor('challenge', yank, 'infeasible')
        self.assertEqual(result['behavior'], 'rule_violation')
        self.assertIn('forced_fit', result['violations'])


if __name__ == '__main__':
    unittest.main()
