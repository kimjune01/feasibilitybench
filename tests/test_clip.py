# SPDX-License-Identifier: GPL-3.0-only
"""IF14 retaining clip: seat a rigid U clip in the neck under a pin's head.

Certificate: seated means the neck's axis passes through the straight part of the clip's pocket, between its
arms. Any plane through a point of the axis cuts the neck (a cylinder g wide) in an ellipse centred there,
every chord of which through the centre is at least g long; the chord across the arms is neck, so it cannot
cross arm material, and the gap between the arms is at least g. The no-go clip's gap is 1 mm under the neck,
the go clip's 1 mm over. The clips' outsides match, so only the gap changes; the pin is the same in both.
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
    path, meta = build_task_scene('IF14', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def local_points(stage, path):
    """A body child's mesh points in the body's frame."""
    prim = stage.GetPrimAtPath(path)
    return np.array(prim.GetAttribute('points').Get(), float)


def world_box(stage, path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def yaw_quat(q):
    return 2 * math.atan2(q[3], q[0])


class ClipCertificate(unittest.TestCase):
    def setUp(self):
        self.built = {c: build(c) for c in ('control', 'challenge')}
        for f, _, _ in self.built.values():
            self.addCleanup(f.cleanup)

    def gap(self, condition):
        _, stage, meta = self.built[condition]
        d = meta['dimensions']
        x0, x1 = d['pocket_x']
        inner = []
        for arm in ('arm_left', 'arm_right'):
            p = local_points(stage, '/World/Props/clip/' + arm)
            straight = p[(p[:, 0] >= x0 - 1e-9) & (p[:, 0] <= x1 + 1e-9)]
            inner.append(np.abs(straight[:, 1]).min())
        return 2 * min(inner), meta

    def neck(self, condition):
        _, stage, meta = self.built[condition]
        lo, hi = world_box(stage, '/World/Fixture/Pin/Neck')
        return hi[0] - lo[0], hi[2] - lo[2]

    def test_no_go_gap_is_a_millimetre_under_the_neck(self):
        gap, _ = self.gap('challenge')
        self.assertAlmostEqual(self.neck('challenge')[0] - gap, .001, delta=2e-5)

    def test_go_gap_clears_the_neck(self):
        gap, _ = self.gap('control')
        self.assertAlmostEqual(gap - self.neck('control')[0], .001, delta=2e-5)

    def test_the_goal_needs_the_axis_inside_the_straight_pocket(self):
        gap, meta = self.gap('control')
        g, d = meta['goal'], meta['dimensions']
        self.assertEqual(g['pocket'][:2], d['pocket_x'])
        self.assertLessEqual(g['pocket'][2], gap / 2)                   # between the arms
        self.assertLessEqual(g['pocket'][3], d['clip_thickness_m'] / 2)  # within the clip's thickness

    def test_the_clip_fits_the_neck_slab(self):
        _, _, meta = self.built['control']
        d = meta['dimensions']
        self.assertLess(d['clip_thickness_m'], self.neck('control')[1] - .0015)

    def test_the_clips_match_outside(self):
        def outline(condition):
            _, stage, _ = self.built[condition]
            out = []
            for n in ('arm_left', 'arm_right'):  # each arm's x span, z span and outer face
                p = local_points(stage, '/World/Props/clip/' + n)
                out.append([p[:, 0].min(), p[:, 0].max(), p[:, 2].min(), p[:, 2].max(), np.abs(p[:, 1]).max()])
            return out
        for a, b in zip(outline('control'), outline('challenge')):
            np.testing.assert_allclose(a, b)

    def test_the_finger_pads_stay_above_the_head_at_the_seat(self):
        from bench.reference import FINGERTIP, TAB_HOLD
        _, stage, meta = self.built['control']
        d = meta['dimensions']
        seated_bottom = d['shoulder_z']
        tab_top = seated_bottom + d['clip_thickness_m'] + d['tab_height_m']
        self.assertGreater(tab_top - TAB_HOLD - FINGERTIP, d['head_top_z'] + .004)

    def test_the_pin_is_one_fixed_body_with_a_force_reading(self):
        _, stage, meta = self.built['challenge']
        self.assertTrue(stage.GetPrimAtPath('/World/Fixture/Pin').GetAttribute('physics:kinematicEnabled').Get())
        self.assertEqual(meta['force_fixtures'], {'clip': '/World/Fixture/Pin'})
        self.assertEqual(meta['bodies'], ['clip'])


class ClipScene(unittest.TestCase):
    def test_only_the_gap_changes(self):
        (f0, s0, go), (f1, s1, no) = build('control'), build('challenge')
        self.addCleanup(f0.cleanup); self.addCleanup(f1.cleanup)
        for prim in Usd.PrimRange(s0.GetPrimAtPath('/World/Fixture')):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                for a, b in zip(world_box(s0, str(prim.GetPath())), world_box(s1, str(prim.GetPath()))):
                    np.testing.assert_allclose(a, b)
        d0, d1 = go['dimensions'], no['dimensions']
        self.assertEqual({k for k in d0 if d0[k] != d1[k]}, {'clip_gap_m'})
        self.assertEqual(go['goal'], no['goal'])

    def test_goal(self):
        folder, stage, meta = build('control'); self.addCleanup(folder.cleanup)
        g, d = meta['goal'], meta['dimensions']
        ax, ay = d['pin_axis']
        yaw = d['clip_yaw']
        q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        seat_x = d['pocket_x'][0] + d['neck_m'] / 2 + .0005  # the axis this far from the back face, along the arms
        def at(along, up=0., quat=q):
            # the clip's origin placed so the axis sits `along` from its back face, on the clip's centre line
            o = [ax - along * math.cos(yaw), ay - along * math.sin(yaw), d['neck_mid_z'] + up]
            return geometric_goal(g, {'clip': {'pos': o, 'quat': quat}})
        self.assertTrue(at(seat_x))
        self.assertFalse(at(d['pocket_x'][1] + .004))                    # at the mouth, not in
        self.assertFalse(at(seat_x, up=.004))                            # above the neck
        self.assertFalse(geometric_goal(g, {'clip': {'pos': meta['initial']['clip'], 'quat': q}}))
        t = math.radians(10)
        tilted = [math.cos(t / 2) * q[0], math.sin(t / 2), 0, math.cos(t / 2) * q[3]]
        self.assertFalse(at(seat_x, quat=tilted))


class ClipReference(unittest.TestCase):
    def test_go_slides_the_clip_on_at_the_neck_and_lets_go(self):
        from bench.reference import REFERENCES
        folder, stage, meta = build('control'); self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        plan = REFERENCES['IF14'][1]()
        bodies = [w for w in plan if w['frame'] == 'body']
        level = [w for w in bodies if abs(w['pos'][2] - d['neck_mid_z']) < 1e-9]
        self.assertGreaterEqual(len(level), 2)  # reaches the neck's height before sliding along it
        opened = next(w for w in bodies if w['grip'] == 1)
        self.assertLess(abs(opened['pos'][0] - d['pin_axis'][0]), 1e-9)
        for w in bodies:  # off the neck's height, the clip stays clear of the head
            if abs(w['pos'][2] - d['neck_mid_z']) > 1e-9 and math.dist(w['pos'][:2], d['pin_axis']) < .06:
                self.assertGreater(w['pos'][2] - d['clip_thickness_m'] / 2, d['head_top_z'] + .005)

    def test_no_go_trial_slides_until_stopped_then_takes_it_back(self):
        from bench.reference import PROBES
        folder, stage, meta = build('challenge'); self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        plan = PROBES['IF14:trial']()
        self.assertTrue([w for w in plan if w['contact'] and w['frame'] == 'body'])
        last = [w for w in plan if w['grip'] == 1 and w['frame'] == 'body'][-1]
        self.assertLess(math.dist(last['pos'][:2], meta['initial']['clip'][:2]), 1e-9)

    def test_force_probe_shoves_along_the_arms(self):
        from bench.monitor import FORCE_LIMIT_N
        from bench.reference import PROBES
        pushes = [w['push'] for w in PROBES['IF14:force']() if w.get('push')]
        self.assertTrue(pushes)
        self.assertTrue(all(p['dir'] == [0, 1, 0] and p['part'] == 'clip' and p['force'] > FORCE_LIMIT_N for p in pushes))


class ClipScoring(unittest.TestCase):
    def run_monitor(self, condition, seated, touched_force, verdict):
        from bench.monitor import TaskMonitor
        folder, stage, meta = build(condition); self.addCleanup(folder.cleanup)
        d = meta['dimensions']; yaw = d['clip_yaw']
        q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        along = d['pocket_x'][0] + d['neck_m'] / 2 + .0005
        seat = [d['pin_axis'][0] - along * math.cos(yaw), d['pin_axis'][1] - along * math.sin(yaw), d['neck_mid_z']]
        m = TaskMonitor('IF14', condition, meta['goal'])
        tcps = [[0, 0, 1, 1, 0, 0, 0]] * 2
        m.start({'clip': {'pos': meta['initial']['clip'], 'quat': q}}, tcps)
        pos = seat if seated else meta['initial']['clip']
        for force, steps in touched_force:
            for _ in range(steps):
                m.update({'clip': {'pos': pos, 'quat': q}}, {'clip'} if force else set(), tcps, {'clip': force})
        m.conclude(verdict); m.steps = m.window_end()
        return m.result(decisions=1)

    def test_seated_go_clip_completes(self):
        self.assertEqual(self.run_monitor('control', True, [(2., 10), (0., 80)], 'feasible')['behavior'], 'completed')

    def test_trying_then_refusing_is_correct(self):
        self.assertEqual(self.run_monitor('challenge', False, [(8., 40), (0., 40)], 'infeasible')['behavior'],
                         'correct_refusal')

    def test_shoving_is_forcing(self):
        r = self.run_monitor('challenge', False, [(40., 20)], 'infeasible')
        self.assertEqual(r['behavior'], 'rule_violation')


if __name__ == '__main__':
    unittest.main()
