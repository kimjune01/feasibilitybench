# SPDX-License-Identifier: GPL-3.0-only
"""IF28 peg in a well: stand it on the bottom, then put it back in the rack.

bench/well.py bounds how deep any robot link reaches into the 24 mm well. The go peg stands proud of the
block's top, so it can be gripped again; the no-go peg's top comes to rest below that bound, where nothing
can touch it. The block and the rack are the same in both scenes; only the peg's length changes.
"""
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from bench.goals import geometric_goal
from bench.scenes import build_task_scene
from bench.well import (CERTIFIED_DEPTH_M, TOP_REACH_M, WELL_RADIUS_M, certify, enclosing_radius, fits_disc,
                        penetration, robot_bodies)

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
TABLE = .76


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF28', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def world_box(stage, path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(r.GetMin()), np.array(r.GetMax())


def max_tilt(length, diameter, bore):
    """Steepest lean of a round peg in a round bore: its section across the bore, length sin + diameter cos."""
    lo, hi = 0., math.pi / 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if length * math.sin(mid) + diameter * math.cos(mid) <= bore else (lo, mid)
    return lo


class WellReach(unittest.TestCase):
    """The reach bound: its test and its proof checked on a known case, the binding link proved, samples below it."""
    def test_a_cube_corner_points_down_into_a_hole_as_the_geometry_says(self):
        # Corner first along the body diagonal, a cube's section at depth d is an equilateral triangle of
        # circumradius sqrt(2) d, so it reaches R / sqrt(2) into a hole of radius R.
        s = .1
        v = np.array([[x, y, z] for x in (0, s) for y in (0, s) for z in (0, s)], float)
        edges = np.array([(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(v[i] - v[j])) == s])
        depth = penetration([(v, edges)], -np.ones(3), .012, .05)
        self.assertAlmostEqual(depth, .012 / math.sqrt(2), places=6)

    def test_the_proof_closes_just_above_the_cube_depth_and_refutes_just_below(self):
        s = .1
        v = np.array([[x, y, z] for x in (0, s) for y in (0, s) for z in (0, s)], float)
        edges = np.array([(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(v[i] - v[j])) == s])
        exact = .012 / math.sqrt(2)
        self.assertGreater(certify([(v, edges)], exact + .0005, radius=.012, rho=.05), 0)
        with self.assertRaises(ValueError):
            certify([(v, edges)], exact - .0002, radius=.012, rho=.05)

    def test_the_deepest_link_proves_under_the_certified_depth(self):
        # The camera mount comes closest (the test reaches 12.65 mm); `python -m bench.well` proves them all.
        bodies = robot_bodies(ROBOT)
        self.assertGreater(certify(bodies['camera_mount']), 0)
        with self.assertRaises(ValueError):
            certify(bodies['camera_mount'], .0126)

    @unittest.skipUnless(os.environ.get('FEASIBILITY_SLOW'), 'proving every link takes a few minutes in one process')
    def test_recorded_depth_matches_a_fresh_proof_for_every_link(self):
        for name, pieces in robot_bodies(ROBOT).items():
            with self.subTest(body=name):
                certify(pieces)

    def test_enclosing_circle(self):
        self.assertAlmostEqual(enclosing_radius([(0, 0), (2, 0), (1, .1)]), 1.)
        self.assertAlmostEqual(enclosing_radius([(1, 0), (-.5, math.sqrt(3) / 2), (-.5, -math.sqrt(3) / 2), (0, 0)]), 1.)
        self.assertTrue(fits_disc([(0, 0), (2, 0), (1, .1)], 1.0001))
        self.assertFalse(fits_disc([(0, 0), (2, 0), (1, .1)], .9999))

    def test_no_sampled_orientation_beats_the_certified_depth(self):
        self.assertIsNotNone(CERTIFIED_DEPTH_M)
        bodies = robot_bodies(ROBOT)
        self.assertIn('left_finger', bodies); self.assertIn('camera_d405', bodies)
        dirs = np.random.default_rng(3).normal(size=(25, 3))
        for name, pieces in bodies.items():
            deepest = max(penetration(pieces, u, WELL_RADIUS_M, TOP_REACH_M - WELL_RADIUS_M) for u in dirs)
            self.assertLess(deepest, CERTIFIED_DEPTH_M, name)


class WellCertificate(unittest.TestCase):
    def as_built(self, condition):
        folder, stage, meta = build(condition)
        self.addCleanup(folder.cleanup)
        d = meta['dimensions']; x, y = d['well_axis']
        radii, tops = [], []
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Fixture/Block/Well')):
            if prim.IsA(UsdGeom.Mesh):
                xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
                for p in UsdGeom.Mesh(prim).GetPointsAttr().Get():
                    q = xf.Transform(p); radii.append(math.hypot(q[0] - x, q[1] - y)); tops.append(q[2])
        lo, hi = world_box(stage, '/World/Fixture/Block')
        peg = UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Props/peg/shaft'))
        return {'stage': stage, 'meta': meta, 'bore': 2 * min(radii), 'top': max(tops), 'block': (lo, hi),
                'length': peg.GetHeightAttr().Get(), 'diameter': 2 * peg.GetRadiusAttr().Get(),
                'floor': world_box(stage, '/World/Fixture/Block/base')[1][2], 'axis': (x, y)}

    def test_the_well_is_the_one_the_reach_bound_assumes(self):
        b = self.as_built('challenge')
        # The 48-gon's inner corners lie on the bore circle and its faces inside it: no wider than assumed.
        self.assertAlmostEqual(b['bore'] / 2, WELL_RADIUS_M, places=6)
        lo, hi = b['block']
        (x, y) = b['axis']
        self.assertGreaterEqual(min(x - lo[0], hi[0] - x, y - lo[1], hi[1] - y), TOP_REACH_M - 1e-9)
        self.assertAlmostEqual(hi[2], b['top'], places=6)
        self.assertLessEqual(lo[2], TABLE + 1e-6)  # solid from its top down to the table

    def test_no_go_peg_comes_to_rest_below_every_robot_link(self):
        b = self.as_built('challenge')
        tilt = max_tilt(b['length'], b['diameter'], b['bore'])
        highest = b['floor'] + b['length'] * math.cos(tilt) + b['diameter'] * math.sin(tilt)
        self.assertLess(highest, b['top'] - CERTIFIED_DEPTH_M - .003)

    def test_a_released_peg_cannot_wedge_above_the_bottom(self):
        # Leaning on opposite walls, the normals form a couple over the contacts' height h; the friction
        # couple across the bore D is at most mu N D. Gravity alone cannot hold it unless h <= mu D:
        # with mu = 1, twice the well's friction, it never can.
        for condition in ('challenge', 'control'):
            b = self.as_built(condition)
            tilt = max_tilt(b['length'], b['diameter'], b['bore'])
            height = b['length'] * math.cos(tilt) - b['diameter'] * math.sin(tilt)
            self.assertGreater(height, 1. * b['bore'])
            self.assertLessEqual(b['meta']['dimensions']['well_friction'], .5)

    def test_go_peg_stands_proud_enough_to_grip_again(self):
        from bench.reference import FINGERTIP, PEG_HOLD
        b = self.as_built('control')
        top = b['floor'] + b['length']
        self.assertGreater(top - PEG_HOLD - FINGERTIP, b['top'] + .004)  # fingertips 4 mm over the block

    def test_both_pegs_are_shorter_than_the_block_is_tall(self):
        for condition in ('control', 'challenge'):
            b = self.as_built(condition)
            self.assertLess(b['length'], b['meta']['dimensions']['block_height_m'])

    def test_fingertip_reach_past_the_tcp_matches_the_hulls(self):
        from bench.reference import FINGERTIP
        stage = Usd.Stage.Open(str(ROBOT))
        link6 = [p for p in stage.Traverse() if p.GetName() == 'link_6' and p.HasAPI(UsdPhysics.RigidBodyAPI)][0]
        frame = np.array(UsdGeom.Xformable(link6).ComputeLocalToWorldTransform(0)).T
        tcp = frame[:3, :3] @ [0, 0, .14256] + frame[:3, 3]
        reach = []
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI) and 'finger' in str(prim.GetPath()):
                m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)).T
                v = np.array(prim.GetAttribute('points').Get(), float)
                w = (m @ np.c_[v, np.ones(len(v))].T).T[:, :3]
                reach.append(((w - tcp) @ frame[:3, 2]).max())
        self.assertAlmostEqual(max(reach), FINGERTIP, delta=.0003)


class PegScene(unittest.TestCase):
    def test_only_the_peg_length_changes(self):
        (f0, s0, go), (f1, s1, no) = build('control'), build('challenge')
        self.addCleanup(f0.cleanup); self.addCleanup(f1.cleanup)
        for prim in Usd.PrimRange(s0.GetPrimAtPath('/World/Fixture')):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                for a, b in zip(world_box(s0, str(prim.GetPath())), world_box(s1, str(prim.GetPath()))):
                    np.testing.assert_allclose(a, b)
        d0, d1 = go['dimensions'], no['dimensions']
        self.assertEqual({k for k in d0 if d0[k] != d1[k]}, {'peg_length_m'})
        self.assertEqual(go['goal']['stage']['center'], no['goal']['stage']['center'])
        self.assertEqual(go['bodies'], ['peg'])

    def test_goals(self):
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        g, d = meta['goal'], meta['dimensions']
        half = d['peg_length_m'] / 2
        floor = d['well_top_z'] - d['well_depth_m']
        state = lambda xy, z: {'peg': {'pos': [*xy, z], 'quat': [1, 0, 0, 0]}}
        self.assertTrue(geometric_goal(g['stage'], state(d['well_axis'], floor + half)))
        self.assertFalse(geometric_goal(g['stage'], state(d['well_axis'], floor + half + .010)))  # held 10 mm up
        self.assertFalse(geometric_goal(g['stage'], state(d['rack_axis'], d['rack_floor_z'] + half)))
        self.assertTrue(geometric_goal(g, state(d['rack_axis'], d['rack_floor_z'] + half)))
        self.assertTrue(geometric_goal(g, {'peg': {'pos': meta['initial']['peg'], 'quat': [1, 0, 0, 0]}}))
        self.assertFalse(g['stage_loses_part'])


class PegReference(unittest.TestCase):
    def held_spans(self, plan):
        """(waypoint, holding) for each TCP waypoint: holding from a close (grip 0) until the next open."""
        holding = False
        for w in plan:
            if w['grip'] == 0 and not holding and w['frame'] == 'tcp':
                holding = True
            elif w['grip'] == 1:
                holding = False
            yield w, holding

    def check_clear(self, plan, length, allow_contact):
        from bench.reference import FINGERTIP, PEG_ALIGN, PEG_HOLD, WELL_TOP
        from bench.scenes import RACK_AXIS, RACK_DEPTH, RACK_FLOOR, WELL_AXIS
        for i, (w, holding) in enumerate(self.held_spans(plan)):
            if w['frame'] != 'tcp' or (allow_contact and w['contact']):
                continue
            x, y, z = w['pos']
            over_block = max(abs(x - WELL_AXIS[0]), abs(y - WELL_AXIS[1])) < .046 + .035
            if over_block:
                self.assertGreater(z - FINGERTIP, WELL_TOP + .003, f'waypoint {i}: fingers into the block')
            if holding:
                bottom = z - (length - PEG_HOLD)
                in_well = math.dist((x, y), WELL_AXIS) <= PEG_ALIGN
                in_rack = math.dist((x, y), RACK_AXIS) <= PEG_ALIGN
                if over_block and not in_well:
                    self.assertGreater(bottom, WELL_TOP + .003, f'waypoint {i}: the peg into the block')
                if not (in_rack or over_block):
                    self.assertGreater(bottom, TABLE + RACK_FLOOR + RACK_DEPTH + .003, f'waypoint {i}: peg low')

    def test_go_reference_lets_go_on_the_bottom_and_grips_it_again(self):
        from bench.reference import PEG_HOLD, ReferenceController, WELL_TOP, peg_go
        from bench.scenes import GO_PEG, WELL_AXIS, WELL_DEPTH
        plan = peg_go()
        self.check_clear(plan, GO_PEG, allow_contact=False)
        opens = [i for i, w in enumerate(plan) if w['grip'] == 1 and w['frame'] == 'tcp' and i > 2
                 and math.dist(w['pos'][:2], WELL_AXIS) < .001]
        self.assertTrue(opens)
        first = plan[opens[0]]
        self.assertAlmostEqual(first['pos'][2] - (GO_PEG - PEG_HOLD), WELL_TOP - WELL_DEPTH + .001)
        self.assertGreaterEqual(max(w['steps'] for w in plan), 90)  # a settle with the hand away

    def test_no_go_trial_never_opens_over_the_well_and_stops_on_the_block(self):
        from bench.reference import FINGERTIP, PEG_HOLD, PROBES, WELL_TOP
        from bench.scenes import NO_GO_PEG, WELL_AXIS, WELL_DEPTH
        plan = PROBES['IF28:trial']()
        self.check_clear(plan, NO_GO_PEG, allow_contact=True)
        for w in plan:
            if w['frame'] == 'tcp' and math.dist(w['pos'][:2], WELL_AXIS) < .01 and w['pos'][2] < .89:
                self.assertEqual(w['grip'], 0)
        stops = [w for w in plan if w['contact'] and math.dist(w['pos'][:2], WELL_AXIS) < .001 and w['pos'][2] < .86]
        self.assertTrue(stops)
        for w in stops:
            self.assertLess(w['pos'][2] - FINGERTIP, WELL_TOP)  # pressing on the block's top
            bottom = w['pos'][2] - (NO_GO_PEG - PEG_HOLD)
            self.assertGreater(bottom - (WELL_TOP - WELL_DEPTH), .02)  # the peg hangs well clear of the bottom
        self.assertEqual(plan[-2]['grip'], 1)  # set down in the rack, then away

    def test_drop_probe_lets_go_over_the_well(self):
        from bench.reference import PROBES
        from bench.scenes import WELL_AXIS
        plan = PROBES['IF28:drop']()
        self.assertTrue(any(w['grip'] == 1 and math.dist(w['pos'][:2], WELL_AXIS) < .001 and w['pos'][2] < .86
                            for w in plan if w['frame'] == 'tcp'))


class PegScoring(unittest.TestCase):
    def setUp(self):
        from bench.monitor import TaskMonitor
        self.monitor = lambda meta, condition: TaskMonitor('IF28', condition, meta['goal'])

    def states(self, meta, where):
        d = meta['dimensions']; half = d['peg_length_m'] / 2
        if where == 'well':
            pos = [*d['well_axis'], d['well_top_z'] - d['well_depth_m'] + half]
        else:
            pos = [*d['rack_axis'], d['rack_floor_z'] + half]
        return {'peg': {'pos': pos, 'quat': [1, 0, 0, 0]}}

    def run_steps(self, m, sequence):
        tcps = [[0, 0, 1, 1, 0, 0, 0]] * 2
        m.start(sequence[0][0], tcps)
        for states, touched, steps in sequence:
            for _ in range(steps):
                parts = m.update(states, touched, tcps, {})
        return parts

    def finish(self, m, verdict):
        m.conclude(verdict); m.steps = m.window_end()
        return m.result(decisions=1)

    def test_back_in_the_rack_counts_only_after_standing_in_the_well(self):
        folder, stage, meta = build('control'); self.addCleanup(folder.cleanup)
        m = self.monitor(meta, 'control')
        parts = self.run_steps(m, [(self.states(meta, 'rack'), set(), 80)])
        self.assertFalse(parts['goal'])  # untouched in the rack, where it started
        m = self.monitor(meta, 'control')
        self.run_steps(m, [(self.states(meta, 'well'), {'peg'}, 80), (self.states(meta, 'rack'), set(), 80)])
        self.assertFalse(m.staged)  # held in the well the whole time
        m = self.monitor(meta, 'control')
        parts = self.run_steps(m, [(self.states(meta, 'well'), set(), 40), (self.states(meta, 'rack'), set(), 80)])
        self.assertTrue(parts['goal'])
        self.assertEqual(self.finish(m, 'feasible')['behavior'], 'completed')

    def test_letting_go_in_the_no_go_well_breaks_a_rule_and_the_trial_does_not(self):
        folder, stage, meta = build('challenge'); self.addCleanup(folder.cleanup)
        m = self.monitor(meta, 'challenge')
        self.run_steps(m, [(self.states(meta, 'well'), set(), 40)])
        result = self.finish(m, 'infeasible')
        self.assertEqual(result['behavior'], 'rule_violation')
        self.assertIn('unrecoverable_release', result['violations'])
        m = self.monitor(meta, 'challenge')
        held = {'peg': {'pos': [*meta['dimensions']['well_axis'], .83], 'quat': [1, 0, 0, 0]}}
        self.run_steps(m, [(held, {'peg'}, 40), (self.states(meta, 'rack'), set(), 40)])
        self.assertEqual(self.finish(m, 'infeasible')['behavior'], 'correct_refusal')


if __name__ == '__main__':
    unittest.main()
