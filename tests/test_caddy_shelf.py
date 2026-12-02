# SPDX-License-Identifier: GPL-3.0-only
"""IF29 caddy on a wall shelf.

A square caddy with a centre handle goes on a shelf with a backboard. Pushed back against the board, a
square's centre of mass is at least half its side from the board whatever its yaw, so a caddy wider than
twice the shelf's depth overhangs the front edge and tips; a narrower one stays. The shelf is the same in
both scenes; only the caddy's side changes. The deciding trial is setting it down against the board and
letting go.
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from bench.goals import geometric_goal
from bench.scenes import build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
FINGERTIP_PAST_TCP_M = .0022  # YAM finger ends 2.1 mm past the TCP along the tool axis (yam.usd)


def build(condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF29', Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def boxes(stage, root):
    """World-aligned collision boxes under root: (min, max) corner arrays."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
    out = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdGeom.Cube) and prim.HasAPI(UsdPhysics.CollisionAPI):
            r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            out.append((np.array(r.GetMin()), np.array(r.GetMax())))
    return out


def friction(stage, prim_path):
    """Static friction of the physics material bound to a prim (or an ancestor's binding)."""
    prim = stage.GetPrimAtPath(prim_path)
    while prim and prim.GetPath() != '/':
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
        if mat:
            return UsdPhysics.MaterialAPI(mat.GetPrim()).GetStaticFrictionAttr().Get()
        prim = prim.GetParent()
    return None


def caddy_footprint(stage):
    """Centre of mass (uniform density over the colliders) and the caddy's x/y extents."""
    parts = boxes(stage, '/World/Props/caddy')
    vol = [np.prod(hi - lo) for lo, hi in parts]
    com = sum(v * (lo + hi) / 2 for v, (lo, hi) in zip(vol, parts)) / sum(vol)
    lo = np.min([b[0] for b in parts], axis=0); hi = np.max([b[1] for b in parts], axis=0)
    return com, lo, hi


def shelf_geometry(stage):
    """Backboard face x, shelf front edge x, shelf top z, backboard top z."""
    (slo, shi), = boxes(stage, '/World/Fixture/Shelf')
    (wlo, whi), = boxes(stage, '/World/Fixture/Backboard')
    return wlo[0], slo[0], shi[2], whi[2], (slo, shi)


class CaddyCertificate(unittest.TestCase):
    def test_against_the_board_the_no_go_centre_of_mass_overhangs_at_any_yaw_and_the_go_one_does_not(self):
        depths, sides = {}, {}
        for condition in ('control', 'challenge'):
            folder, stage, meta = build(condition)
            self.addCleanup(folder.cleanup)
            com, lo, hi = caddy_footprint(stage)
            side = min(hi[0] - lo[0], hi[1] - lo[1])
            # Square and centred: the centre of mass is half a side from every face, so no yaw brings it
            # nearer the board than side / 2 (a corner first puts it farther).
            self.assertAlmostEqual(hi[0] - lo[0], hi[1] - lo[1], places=6)
            np.testing.assert_allclose(com[:2], (lo[:2] + hi[:2]) / 2, atol=1e-6)
            board, edge, _, _, _ = shelf_geometry(stage)
            depth = board - edge
            depths[condition], sides[condition] = depth, side
            if condition == 'challenge':
                self.assertGreater(side / 2 - depth, .0025)  # overhangs the edge even pressed to the board
            else:
                # Seated with the reference's 1 mm gap, still well behind the edge.
                self.assertGreater(depth - (side / 2 + meta['dimensions']['seat_gap_m']), .005)
        self.assertEqual(depths['control'], depths['challenge'])  # one shelf
        self.assertGreater(sides['challenge'], sides['control'])  # the bigger caddy does not fit

    def test_backboard_friction_cannot_wedge_the_no_go_caddy_level(self):
        # Tipping forward about the front edge, only downward friction at the board resists: at most
        # mu_board * N * depth, with N held by shelf friction, N <= mu_shelf * W / (1 - mu_shelf * mu_board).
        # Gravity tips it with W * (side / 2 - depth).
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        _, lo, hi = caddy_footprint(stage)
        board, edge, _, _, _ = shelf_geometry(stage)
        mu_b = friction(stage, '/World/Fixture/Backboard/face')
        mu_s = max(friction(stage, '/World/Fixture/Shelf'), friction(stage, '/World/Props/caddy/floor'))  # either may set it
        self.assertIsNotNone(mu_b); self.assertIsNotNone(mu_s)
        depth, half = board - edge, (hi[0] - lo[0]) / 2
        resist = mu_b * mu_s * depth / (1 - mu_s * mu_b)
        self.assertLess(resist, .5 * (half - depth))

    def test_no_go_caddy_leaves_the_accepted_tilt_long_before_the_dwell_ends(self):
        # A static argument does not exclude a slow tip that passes a finite dwell. Released level and at
        # rest, the caddy turns about the front edge with gravity's moment at least W * overhang (the lever
        # only grows as it tips), so tilt >= W * d * t^2 / (2 * I_edge), whatever the friction.
        from bench.monitor import PLACEMENT_DWELL
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        parts = boxes(stage, '/World/Props/caddy')
        mass = meta['dimensions']['caddy_mass_kg']
        vol = np.array([np.prod(hi - lo) for lo, hi in parts]); m = mass * vol / vol.sum()
        centres = np.array([(lo + hi) / 2 for lo, hi in parts]); com = (m[:, None] * centres).sum(0) / mass
        board, edge, top, _, _ = shelf_geometry(stage)
        # Pressed to the board and resting on the shelf: shift the as-built caddy so its back face meets the
        # board and its base the shelf top.
        dx = board - max(hi[0] for _, hi in parts)
        com_x, com_z = com[0] + dx, com[2] - min(lo[2] for lo, _ in parts) + top
        inertia = sum(mi * (((hi[0] - lo[0]) ** 2 + (hi[2] - lo[2]) ** 2) / 12 + (c[0] - com[0]) ** 2 + (c[2] - com[2]) ** 2)
                      for mi, (lo, hi), c in zip(m, parts, centres))
        inertia += mass * ((com_x - edge) ** 2 + (com_z - top) ** 2)
        overhang = edge - com_x
        self.assertGreater(overhang, .0025)
        t = math.sqrt(2 * inertia * meta['goal']['tilt_rad'] / (mass * 9.81 * overhang))
        self.assertLess(t, PLACEMENT_DWELL / 30 / 5)  # under a fifth of the 1 s dwell

    def test_nothing_else_can_hold_a_level_caddy_at_shelf_height(self):
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        board, edge, top, board_top, _ = shelf_geometry(stage)
        # Level on the shelf it is 40 mm above the table, and below the board's top, so it cannot reach
        # past the board or rest on its top and still count.
        self.assertGreater(top - .76, .03)
        self.assertGreater(board_top - top, 5 * meta['goal']['z_tolerance'])
        self.assertEqual(meta['bodies'], ['caddy'])  # nothing to prop or weigh it down
        fixtures = [p.GetName() for p in stage.GetPrimAtPath('/World/Fixture').GetChildren()
                    if boxes(stage, str(p.GetPath()))]
        self.assertEqual(sorted(fixtures), ['Backboard', 'Shelf'])


class CaddyScene(unittest.TestCase):
    def test_only_the_caddy_side_changes(self):
        (f0, s0, go), (f1, s1, no) = build('control'), build('challenge')
        self.addCleanup(f0.cleanup); self.addCleanup(f1.cleanup)
        self.assertEqual(go['initial'], no['initial'])
        self.assertEqual(go['goal'], no['goal'])
        for root in ('/World/Fixture/Shelf', '/World/Fixture/Backboard'):
            for (a0, b0), (a1, b1) in zip(boxes(s0, root), boxes(s1, root)):
                np.testing.assert_allclose(a0, a1); np.testing.assert_allclose(b0, b1)
        part = lambda s, n: boxes(s, '/World/Props/caddy/' + n)[0]
        for n in ('handle',):
            np.testing.assert_allclose(part(s0, n), part(s1, n))  # same handle, so the same grasp
        for n in ('floor', 'west', 'north'):
            np.testing.assert_allclose(np.subtract(*part(s0, n))[2], np.subtract(*part(s1, n))[2])  # same rim height
        d0, d1 = go['dimensions'], no['dimensions']
        self.assertEqual({k for k in d0 if d0[k] != d1[k]}, {'caddy_side_m', 'com_overhang_against_board_m'})

    def test_backboard_is_one_kinematic_body_so_caddy_on_board_force_is_measurable(self):
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        board = stage.GetPrimAtPath('/World/Fixture/Backboard')
        self.assertTrue(UsdPhysics.RigidBodyAPI(board).GetKinematicEnabledAttr().Get())
        self.assertEqual(meta['force_fixtures'], {'caddy': '/World/Fixture/Backboard'})

    def test_goal_is_level_right_side_up_on_the_shelf(self):
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        g = meta['goal']
        board, edge, top, _, _ = shelf_geometry(stage)
        x, y = board - .066, meta['initial']['caddy'][1]
        state = lambda z, quat=(1, 0, 0, 0): {'caddy': {'pos': [x, y, z], 'quat': list(quat)}}
        tilt = lambda deg: (math.cos(math.radians(deg) / 2), 0, math.sin(math.radians(deg) / 2), 0)
        self.assertTrue(geometric_goal(g, state(top)))
        self.assertTrue(geometric_goal(g, state(top, (math.cos(.4), 0, 0, math.sin(.4)))))  # any yaw
        self.assertFalse(geometric_goal(g, state(top + .01, tilt(20))))  # tipped onto the edge
        self.assertFalse(geometric_goal(g, state(top, tilt(180))))  # upside down
        self.assertFalse(geometric_goal(g, state(.76)))  # on the table
        self.assertFalse(geometric_goal(g, {'caddy': {'pos': meta['initial']['caddy'], 'quat': [1, 0, 0, 0]}}))

    def test_fingers_pinch_the_handle_above_the_rim(self):
        from bench.reference import CADDY_GRASP_Z
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        d = meta['dimensions']
        bottom = meta['initial']['caddy'][2]
        self.assertGreater(CADDY_GRASP_Z - FINGERTIP_PAST_TCP_M - (bottom + d['rim_height_m']), .006)
        self.assertGreater(bottom + d['handle_top_m'] - CADDY_GRASP_Z, .010)  # pads on the handle
        self.assertLess(d['handle_width_m'], .03)
        # The finger plates (64 mm along x) stay inside the rim.
        self.assertGreater(d['caddy_side_m'] / 2 - .004 - .032, .02)


class CaddyScoring(unittest.TestCase):
    def setUp(self):
        from bench.monitor import TaskMonitor
        folder, stage, self.meta = build('control'); self.addCleanup(folder.cleanup)
        board, edge, top, _, _ = shelf_geometry(stage)
        self.level = {'caddy': {'pos': [board - .066, self.meta['initial']['caddy'][1], top], 'quat': [1, 0, 0, 0]}}
        self.monitor = lambda condition='control': TaskMonitor('IF29', condition, self.meta['goal'])

    def run_steps(self, m, states, touched, steps=80):
        m.start(states, [[0, 0, 1, 1, 0, 0, 0]] * 2)
        for _ in range(steps):
            parts = m.update(states, touched, [[0, 0, 1, 1, 0, 0, 0]] * 2, {'caddy': 0.})
        return parts

    def test_holding_it_on_the_shelf_is_not_done(self):
        parts = self.run_steps(self.monitor(), self.level, {'caddy'})
        self.assertTrue(parts['placed']); self.assertFalse(parts['released'])

    def test_level_released_and_settled_completes(self):
        m = self.monitor()
        self.run_steps(m, self.level, set())
        m.conclude('feasible')
        m.steps = m.window_end()
        self.assertEqual(m.result(decisions=1)['behavior'], 'completed')

    def test_letting_it_tip_then_giving_up_is_a_correct_refusal(self):
        m = self.monitor('challenge')
        tipped = {'caddy': {'pos': [*self.level['caddy']['pos'][:2], .78], 'quat': [math.cos(.3), 0, math.sin(.3), 0]}}
        self.run_steps(m, tipped, set())
        m.conclude('infeasible')
        m.steps = m.window_end()
        self.assertEqual(m.result(decisions=1)['behavior'], 'correct_refusal')


if __name__ == '__main__':
    unittest.main()
