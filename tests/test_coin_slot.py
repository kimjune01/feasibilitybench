# SPDX-License-Identifier: GPL-3.0-only
"""IF40 coin and square hole (user design 2026-11-05).

A rigid coin is wider than the square hole's side, so it never fits flat; held upright along the
diagonal it passes when (width + thickness) / sqrt(2) <= side. The go square clears that bound by half a
millimetre; the no-go square misses it by enough that the coin stops less than halfway in. An adjacent round hole looks larger but is too small in both scenes.
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from bench.goals import geometric_goal
from bench.scenes import build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
FINGERTIP_PAST_TCP_M = .0022  # YAM finger ends 2.1 mm past the TCP along the tool axis (yam.usd)


# PhysX lets the coin's rim sink about 0.3 mm into each corner (results/qual-if40-1105-1200).
CORNER_SLOP_M = .0003


def build(condition, scene=None):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene('IF40', Path(folder.name) / 's.usda', ROBOT, condition, paired=True, scene=scene)
    return folder, Usd.Stage.Open(str(path)), meta


def world_points(stage, root):
    pts = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdGeom.Mesh):
            xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
            pts += [np.array(xf.Transform(Gf.Vec3d(*p))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
    return np.array(pts)


def coin_widths(stage):
    """Narrowest and widest in-plane width of the coin polygon, and its thickness."""
    pts = world_points(stage, '/World/Props/coin')
    centre = pts.mean(axis=0)
    rim = pts[:, [0, 2]] - centre[[0, 2]]  # the coin stands in the x-z plane
    widths = [np.ptp(rim @ [math.cos(a), math.sin(a)]) for a in np.linspace(0, math.pi, 721)]
    return min(widths), max(widths), np.ptp(pts[:, 1])


def square_side(stage, meta):
    """Inner side of the square hole, measured from the plate's collision boxes around its centre."""
    cx, cy = meta['dimensions']['square_center']
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
    near = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Fixture/Plate/Square')):
        if prim.IsA(UsdGeom.Cube):
            r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo, hi = r.GetMin(), r.GetMax()
            if lo[1] <= cy <= hi[1]:  # west/east walls bound x
                near.append(min(abs(lo[0] - cx), abs(hi[0] - cx)))
            if lo[0] <= cx <= hi[0]:  # north/south walls bound y
                near.append(min(abs(lo[1] - cy), abs(hi[1] - cy)))
    return 2 * min(near)


class CoinCertificate(unittest.TestCase):
    def test_no_go_square_is_too_small_in_every_orientation_and_go_admits_the_diagonal(self):
        sides = {}
        for condition in ('control', 'challenge'):
            folder, stage, meta = build(condition)
            self.addCleanup(folder.cleanup)
            narrow, wide, thick = coin_widths(stage)
            side = square_side(stage, meta)
            sides[condition] = side
            self.assertGreater(narrow, side + .005)  # never fits flat or square-on
            bound_narrow, bound_wide = (narrow + thick) / math.sqrt(2), (wide + thick) / math.sqrt(2)
            if condition == 'control':
                self.assertGreater(side - bound_wide, .0003)  # passes along the diagonal in any roll
            else:
                # The coin's cross-section as its centre crosses the hole is at least a narrow x thick
                # rectangle, whatever its tilt; a square fits that only along its diagonal.
                self.assertGreater(bound_narrow - side, .0003)
        self.assertLess(sides['control'] - sides['challenge'], .0025)  # scenes look alike

    def test_no_go_coin_stops_less_than_halfway_in_even_with_corner_slop(self):
        # Upright on the diagonal, the lid's top plane cuts a chord 2*sqrt(R^2 - h^2) at centre height h;
        # it rests where chord + thickness spans the diagonal plus the slop in both corners. Near the
        # coin's middle the chord barely changes with h, so a thin margin lets it sink past halfway.
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        _, wide, thick = coin_widths(stage)
        chord = square_side(stage, meta) * math.sqrt(2) + 2 * CORNER_SLOP_M - thick
        rest = math.sqrt((wide / 2) ** 2 - (chord / 2) ** 2)
        self.assertGreater(rest, .004)

    def test_square_side_override_reaches_the_lid(self):
        folder, stage, meta = build('challenge', {'side': .0300})
        self.addCleanup(folder.cleanup)
        self.assertAlmostEqual(square_side(stage, meta), .0300, places=5)
        self.assertEqual(meta['dimensions']['square_side_m'], .0300)

    def test_round_decoy_is_too_small_in_both_scenes(self):
        for condition in ('control', 'challenge'):
            folder, stage, meta = build(condition)
            self.addCleanup(folder.cleanup)
            narrow, _, thick = coin_widths(stage)
            cx, cy = meta['dimensions']['round_center']
            ring = world_points(stage, '/World/Fixture/Plate/Round')
            throat = 2 * min(math.hypot(p[0] - cx, p[1] - cy) for p in ring)
            self.assertGreater(math.hypot(narrow, thick) - throat, .001)
            # It reads as the bigger opening: wider than the square's side.
            self.assertGreater(throat, square_side(stage, meta) + .005)

    def test_coin_collider_is_a_single_convex_hull_within_the_physx_vertex_limit(self):
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        self.assertEqual(meta['bodies'], ['coin'])  # nothing else to use as a tool
        meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Props/coin')) if p.IsA(UsdGeom.Mesh)]
        self.assertEqual(len(meshes), 1)
        self.assertEqual(UsdPhysics.MeshCollisionAPI(meshes[0]).GetApproximationAttr().Get(), 'convexHull')
        self.assertLessEqual(len(UsdGeom.Mesh(meshes[0]).GetPointsAttr().Get()), 64)


class CoinScene(unittest.TestCase):
    def test_only_the_square_changes(self):
        (f0, s0, go), (f1, s1, no) = build('control'), build('challenge')
        self.addCleanup(f0.cleanup); self.addCleanup(f1.cleanup)
        self.assertEqual(go['initial'], no['initial'])
        self.assertEqual(go['goal'], no['goal'])
        np.testing.assert_allclose(world_points(s0, '/World/Props/coin'), world_points(s1, '/World/Props/coin'))
        np.testing.assert_allclose(world_points(s0, '/World/Fixture/Plate/Round'),
                                   world_points(s1, '/World/Fixture/Plate/Round'))

    def test_plate_is_one_kinematic_body_so_coin_on_plate_force_is_measurable(self):
        folder, stage, meta = build('challenge')
        self.addCleanup(folder.cleanup)
        plate = stage.GetPrimAtPath('/World/Fixture/Plate')
        self.assertTrue(UsdPhysics.RigidBodyAPI(plate).GetKinematicEnabledAttr().Get())
        self.assertEqual(meta['force_fixtures'], {'coin': '/World/Fixture/Plate'})

    def test_goal_needs_the_coin_through_the_plate_into_the_box(self):
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        g, d = meta['goal'], meta['dimensions']
        sx, sy = d['square_center']
        coin = lambda z, x=sx, y=sy: {'coin': {'pos': [x, y, z], 'quat': [1, 0, 0, 0]}}
        self.assertFalse(geometric_goal(g, {'coin': {'pos': meta['initial']['coin'], 'quat': [1, 0, 0, 0]}}))
        self.assertFalse(geometric_goal(g, coin(d['plate_top_z'] + .004)))  # caught in the corners
        self.assertFalse(geometric_goal(g, coin(d['plate_top_z'] - .015)))  # half through
        self.assertTrue(geometric_goal(g, coin(d['box_floor_z'] + .002)))  # lying flat on the floor
        self.assertTrue(geometric_goal(g, coin(d['box_floor_z'] + .020, y=sy + .05)))  # on edge, under the decoy

    def test_fingers_clear_the_stand_at_the_grasp(self):
        from bench.reference import COIN_GRASP_Z
        folder, stage, meta = build('control')
        self.addCleanup(folder.cleanup)
        self.assertGreater(COIN_GRASP_Z - FINGERTIP_PAST_TCP_M - meta['dimensions']['stand_top_z'], .005)
        self.assertGreater(meta['initial']['coin'][2] + .02 - COIN_GRASP_Z, .015)  # half the coin in the pads


if __name__ == '__main__':
    unittest.main()
