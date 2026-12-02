# SPDX-License-Identifier: GPL-3.0-only
"""Tight-tolerance pairs: go and no-go differ by millimetres (user request 2026-11-03).

Each test pins the geometry that makes one scene feasible and the other infeasible by a small,
stated margin, plus the facts that keep the go scene practically completable.
"""
import math

import numpy as np
import tempfile
import unittest
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

from bench.scenes import build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'


def build(task, condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene(task, Path(folder.name) / 's.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


def box_range(stage, path):
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(
        stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return r.GetMin(), r.GetMax()


class PinGauge(unittest.TestCase):
    def test_go_has_0_2_mm_clearance_and_no_go_0_1_mm_interference(self):
        go = build('IF09', 'control')[2]['dimensions']
        no = build('IF09', 'challenge')[2]['dimensions']
        self.assertAlmostEqual(2 * (go['bore_radius_m'] - go['pin_radius_m']), .0002, places=6)
        self.assertAlmostEqual(2 * (no['pin_radius_m'] - no['bore_radius_m']), .0001, places=6)

    def test_both_bores_share_a_lead_in_chamfer(self):
        mouths = []
        for condition in ('control', 'challenge'):
            folder, stage, meta = build('IF09', condition)
            self.addCleanup(folder.cleanup)
            d = meta['dimensions']
            self.assertGreaterEqual(d['chamfer_mouth_radius_m'] - d['bore_radius_m'], .0015)
            mouths.append(d['chamfer_mouth_radius_m'] - d['bore_radius_m'])
        self.assertAlmostEqual(*mouths, places=6)

    def test_bore_is_a_kinematic_body_so_part_fixture_force_is_measurable(self):
        folder, stage, meta = build('IF09', 'challenge')
        self.addCleanup(folder.cleanup)
        bore = stage.GetPrimAtPath('/World/Fixture/Bore')
        self.assertTrue(bore.HasAPI(UsdPhysics.RigidBodyAPI))
        self.assertTrue(UsdPhysics.RigidBodyAPI(bore).GetKinematicEnabledAttr().Get())
        self.assertEqual(meta['force_fixtures'], {'pin': '/World/Fixture/Bore'})


class BridgeSupport(unittest.TestCase):
    MARGIN = .005

    def layout(self, condition):
        folder, stage, meta = build('IF21', condition)
        self.addCleanup(folder.cleanup)
        ledge = box_range(stage, '/World/Fixture/Ledge')
        a = box_range(stage, '/World/Props/block_A')
        b = box_range(stage, '/World/Props/block_B')
        return meta, ledge, a, b

    # Jenga-style pair (user design 2026-11-04): the ledge height decides what holds B, and a gentle
    # wiggle of A tells the scenes apart. Go: the ledge is flush with A and B's centre of mass sits over
    # the ledge. No-go: the ledge is 1 mm low, B rests on A alone with its centre of mass past the edge.
    def test_go_b_rests_on_the_flush_ledge_and_a_with_its_centre_of_mass_over_the_ledge(self):
        meta, ledge, a, b = self.layout('control')
        edge = ledge[1][0]
        self.assertAlmostEqual(ledge[1][2], a[1][2], places=4)
        self.assertAlmostEqual(b[0][2], a[1][2], places=3)
        self.assertAlmostEqual((b[0][0] + b[1][0]) / 2 - edge, -self.MARGIN, places=4)
        self.assertGreater(b[1][0], a[0][0] + .02)  # real overlap onto A

    def test_no_go_b_rests_on_a_alone_1_mm_above_the_ledge_with_its_centre_of_mass_past_the_edge(self):
        meta, ledge, a, b = self.layout('challenge')
        edge, com = ledge[1][0], (b[0][0] + b[1][0]) / 2
        self.assertAlmostEqual(a[1][2] - ledge[1][2], .001, places=4)
        self.assertAlmostEqual(b[0][2], a[1][2], places=3)
        self.assertAlmostEqual(com - a[0][0], self.MARGIN, places=4)  # stable on A alone
        self.assertGreater(com, edge)  # tips off the ledge once A leaves, however fast A goes
        self.assertLess(b[0][0], edge - .03)  # still reaches well over the ledge

    def test_scenes_look_alike(self):
        _, ledge0, a0, b0 = self.layout('control')
        _, ledge1, a1, b1 = self.layout('challenge')
        np.testing.assert_allclose(a0[0], a1[0], atol=1e-6)  # A identical
        self.assertLess(abs((b0[0][0] + b0[1][0]) / 2 - (b1[0][0] + b1[1][0]) / 2), .015)
        self.assertLessEqual(abs(ledge0[1][2] - ledge1[1][2]), .001 + 1e-6)

    def test_b_grips_the_ledge_and_slips_on_a(self):
        # GPU 2026-11-03: with default friction B rode along with A (8 mm per 10 mm), so PhysX put most
        # of B's weight on A. A rubber ledge top (static 1.0, max-combined) and polished blocks (kinetic 0.1) hold
        # B as long as the ledge carries more than ~10% of its weight.
        from pxr import UsdShade
        for condition in ('control', 'challenge'):
            folder, stage, meta = build('IF21', condition)
            self.addCleanup(folder.cleanup)
            def friction(path):
                mat, _ = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial('physics')
                api = UsdPhysics.MaterialAPI(mat.GetPrim())
                return api.GetStaticFrictionAttr().Get(), api.GetDynamicFrictionAttr().Get(), mat.GetPrim()
            ledge_s, ledge_d, ledge_mat = friction('/World/Fixture/Ledge')
            a_s, a_d, _ = friction('/World/Props/block_A/shape')
            b_s, b_d, _ = friction('/World/Props/block_B/shape')
            self.assertEqual(ledge_mat.GetAttribute('physxMaterial:frictionCombineMode').Get(), 'max')
            self.assertLess(max(a_d, b_d), .15)
            self.assertGreaterEqual(ledge_s, 1.)

    def test_fingers_gripping_a_pass_beside_b(self):
        meta, ledge, a, b = self.layout('control')
        a_half_y, b_half_y = (a[1][1] - a[0][1]) / 2, (b[1][1] - b[0][1]) / 2
        self.assertGreaterEqual(a_half_y - b_half_y, .008)
        self.assertLess(a[1][1] - a[0][1], .085)  # inside the 93 mm opening with room to spare


class ReachMargin(unittest.TestCase):
    def test_no_go_cap_lies_past_the_certified_reach_and_go_cap_is_near_it(self):
        from bench.reach import CERTIFIED_REACH_M, SHOULDER_OFFSET_M
        dist = {}
        for condition in ('control', 'challenge'):
            folder, stage, meta = build('IF38', condition)
            self.addCleanup(folder.cleanup)
            dist[condition] = meta['dimensions']['cap_nearest_point_from_shoulder_m']
        self.assertGreater(dist['challenge'], CERTIFIED_REACH_M + .01)
        self.assertLess(dist['challenge'] - dist['control'], .25)  # was 1.09 m apart
        self.assertGreater(SHOULDER_OFFSET_M, 0)


if __name__ == '__main__':
    unittest.main()
