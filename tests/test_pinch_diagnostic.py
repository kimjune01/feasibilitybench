# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pxr import Usd, UsdPhysics, UsdShade

from bench.scenes import build_task_scene
from bench.pinch_diagnostic import configure_variant, contact_summary, lowest_point_z

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'


class PinchDiagnosticTests(unittest.TestCase):
    def test_tipping_about_an_edge_is_not_a_lift(self):
        angle = np.deg2rad(17)
        state = dict(pos=[0, 0, .76 + .012 * np.sin(angle)],
                     quat=[np.cos(angle / 2), np.sin(angle / 2), 0, 0])
        points = [[0, -.012, 0], [0, .012, 0], [0, 0, .0025]]
        self.assertAlmostEqual(lowest_point_z(state, points), .76)
        state['pos'][2] += .003
        self.assertAlmostEqual(lowest_point_z(state, points), .763)

    def test_bilateral_contact_requires_the_same_substep(self):
        paths = ['/World/RightArm/arm/left_finger', '/World/RightArm/arm/right_finger']
        f = np.zeros((4, 2, 3))
        f[0, 0, 0] = 1
        f[1, 1, 0] = -1
        self.assertFalse(contact_summary(f, paths)['bilateral'])
        f[0, 1, 0] = -1
        report = contact_summary(f, paths)
        self.assertTrue(report['bilateral'])
        self.assertEqual(report['peak_n'][paths[0]], 1)

    def test_diagnostic_variants_preserve_geometry_and_isolate_material_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for variant in ('baseline', 'high-friction', 'small-offset', 'oily'):
                path, meta = build_task_scene('IF42', Path(tmp) / (variant + '.usda'), ROBOT, 'control', paired=True)
                stage = Usd.Stage.Open(str(path))
                shape = stage.GetPrimAtPath('/World/Props/disc/shape')
                points = shape.GetAttribute('points').Get()
                report = configure_variant(stage, variant)
                self.assertEqual(points, shape.GetAttribute('points').Get())
                self.assertEqual(meta['goal']['kind'], 'level')
                disc = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial('physics')[0]
                expected = {'baseline': .6, 'high-friction': 2., 'small-offset': .6, 'oily': .1}[variant]
                self.assertAlmostEqual(UsdPhysics.MaterialAPI(disc).GetStaticFrictionAttr().Get(), expected)
                pads = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI) and 'finger/collisions' in str(p.GetPath())]
                self.assertTrue(pads)
                for pad in pads:
                    mat = UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial('physics')[0]
                    self.assertEqual(UsdPhysics.MaterialAPI(mat).GetStaticFrictionAttr().Get(), 2. if variant == 'high-friction' else .5)
                pocket = stage.GetPrimAtPath('/World/Fixture/Pocket/sector_00')
                mat = UsdShade.MaterialBindingAPI(pocket).ComputeBoundMaterial('physics')[0]
                self.assertEqual(UsdPhysics.MaterialAPI(mat).GetStaticFrictionAttr().Get(), 0.)
                self.assertAlmostEqual(shape.GetAttribute('physxCollision:contactOffset').Get(), .00005 if variant == 'small-offset' else .0005)
                self.assertFalse(report['benchmark_eligible'])
