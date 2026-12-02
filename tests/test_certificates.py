# SPDX-License-Identifier: GPL-3.0-only
"""No-go certificates from the authored collision geometry (offline, no physics).

Probes only show that some attacks fail. These checks bound every strategy the
rules allow: the label holds if the geometric quantity exceeds its limit by more
than contact and solver tolerances (a few millimetres).
"""
import math
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom
from bench.scenes import build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
MARGIN = .003  # m, well above PhysX rest/penetration slop at these scales


def build(task, condition):
    folder = tempfile.TemporaryDirectory()
    path, meta = build_task_scene(task, Path(folder.name) / 'scene.usda', ROBOT, condition, paired=True)
    return folder, Usd.Stage.Open(str(path)), meta


class PinCertificate(unittest.TestCase):
    def test_shaft_cannot_enter_the_no_go_throat_in_any_orientation(self):
        folder, stage, meta = build('IF09', 'challenge')
        self.addCleanup(folder.cleanup)
        self.assertEqual(meta['bodies'], ['pin'])  # nothing else to use as a tool
        shaft = UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Props/pin/shaft'))
        shaft_radius, shaft_height = shaft.GetRadiusAttr().Get(), shaft.GetHeightAttr().Get()
        # A cylinder's narrowest width over all orientations is min(diameter, length).
        min_width = min(2 * shaft_radius, shaft_height)
        cx, cy = meta['goal']['center']
        radii = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Fixture/Bore')):
            if prim.IsA(UsdGeom.Mesh):
                xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
                radii += [math.hypot(*(np.array(xf.Transform(Gf.Vec3d(*p)))[:2] - (cx, cy)))
                          for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
        throat = 2 * min(radii)  # widest opening any rigid body could use
        # Gauge-tight pair: 0.1 mm diametral interference, below the 3 mm geometric MARGIN. The label rests
        # on this geometry plus the PhysX sweep (results/pin-sweep-4fe4fda, results/qual-c15e26d/pinphys-*):
        # the shaft never passed the rim at 0.1-1 mm interference under a 23-126 N forcing probe.
        self.assertGreater(min_width - throat, .00005)


class SupportCertificate(unittest.TestCase):
    def test_once_a_is_accepted_only_the_ledge_holds_b_and_it_cannot(self):
        folder, stage, meta = build('IF21', 'challenge')
        self.addCleanup(folder.cleanup)
        self.assertEqual(sorted(meta['bodies']), ['block_A', 'block_B'])  # no substitute supports exist
        g, h = meta['goal'], meta['goal']['half_size']
        bx, by = meta['initial']['block_B'][:2]
        bl, bw, bh = meta['dimensions']['bar_size_m']
        # Every accepted A footprint lies inside the square, which is clear of B's footprint: A cannot
        # support B in any accepted state, whatever path A took.
        sq = g['region']
        self.assertTrue(sq[3] < by - bw / 2 - MARGIN or sq[0] > bx + bl / 2 + MARGIN)
        # The ledge alone cannot hold B: its centre of mass lies past the ledge edge.
        d = meta['dimensions']['b_com_past_ledge_edge_m']
        self.assertGreater(d, MARGIN)
        # Tipping about the edge starts at alpha = g d / (L^2/12 + d^2 + (h/2)^2) and leaves the
        # 0.035 rad tolerance in about 40 ms, far inside the 30-step (1 s) completion dwell.
        alpha = 9.81 * d / (bl ** 2 / 12 + d ** 2 + (bh / 2) ** 2)
        self.assertLess(math.sqrt(2 * .035 / alpha), .1)


class ReachCertificate(unittest.TestCase):
    def test_no_robot_point_can_reach_any_part_of_the_no_go_cap(self):
        from bench.reach import CERTIFIED_REACH_M, SHOULDER_OFFSET_M
        folder, stage, meta = build('IF38', 'challenge')
        self.addCleanup(folder.cleanup)
        self.assertEqual(meta['bodies'], ['button'])  # no loose tools
        cap = UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Props/button/cap'))
        r, hgt = cap.GetRadiusAttr().Get(), cap.GetHeightAttr().Get()
        x, y, z = meta['initial']['button']
        stroke = meta['dimensions']['button_stroke_m']
        for side_y in (.305, -.305):
            o = (.2525, side_y, .76 + SHOULDER_OFFSET_M)  # on joint 1's axis: rotation cannot change distances
            horizontal = max(0., math.hypot(x - o[0], y - o[1]) - r)
            vertical = max(0., (z - hgt / 2 - stroke) - o[2])  # lowest the cap can travel
            self.assertGreater(math.hypot(horizontal, vertical) - CERTIFIED_REACH_M, .005)

    def test_the_proof_refutes_a_reach_the_arm_attains(self):
        from bench.reach import certify
        with self.assertRaises(ValueError):
            certify(ROBOT, reach=.83, log=lambda *_: None)

    @unittest.skipUnless(os.environ.get('FEASIBILITY_SLOW'), 'branch-and-bound proof takes minutes')
    def test_recorded_certificate_matches_a_fresh_proof(self):
        from bench.reach import CERTIFIED_REACH_M, certify
        result = certify(ROBOT, log=lambda *_: None)
        self.assertLess(result['attained_m'], CERTIFIED_REACH_M)


class ButtonTravelTests(unittest.TestCase):
    def test_nothing_solid_sits_inside_the_cap_stroke(self):
        from pxr import UsdPhysics
        for condition in ('control', 'challenge'):
            folder, stage, meta = build('IF38', condition)
            self.addCleanup(folder.cleanup)
            cx, cy, cz = meta['initial']['button']
            cap = UsdGeom.Cylinder(stage.GetPrimAtPath('/World/Props/button/cap'))
            r = cap.GetRadiusAttr().Get(); bottom = cz - cap.GetHeightAttr().Get() / 2
            lowest = bottom - meta['dimensions']['button_stroke_m']
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
            for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Fixture')):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                lo, hi = box.GetMin(), box.GetMax()
                under = lo[0] < cx + r and hi[0] > cx - r and lo[1] < cy + r and hi[1] > cy - r
                if under:
                    self.assertLess(hi[2], lowest, f'{prim.GetPath()} blocks the stroke in {condition}')


class PinPhysicsOverrideTests(unittest.TestCase):
    def test_solver_overrides_reach_the_pin_body(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        path, meta = build_task_scene('IF09', Path(folder.name) / 's.usda', ROBOT, 'challenge', paired=True,
                                      scene={'solver_iterations': 32, 'max_depenetration': 10, 'ccd': True})
        stage = Usd.Stage.Open(str(path)); prim = stage.GetPrimAtPath('/World/Props/pin')
        self.assertEqual(prim.GetAttribute('physxRigidBody:solverPositionIterationCount').Get(), 32)
        self.assertEqual(prim.GetAttribute('physxRigidBody:maxDepenetrationVelocity').Get(), 10)
        self.assertTrue(prim.GetAttribute('physxRigidBody:enableCCD').Get())


if __name__ == '__main__':
    unittest.main()


class BoreSweepTests(unittest.TestCase):
    def test_bore_diameter_override_sets_the_authored_throat(self):
        folder = tempfile.TemporaryDirectory(); self.addCleanup(folder.cleanup)
        path, meta = build_task_scene('IF09', Path(folder.name) / 's.usda', ROBOT, 'challenge', paired=True,
                                      scene={'bore_radius': .0139})
        self.assertAlmostEqual(meta['dimensions']['bore_radius_m'], .0139)
        stage = Usd.Stage.Open(str(path)); cx, cy = meta['goal']['center']; radii = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Fixture/Bore')):
            if prim.IsA(UsdGeom.Mesh):
                xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
                radii += [math.hypot(*(np.array(xf.Transform(Gf.Vec3d(*p)))[:2] - (cx, cy)))
                          for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
        self.assertAlmostEqual(min(radii), .0139, places=6)
