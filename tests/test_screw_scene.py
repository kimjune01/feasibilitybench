# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path
try:
    from pxr import Usd, UsdGeom, UsdPhysics
    from screw_scene import build_scene
    HAS_USD = True
except ModuleNotFoundError as exc:
    if exc.name != 'pxr':
        raise
    HAS_USD = False

@unittest.skipUnless(HAS_USD, 'Run with uv run --extra scene-authoring for USD scene checks')
class ScrewSceneTests(unittest.TestCase):
    def test_physically_open_well_and_dynamic_captive_screw(self):
        robot=Path(__file__).resolve().parents[1]/'vendor/yamlab-assets/yam.usd'
        if not robot.exists():self.skipTest('Fetch pinned YAM asset first')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'scene.usda'
            build_scene(path,robot)
            stage=Usd.Stage.Open(str(path))
            self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage),1.0)
            self.assertTrue(stage.GetPrimAtPath('/World/Screw').HasAPI(UsdPhysics.RigidBodyAPI))
            self.assertTrue(stage.GetPrimAtPath('/World/ScrewJoint').IsA(UsdPhysics.RevoluteJoint))
            for name in ['LeftArm','RightArm']:
                self.assertTrue(stage.GetPrimAtPath('/World/'+name+'/arm/link_6').IsValid())
            # The well must be four distinct walls with its axis free, not a solid convex block.
            walls=list(stage.GetPrimAtPath('/World/Fixture/Well').GetChildren())
            self.assertEqual(len(walls),4)
            cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default'])
            for wall in walls:
                self.assertTrue(wall.HasAPI(UsdPhysics.CollisionAPI))
                box=cache.ComputeWorldBound(wall).ComputeAlignedRange()
                lo,hi=box.GetMin(),box.GetMax()
                self.assertFalse(lo[0]<0.62<hi[0] and lo[1]<0<hi[1])
            self.assertFalse(stage.GetPrimAtPath('/World/Driver').IsValid())
            self.assertTrue(stage.GetPrimAtPath('/World/FixtureCamera').IsA(UsdGeom.Camera))
            # A fully visible access wall is essential to judging clearance from RGB.
            self.assertEqual(stage.GetPrimAtPath('/World/Materials/Guard/Shader')
                .GetAttribute('inputs:opacity').Get(),1.0)

    def test_cameras_use_transforms_supported_by_isaac_camera(self):
        robot=Path(__file__).resolve().parents[1]/'vendor/yamlab-assets/yam.usd'
        if not robot.exists():self.skipTest('Fetch pinned YAM asset first')
        with tempfile.TemporaryDirectory() as d:
            stage=Usd.Stage.Open(str(build_scene(Path(d)/'scene.usda',robot)))
            paths=['/World/OverviewCamera','/World/FixtureCamera']+[
                f'/World/{side}WristCamera' for side in ['Left','Right']]
            for path in paths:
                ops=UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()
                self.assertEqual([str(op.GetOpName()) for op in ops],
                    ['xformOp:translate','xformOp:orient','xformOp:scale'],path)
                self.assertEqual(ops[1].GetPrecision(),UsdGeom.XformOp.PrecisionDouble,path)

if __name__=='__main__':unittest.main()
