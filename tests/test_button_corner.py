# SPDX-License-Identifier: GPL-3.0-only
"""Offline mesh checks, not a substitute for a physical reference rollout."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf
try:
    from scipy.spatial import ConvexHull
    from scipy.optimize import linprog
    SCIPY=True
except ImportError:
    SCIPY=False
from bench.scenes import build_task_scene
from bench.button import corner_rotation,corner_tcp
from bench.kinematics import top_down,export_model,solve_ik

ROBOT=Path(__file__).resolve().parents[1]/'vendor/yamlab-assets/yam.usd'


@unittest.skipUnless(SCIPY,'Run with --extra geometry-checks for collision-hull tests')
class CornerTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        path,_=build_task_scene('IF38',Path(self.folder.name)/'scene.usda',ROBOT,'control',paired=True,guarded=True)
        stage=Usd.Stage.Open(str(path))
        robot=Usd.Stage.Open(str(ROBOT));root=str(robot.GetDefaultPrim().GetPath())
        inverse=UsdGeom.Xformable(robot.GetPrimAtPath(root+'/arm/link_6')).ComputeLocalToWorldTransform(0).GetInverse()
        self.fingers=[];self.guards=[]
        for name in ('left_finger','right_finger'):
            for prim in Usd.PrimRange(robot.GetPrimAtPath(root+'/arm/'+name)):
                if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
                    matrix=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)*inverse
                    points=np.array([list(matrix.Transform(Gf.Vec3d(*p))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
                    self.fingers.append(points[ConvexHull(points).vertices])
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World/Fixture/ButtonGuard')):
            if prim.IsA(UsdGeom.Mesh):
                matrix=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
                points=np.array([list(matrix.Transform(Gf.Vec3d(*p))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
                self.guards.append(ConvexHull(points).equations)

    def intersects_guard(self,rotation,tcp):
        for hull in self.fingers:
            points=(hull-[0,0,.14256])@rotation.T+tcp
            equations=ConvexHull(points).equations
            for guard in self.guards:
                combined=np.r_[equations,guard]
                result=linprog([0,0,0],A_ub=combined[:,:3],b_ub=-combined[:,3]+.0002,
                               bounds=[(None,None)]*3,method='highs')
                if result.success:return True
        return False

    def test_nominal_vertical_edge_hits_guard_but_angled_corner_clears_it(self):
        rotation=corner_rotation();tcp=corner_tcp([.50,-.12,.9032])
        self.assertFalse(self.intersects_guard(rotation,tcp))
        vertical=top_down(-np.pi/2)
        vertices=np.concatenate(self.fingers)
        distal=vertices[np.argmin((vertices@vertical.T)[:,2])]
        straight_tcp=np.array([.50,-.12,.9032])-vertical@(distal-[0,0,.14256])
        self.assertTrue(self.intersects_guard(vertical,straight_tcp))

    def test_corner_approach_and_press_have_robot_ik_solutions(self):
        model=export_model(ROBOT);q=[.5,1.,1.,-.6,0.,0.]
        for z in (.93,.9032):
            result=solve_ik(model,corner_tcp([.50,-.12,z]),corner_rotation(),q,attempts=8)
            self.assertTrue(result['converged']);q=result['joints']


if __name__=='__main__':unittest.main()
