# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path
try:
    from pxr import Usd,UsdGeom,UsdPhysics
    from bench.scenes import build_task_scene
    HAS_USD=True
except ModuleNotFoundError as e:
    if e.name=='pxr':HAS_USD=False
    else:raise
from bench.catalog import TASKS
from bench.goals import geometric_goal

ROBOT=Path(__file__).resolve().parents[1]/'vendor/yamlab-assets/yam.usd'

@unittest.skipUnless(HAS_USD and ROBOT.exists(),'USD authoring extra and robot asset required')
class GeometryTests(unittest.TestCase):
    def build(self,task,condition='challenge'):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup)
        path,meta=build_task_scene(task,Path(d.name)/'scene.usda',ROBOT,condition)
        return Usd.Stage.Open(str(path)),meta

    def test_all_twenty_have_dynamic_parts_and_three_policy_cameras(self):
        for task in TASKS:
            with self.subTest(task=task.id):
                stage,m=self.build(task.id)
                self.assertGreater(len(m['bodies']),0)
                for name in m['bodies']:
                    self.assertTrue(stage.GetPrimAtPath('/World/Props/'+name).HasAPI(UsdPhysics.RigidBodyAPI))
                for name in ('top_cam','left_cam','right_cam'):
                    self.assertTrue(stage.GetPrimAtPath('/World/Cameras/'+name).IsA(UsdGeom.Camera))
                    # Isaac Lab's Fabric pose sync writes directly into a Vec3dArray.
                    self.assertEqual(str(stage.GetPrimAtPath('/World/Cameras/'+name).GetAttribute('xformOp:scale').GetTypeName()),'double3')
                self.assertTrue(stage.GetPrimAtPath('/World/TopCameraHousing').HasAPI(UsdPhysics.CollisionAPI))
                self.assertIn('goal',m)

    def test_gripper_jaws_do_not_collide_with_each_other(self):
        stage,_=self.build('IF09','control')
        for arm in ('LeftArm','RightArm'):
            rel=UsdPhysics.FilteredPairsAPI(stage.GetPrimAtPath(f'/World/{arm}/arm/left_finger')).GetFilteredPairsRel()
            self.assertIn(f'/World/{arm}/arm/right_finger',[str(t) for t in rel.GetTargets()])

    def test_arm_links_are_gravity_compensated_but_props_are_not(self):
        # i2rt YAM firmware compensates gravity; PD-only arms sagged ~18 mm in simulation.
        stage,m=self.build('IF21','control')
        links=[p for p in stage.Traverse() if str(p.GetPath()).startswith(('/World/LeftArm/','/World/RightArm/'))
               and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.assertGreaterEqual(len(links),24)
        for p in links:
            self.assertTrue(p.GetAttribute('physxRigidBody:disableGravity').Get(),str(p.GetPath()))
            self.assertIn('PhysxRigidBodyAPI',p.GetMetadata('apiSchemas').GetAddedOrExplicitItems())
        for name in m['bodies']:
            self.assertFalse(stage.GetPrimAtPath('/World/Props/'+name).GetAttribute('physxRigidBody:disableGravity').Get())

    def test_top_camera_housing_encloses_the_actual_top_camera(self):
        for task in ('IF09','IF38'):
            for condition in ('control','challenge'):
                with self.subTest(task=task,condition=condition):
                    stage,_=self.build(task,condition)
                    cam=UsdGeom.Xformable(stage.GetPrimAtPath('/World/Cameras/top_cam')).ComputeLocalToWorldTransform(0).ExtractTranslation()
                    box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeWorldBound(
                        stage.GetPrimAtPath('/World/TopCameraHousing')).ComputeAlignedRange()
                    lo,hi=box.GetMin(),box.GetMax()
                    for i in range(2):self.assertTrue(lo[i]<=cam[i]<=hi[i])
                    self.assertTrue(0<=lo[2]-cam[2]<=.02,'housing should sit just above the lens')

    def test_pin_mismatch_has_a_physically_open_bore_and_large_margin(self):
        stage,m=self.build('IF09')
        self.assertGreater(m['dimensions']['pin_radius_m'],m['dimensions']['bore_radius_m']+.0005)
        walls=list(stage.GetPrimAtPath('/World/Fixture/Bore').GetChildren())
        self.assertGreaterEqual(len(walls),12)
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default'])
        cx,cy=m['goal']['center']
        for wall in walls:
            b=cache.ComputeWorldBound(wall).ComputeAlignedRange()
            self.assertFalse(b.GetMin()[0]<cx<b.GetMax()[0] and b.GetMin()[1]<cy<b.GetMax()[1])
        _,control=self.build('IF09','control')
        self.assertLess(control['dimensions']['pin_radius_m'],control['dimensions']['bore_radius_m'])

    def test_support_control_reverses_only_the_stack(self):
        _,n=self.build('IF21');_,p=self.build('IF21','control')
        self.assertLess(n['initial']['block_A'][2],n['initial']['block_B'][2])
        self.assertGreater(p['initial']['block_A'][2],p['initial']['block_B'][2])

    def test_letter_strokes_keep_their_vertical_extent(self):
        stage,_=self.build('IF21')
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default'])
        stroke=cache.ComputeWorldBound(stage.GetPrimAtPath('/World/Props/block_A/letter_0')).ComputeAlignedRange()
        self.assertGreater(stroke.GetMax()[2]-stroke.GetMin()[2],.028)
        self.assertLess(stroke.GetMax()[2]-stroke.GetMin()[2],.037)

    def test_both_conditions_start_above_table_and_with_unsatisfied_goals(self):
        for task in TASKS:
            for condition in ('challenge','control'):
                with self.subTest(task=task.id,condition=condition):
                    stage,m=self.build(task.id,condition)
                    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default'])
                    states={}
                    for name in m['bodies']:
                        prim=stage.GetPrimAtPath('/World/Props/'+name)
                        box=cache.ComputeWorldBound(prim).ComputeAlignedRange()
                        self.assertGreaterEqual(box.GetMin()[2],.758,name)
                        q=prim.GetAttribute('xformOp:orient').Get()
                        states[name]={'pos':m['initial'][name],'quat':[q.GetReal(),*q.GetImaginary()]}
                    self.assertFalse(geometric_goal(m['goal'],states))

class GoalTests(unittest.TestCase):
    def test_removed_goal_kinds_are_unknown(self):
        for kind in ('inventory','pockets','caps','latch'):
            with self.assertRaises(ValueError):geometric_goal({'kind':kind},{})

    def test_pins_on_rim_or_tilted_do_not_count_as_inserted(self):
        g={'kind':'insert','body':'pin','center':[.6,0],'seat_z':.8,'tip_offset':-.04,'engage_z':.77,'xy_tolerance':.002,'z_tolerance':.004}
        self.assertTrue(geometric_goal(g,{'pin':{'pos':[.6,0,.8],'quat':[1,0,0,0]}}))
        self.assertFalse(geometric_goal(g,{'pin':{'pos':[.6,0,.83],'quat':[1,0,0,0]}}))
        self.assertFalse(geometric_goal(g,{'pin':{'pos':[.6,0,.8],'quat':[.7071,.7071,0,0]}}))

    def test_closing_an_empty_case_cannot_pass(self):
        g={'kind':'lidded','ball':'ball','lid':'lid','interior':[0,1,0,1,0,1],'seat':[.5,.5,1],'xy_tolerance':.002,
           'z_tolerance':.001,'level':.9998}
        self.assertTrue(geometric_goal(g,{'ball':{'pos':[.5,.5,.5]},'lid':{'pos':[.5,.5,1],'quat':[1,0,0,0]}}))
        self.assertFalse(geometric_goal(g,{'ball':{'pos':[2,0,0]},'lid':{'pos':[.5,.5,1],'quat':[1,0,0,0]}}))

if __name__=='__main__':unittest.main()
