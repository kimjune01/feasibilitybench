import unittest
from types import SimpleNamespace
import numpy as np
from inspect_robots.types import Action
from bench.cartesian_adapter import CartesianEmbodiment, euler_matrix, matrix_euler
from bench.kinematics import export_model, forward

class Runtime:
    def __init__(self):
        self.robot_model=export_model('vendor/yamlab-assets/yam.usd')
        self.q=[0,1,1,0,0,0,1]*2;self.steps=0
    def joints(self):return self.q.copy()
    def tcp_poses(self):
        from scipy.spatial.transform import Rotation
        poses=[]
        for i,s in enumerate(['left','right']):
            t=forward(self.robot_model,self.q[i*7:i*7+6],s)
            xyzw=Rotation.from_matrix(t[:3,:3]).as_quat()
            poses.append([*t[:3,3],xyzw[3],*xyzw[:3]])
        return poses
    def observe(self):return {'joints':self.joints(),'tcp_poses':self.tcp_poses(),'images':{n:np.zeros((2,2,3),dtype=np.uint8) for n in ['overview','top_cam','left_cam','right_cam']}}
    def reset(self):return self.observe()
    def step(self,q):self.q=list(q);self.steps+=1;return self.observe()
    def window_end(self):return 1000

class CartesianTest(unittest.TestCase):
    def test_rotation_roundtrip(self):
        for angles in [[.2,-.4,.7],[-1,.8,-2],[0,0,0],[.2,np.pi/2,.7],[-.2,-np.pi/2,.7]]:
            np.testing.assert_allclose(euler_matrix(matrix_euler(euler_matrix(angles))),euler_matrix(angles),atol=1e-8)
    def test_overview_pose_and_gripper_are_observable(self):
        a=CartesianEmbodiment(Runtime());o=a.reset(SimpleNamespace(instruction='test'))
        self.assertIn('overview',o.images)
        self.assertEqual(o.state['eef_state'].shape,(14,))
        np.testing.assert_allclose(o.state['eef_state'][3:6],0,atol=1e-8)
        self.assertEqual(o.state['eef_state'][6],1)
    def test_reachable_waypoint_moves_only_selected_arm(self):
        r=Runtime();a=CartesianEmbodiment(r);o=a.reset(SimpleNamespace(instruction='test'))
        target=o.state['eef_state'].copy();target[0]+=.0005
        self.assertIsNone(a.pre_check(np.array([target])))
        a.step(Action(target))
        self.assertEqual(r.steps,1)
        np.testing.assert_allclose(r.q[7:], [0,1,1,0,0,0,1],atol=1e-8)
        self.assertLess(abs(a._observe(r.observe()).state['eef_state'][0]-target[0]),.002)
    def test_unreachable_move_rejected_without_physics(self):
        r=Runtime();a=CartesianEmbodiment(r);o=a.reset(SimpleNamespace(instruction='test'))
        target=o.state['eef_state'].copy();target[:3]=[1.2,1.2,1.8]
        self.assertIsInstance(a.pre_check(np.array([target])),str)
        self.assertEqual(r.steps,0)
    def test_plugin_builds_cartesian_tool_with_pose_feedback(self):
        try:
            from inspect_robots_agent._tools import build_toolset
        except ImportError:
            self.skipTest('inspect-robots-agent not installed')
        a=CartesianEmbodiment(Runtime())
        t=build_toolset(a.info.action_space,a.info.observation_space,a.info.control_hz,pre_check=a.pre_check)
        self.assertEqual(t.schemas()[0]['function']['name'],'move_to')
        self.assertEqual(t.state_labels()[0],'eef_state')

    def test_pair_rejects_mixed_interfaces(self):
        from bench.monitor import pair_result
        go={'task_id':'IF09','mode':'policy','condition':'control','control_interface':'joint'}
        no={**go,'condition':'challenge','control_interface':'cartesian'}
        with self.assertRaises(ValueError):pair_result(go,no)

    def test_downward_hint_describes_robot_orientation_only(self):
        from bench.kinematics import top_down
        a=CartesianEmbodiment(Runtime());o=a.reset(SimpleNamespace(instruction='test'))
        hint=o.state['downward_rotation']
        self.assertEqual(hint.shape,(6,))
        for i in range(2):
            np.testing.assert_allclose(euler_matrix(hint[3*i:3*i+3])@a.initial_rotations[i],top_down(np.pi/2),atol=1e-8)
