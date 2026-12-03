# SPDX-License-Identifier: GPL-3.0-only
import unittest
from types import SimpleNamespace
import numpy as np
from bench.external_policy import command_plan, public_observation


class ExternalPolicyTests(unittest.TestCase):
    def setUp(self):
        self.state = np.array([.5,.2,1.,0.,0.,0.,1., .5,-.2,1.,0.,0.,0.,1.])

    def test_move_interpolates_without_moving_the_other_hand(self):
        plan = command_plan({'type':'move','right':{'z':.9,'gripper':0}}, self.state)
        self.assertGreaterEqual(len(plan),100)
        np.testing.assert_allclose(plan[:,:7], np.tile(self.state[:7],(len(plan),1)))
        self.assertAlmostEqual(plan[-1,9],.9)
        self.assertEqual(plan[-1,13],0)
        self.assertLessEqual(np.abs(np.diff(np.vstack([self.state,plan]),axis=0)[:,9]).max(),.001+1e-10)

    def test_rejects_malformed_or_unbounded_commands(self):
        for cmd in [dict(type='move',right={'secret':2}),dict(type='move',right={'z':float('nan')}),
                    dict(type='move',right={'z':True}),dict(type='move',steps=0,right={'z':.9}),
                    dict(type='move',steps=601,right={'z':.9}),dict(type='move')]:
            with self.subTest(cmd=cmd),self.assertRaises(ValueError):command_plan(cmd,self.state)

    def test_explicit_stop_is_distinct_from_idle_and_transport_failure(self):
        for kind in ('done','give_up'):self.assertIsNone(command_plan({'type':kind},self.state))
        self.assertEqual(len(command_plan({'type':'hold','steps':30},self.state)),30)
        with self.assertRaises(ValueError):command_plan({'type':'timeout'},self.state)

    def test_a_blocked_closed_gripper_keeps_its_closing_target_during_lift_and_hold(self):
        self.state[13]=.17  # object blocks the fingers; the preceding command was fully closed
        for cmd in [dict(type='move',right={'z':1.1}),
                    dict(type='move',right={'z':1.1,'gripper':0},steps=160),
                    dict(type='hold',steps=30)]:
            with self.subTest(cmd=cmd):
                plan=command_plan(cmd,self.state,gripper_targets=[1,0])
                np.testing.assert_array_equal(plan[:,13],0.)

    def test_an_explicit_new_opening_still_interpolates_from_the_measured_aperture(self):
        self.state[13]=.17
        plan=command_plan(dict(type='move',right={'gripper':1}),self.state,gripper_targets=[1,0])
        self.assertGreater(plan[0,13],.17)
        self.assertLessEqual(plan[0,13]-.17,.02)
        self.assertEqual(plan[-1,13],1.)

    def test_observation_only_exposes_policy_camera_and_robot_state_contract(self):
        obs=SimpleNamespace(instruction='Move the item.',state={'eef_state':self.state,
            'joint_pos':self.state,'downward_rotation':np.zeros(6),'hidden_object_pose':[1,2,3]})
        public=public_observation(obs,sequence=2,steps=30,error=None,terminal=False)
        self.assertEqual(set(public['state']),{'eef_state','joint_pos','downward_rotation'})
        self.assertEqual(public['remaining_sim_seconds'],299.)
        self.assertNotIn('condition',public)
        self.assertNotIn('score',public)

