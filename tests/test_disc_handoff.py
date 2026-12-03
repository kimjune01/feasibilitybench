# SPDX-License-Identifier: GPL-3.0-only
import math
import unittest
from pathlib import Path
import numpy as np
from bench.disc_handoff import receiver_grasp, tipping_plan, receiving_plan, receiver_standby, local_fingers, intersects_disc
from bench.scenes import TABLE, DISC_R, POCKET_DEPTH

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'


class DiscHandoffTests(unittest.TestCase):
    def test_tipper_closes_at_home_before_either_hand_approaches(self):
        from bench.disc_handoff import staging_plan
        home = [.54, -.15, 1., 1., 0., 0., 0.]
        plan = staging_plan(ROBOT, home)
        self.assertEqual(plan[0]['grip'], 0.)
        np.testing.assert_allclose(plan[0]['pos'], home[:3])
        self.assertTrue(all('left' in w['arms'] for w in plan[1:]))

    def state(self, degrees):
        a = math.radians(degrees)
        return dict(pos=[.48, -.05, TABLE + DISC_R * math.sin(a)],
                    quat=[math.cos(a/2), math.sin(a/2), 0, 0])

    def test_flat_disc_does_not_admit_an_under_edge_grasp(self):
        self.assertIsNone(receiver_grasp(ROBOT, self.state(0)))

    def test_receiver_jaws_straddle_a_real_tilted_disc(self):
        grasp = receiver_grasp(ROBOT, self.state(35))
        self.assertIsNotNone(grasp)
        self.assertGreater(grasp['lowest_finger_z'], TABLE + POCKET_DEPTH)
        self.assertGreater(grasp['grip'], 0)
        normal = np.array([0, -math.sin(math.radians(35)), math.cos(math.radians(35))])
        self.assertGreater(abs(float(grasp['rot'][:,0] @ normal)), .999)

    def test_lower_finger_may_enter_the_pocket_opening_below_its_rim(self):
        grasp = receiver_grasp(ROBOT, self.state(20))
        self.assertIsNotNone(grasp)
        self.assertGreater(grasp['lowest_finger_z'], TABLE + .0001)
        self.assertGreater(grasp['lowest_over_rim_z'], TABLE + POCKET_DEPTH + .0001)

    def test_tip_first_receiver_fits_the_measured_four_millimetre_gap(self):
        state = dict(pos=[.4796246886253357, -.04948023334145546, .7613798379898071],
                     quat=[.9886475205421448, .12017485499382019, .04395820200443268, .0787508487701416])
        grasp = receiver_grasp(ROBOT, state)
        self.assertIsNotNone(grasp)
        self.assertGreater(grasp['lowest_over_rim_z'], TABLE + POCKET_DEPTH + .0001)

    def test_receiver_prefers_a_shallower_feasible_closing_direction(self):
        state = dict(pos=[.4798440635, -.0495339297, .7609289885],
                     quat=[.9816182851791382, .15609385073184967, .006239204201847315, .10964144766330719])
        grasp = receiver_grasp(ROBOT, state)
        self.assertIsNotNone(grasp)
        self.assertLess(grasp['receiver_pitch_deg'], 70)

    def test_staged_receiver_inserts_before_closing_and_waits_clear_of_flat_disc(self):
        standby = receiver_standby(ROBOT)
        world = np.vstack(list(local_fingers(str(ROBOT),standby['grip']).values())) @ standby['rot'].T + standby['pos']
        self.assertFalse(intersects_disc(world,self.state(0)))
        plan = receiving_plan(standby, staged=True)
        self.assertGreater(plan[0]['arms']['left']['grip'], 0)
        self.assertLess(plan[1]['arms']['left']['grip'], plan[0]['arms']['left']['grip'])
        self.assertEqual(plan[-1]['arms']['left']['grip'], 0)

    def test_receiver_opens_for_an_edge_grasp_without_spanning_the_whole_disc(self):
        grasp = receiver_grasp(ROBOT, self.state(35))
        self.assertLess(2 * .0475 * grasp['grip'], DISC_R)

    def test_tipping_is_a_one_hand_downward_press_and_outward_drag(self):
        plan = tipping_plan(ROBOT, force=1.)
        presses = [w for w in plan if w.get('push')]
        self.assertGreater(len(presses), 10)
        self.assertTrue(all(w['push']['dir']==[0,0,-1] for w in presses))
        self.assertLess(presses[-1]['pos'][1], presses[0]['pos'][1])
        self.assertTrue(all('arms' not in w for w in plan))
