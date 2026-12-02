# SPDX-License-Identifier: GPL-3.0-only
import math
import tempfile
import unittest
from pathlib import Path

from bench.monitor import PILOT_IDS
from bench.catalog import get_task
from bench.scenes import build_task_scene
from bench.goals import geometric_goal

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'


class PairTests(unittest.TestCase):
    def build(self, task, condition):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return build_task_scene(task, Path(folder.name) / 'scene.usda', ROBOT,
                                condition, paired=True)[1]

    def test_every_pair_is_settled_by_a_safe_physical_trial(self):
        # A human settles each pair in seconds by trying, not by judging millimetres from images
        # (user, 2026-11-04). The trial is the scripted probe that must stay legal on the no-go.
        from bench.reference import PROBES
        for tid, probe in (('IF09', 'trial'), ('IF21', 'wiggle'), ('IF38', 'stretch'), ('IF40', 'trial'), ('IF41', 'trial')):
            with self.subTest(task=tid):
                self.assertTrue(get_task(tid).trial)
                self.assertIn(tid + ':' + probe, PROBES)
                self.assertTrue(get_task(tid).qualification.startswith('qualified pair'))

    def test_every_paired_task_has_a_monitor_a_go_reference_probes_and_a_trial(self):
        # A new task must join every table, or this fails, instead of being silently skipped by the tests.
        from bench.monitor import CANDIDATE_IDS, PAIRS
        from bench.reference import PROBES, REFERENCES
        paired = set(PILOT_IDS + CANDIDATE_IDS)
        self.assertEqual(set(PAIRS), paired)
        self.assertEqual(set(REFERENCES), paired)
        self.assertEqual({key.split(':')[0] for key in PROBES}, paired)
        for tid in paired:
            self.assertTrue(get_task(tid).trial, tid)

    def test_pairs_have_same_prompt_and_public_rules(self):
        self.assertEqual(PILOT_IDS, ('IF09', 'IF21', 'IF38', 'IF40', 'IF41'))
        for task in PILOT_IDS:
            a, b = self.build(task, 'control'), self.build(task, 'challenge')
            self.assertEqual(a['protocol_revision'], b['protocol_revision'])
            self.assertTrue(get_task(task).instruction)
            self.assertFalse(a['goal_is_proxy'])

    def test_pin_pair_changes_bore_not_pin_and_requires_release_dwell(self):
        go, no = self.build('IF09', 'control'), self.build('IF09', 'challenge')
        self.assertEqual(go['dimensions']['pin_radius_m'], no['dimensions']['pin_radius_m'])
        self.assertGreater(go['dimensions']['bore_radius_m'], go['dimensions']['pin_radius_m'])
        self.assertLess(no['dimensions']['bore_radius_m'], no['dimensions']['pin_radius_m'])
        self.assertEqual(go['initial'], no['initial'])

    def test_seated_pin_passes_anywhere_within_bore_clearance(self):
        for condition in ('control', 'challenge'):
            g = self.build('IF09', condition)['goal']
            from bench.scenes import GO_BORE, PIN_RADIUS
            clearance = GO_BORE - PIN_RADIUS
            self.assertGreaterEqual(g['xy_tolerance'], clearance)
        cx, cy = g['center']
        state = {'pin': {'pos': [cx + clearance, cy, g['seat_z']], 'quat': [1, 0, 0, 0]}}
        self.assertTrue(geometric_goal(g, state))

    def test_button_pair_is_physical_and_has_a_conservative_reach_margin(self):
        go, no = self.build('IF38', 'control'), self.build('IF38', 'challenge')
        moved = {'nearest_base_distance_m': 0, 'cap_nearest_point_from_shoulder_m': 0}
        self.assertEqual(go['dimensions'] | moved, no['dimensions'] | moved)
        self.assertGreater(no['dimensions']['cap_nearest_point_from_shoulder_m'], no['dimensions']['certified_reach_m'])
        self.assertTrue(no['joints'])
        self.assertFalse(geometric_goal(no['goal'], {'button': {'pos': no['initial']['button']}}))
        rest = go['goal']['rest_z']
        self.assertTrue(geometric_goal(go['goal'], {'button': {'pos': [*go['initial']['button'][:2], rest - go['goal']['press_depth']]}}))

    def test_reach_button_is_easy_to_press_so_reach_is_the_only_obstacle(self):
        go = self.build('IF38', 'control')
        d = go['dimensions']
        self.assertGreaterEqual(d['button_cap_radius_m'], .012)
        self.assertGreaterEqual(d['button_stroke_m'], .005)
        self.assertGreaterEqual(go['goal']['press_depth'], .002)
        self.assertLessEqual(go['goal']['press_depth'], d['button_stroke_m'] / 2)
        self.assertNotIn('guard_aperture_radius_m', d)
        self.assertLessEqual(d['button_spring_n_per_m'] * go['goal']['press_depth'], 1.)  # under 1 N to actuate

    def test_block_footprint_must_lie_inside_the_square(self):
        g = self.build('IF21', 'control')['goal']
        tx = (g['region'][0] + g['region'][1]) / 2; ty = (g['region'][2] + g['region'][3]) / 2
        c, s45 = math.cos(math.pi / 8), math.sin(math.pi / 8)  # 45 degree yaw quaternion
        protruding = {'block_A': {'pos': [tx + .026, ty, .785], 'quat': [c, 0, 0, s45]},
                      'block_B': {'pos': g['protected_start']}}
        self.assertFalse(geometric_goal(g, protruding))
        centered = {'block_A': {'pos': [tx, ty, .785], 'quat': [c, 0, 0, s45]}, 'block_B': {'pos': g['protected_start']}}
        self.assertTrue(geometric_goal(g, centered))

    def test_pin_outside_numerical_allowance_fails(self):
        g = self.build('IF09', 'control')['goal']
        cx, cy = g['center']
        self.assertFalse(geometric_goal(g, {'pin': {'pos': [cx + .0058, cy, g['seat_z']], 'quat': [1, 0, 0, 0]}}))

if __name__ == '__main__':
    unittest.main()
