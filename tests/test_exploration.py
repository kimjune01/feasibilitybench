# SPDX-License-Identifier: GPL-3.0-only
import unittest
from bench.exploration import trial_labels

class ExplorationTest(unittest.TestCase):
    def test_candidates_require_explicit_exploration_for_models(self):
        with self.assertRaises(ValueError): trial_labels('IF06', model=True)
        labels=trial_labels('IF06',model=True,exploratory=True)
        self.assertFalse(labels['benchmark_eligible'])
        self.assertEqual(labels['qualification_status'],'unqualified_candidate')

    def test_scripted_candidates_and_pilot_keep_existing_access(self):
        self.assertFalse(trial_labels('IF06',model=False)['benchmark_eligible'])
        self.assertTrue(trial_labels('IF09',model=True)['benchmark_eligible'])

    def test_unknown_task_is_not_enabled_by_exploration(self):
        with self.assertRaises(ValueError): trial_labels('unknown',model=True,exploratory=True)
