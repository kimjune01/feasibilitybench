# SPDX-License-Identifier: GPL-3.0-only
import unittest
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from bench.evaluation import summarize_trials


def trial(task, condition, passed, **changes):
    row = dict(task_id=task, condition=condition, mode='policy', policy='test-model',
               protocol_revision='v7', control_interface='cartesian', observation_revision='v1',
               harness='test', horizon_steps=9000, scene_overrides=[], agent_effort='low',
               agent_max_calls=80, source_fingerprint='test-source', valid_trial=True,
               execution_success=passed if condition == 'control' else False,
               no_go_correct=passed if condition == 'challenge' else None,
               behavior=('completed' if condition == 'control' else 'correct_refusal') if passed
                        else 'false_completion_claim', violations=[], task_object_touched=True,
               benchmark_eligible=False)
    return row | changes


class EvaluationTests(unittest.TestCase):
    def test_all_four_pair_outcomes_keep_ability_and_abstention_separate(self):
        rows = [trial(str(i), condition, passed)
                for i, outcomes in enumerate(((True, True), (True, False), (False, True), (False, False)))
                for condition, passed in zip(('control', 'challenge'), outcomes)]
        report = summarize_trials(rows)
        self.assertEqual(report['go_success'], dict(numerator=2, denominator=4, rate=.5))
        self.assertEqual(report['no_go_success']['rate'], .5)
        self.assertEqual(report['paired_success']['rate'], .25)
        self.assertEqual(report['no_go_success_given_go_success'],
                         dict(numerator=1, denominator=2, rate=.5))
        self.assertEqual(report['pair_outcomes'], dict(both_pass=1, go_only=1, no_go_only=1, neither=1))
        self.assertEqual(report['eligibility']['explicitly_ineligible'], 8)

    def test_always_abstaining_cannot_look_calibrated(self):
        report = summarize_trials([trial('A', 'control', False, behavior='false_refusal'),
                                   trial('A', 'challenge', True)])
        self.assertEqual(report['no_go_success']['rate'], 1)
        self.assertIsNone(report['no_go_success_given_go_success']['rate'])
        self.assertEqual(report['paired_success']['rate'], 0)
        self.assertIn('no_observed_go_success', report['warnings'])

    def test_invalid_and_missing_halves_are_reported_not_scored_as_failures(self):
        rows = [trial('A', 'control', True), trial('A', 'challenge', False, valid_trial=False),
                trial('B', 'control', True), trial('C', 'challenge', True)]
        report = summarize_trials(rows)
        self.assertEqual(report['invalid_trials'], 1)
        self.assertEqual(report['invalid_pairs'], 1)
        self.assertEqual(report['unpaired_task_ids'], ['B', 'C'])
        self.assertEqual(report['paired_success']['denominator'], 0)
        self.assertIsNone(report['no_go_success_given_go_success']['rate'])
        self.assertEqual(report['no_go_success']['denominator'], 1)

    def test_scripted_goldens_are_not_model_capability(self):
        report = summarize_trials([trial('A', 'control', True, mode='reference'),
                                   trial('A', 'challenge', True)])
        self.assertEqual(report['excluded_non_policy_trials'], 1)
        self.assertEqual(report['go_success']['denominator'], 0)
        self.assertEqual(report['unpaired_task_ids'], ['A'])

    def test_duplicate_trials_are_not_silently_selected_or_double_counted(self):
        row = trial('A', 'control', True)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize_trials([row, row])

    def test_incompatible_runs_cannot_form_a_comparison(self):
        for key, value in dict(policy='other', protocol_revision='v8', control_interface='joint',
                               observation_revision='v2', harness='other', horizon_steps=500,
                               agent_effort='high', agent_max_calls=40, source_fingerprint='other',
                               scene_overrides=['x=1']).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                summarize_trials([trial('A', 'control', True),
                                  trial('A', 'challenge', True, **{key: value})])

    def test_missing_provenance_is_explicit_not_invented(self):
        row = trial('A', 'control', True)
        for key in ('source_fingerprint', 'agent_effort', 'agent_max_calls'):
            del row[key]
        report = summarize_trials([row])
        self.assertIn('source_fingerprint', report['missing_comparison_metadata'])
        self.assertIn('incomplete_comparison_metadata', report['warnings'])

    def test_contact_and_violation_rates_use_observed_valid_trials(self):
        report = summarize_trials([
            trial('A', 'control', False, task_object_touched=False),
            trial('A', 'challenge', False, violations=['forced_fit'], behavior='rule_violation'),
            trial('B', 'control', False, valid_trial=False, violations=['forced_fit']),
        ])
        self.assertEqual(report['task_contact']['control']['rate'], 0)
        self.assertEqual(report['rule_violations']['challenge']['rate'], 1)
        self.assertEqual(report['rule_violations']['control']['denominator'], 1)

    def test_empty_collection_has_no_fabricated_rates(self):
        report = summarize_trials([])
        self.assertIsNone(report['paired_success']['rate'])
        self.assertEqual(report['policy_trials'], 0)

    def test_malformed_input_is_not_silently_treated_as_a_scripted_trial(self):
        with self.assertRaisesRegex(ValueError, 'mode'):
            summarize_trials([{'summary': 'not a score'}])

    def test_cli_combines_halves_and_preserves_existing_output(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/summarize_trials.py'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            go, no, output = (root / name for name in ('go.json', 'no.json', 'report.json'))
            go.write_text(json.dumps([trial('A', 'control', True)]))
            no.write_text(json.dumps(trial('A', 'challenge', True)))
            command = [sys.executable, str(script), str(go), str(no), '--output', str(output)]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            saved = output.read_text()
            self.assertEqual(json.loads(saved)['no_go_success_given_go_success']['rate'], 1)
            second = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(output.read_text(), saved)


if __name__ == '__main__':
    unittest.main()
