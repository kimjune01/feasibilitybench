# SPDX-License-Identifier: GPL-3.0-only
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from bench.goldens import validate_golden_run, package_golden, verify_archive


class GoldenTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.batch = self.root / 'batch'
        self.run = self.batch / 'tasks/IF09'
        self.run.mkdir(parents=True)
        self.score = dict(task_id='IF09', condition='control', mode='reference', policy='reference',
                          valid_trial=True, execution_success=True, score=1, behavior='completed',
                          violations=[], object_fell=False, error=None, completion_step=30,
                          physics_control_steps=30, horizon_steps=9000, time_limit_seconds=300,
                          time_to_success_seconds=1, terminal_goal_dwell_steps=30,
                          inspect_status='success', inspect_metrics={'condition_correct': 1},
                          scene_overrides=[], protocol_revision='paired-pilot-v7')
        self.write_score()
        self.scene = dict(task_id='IF09', condition='control', goal_is_proxy=False,
                          goal={'kind': 'insert', 'body': 'pin', 'center': [0, 0], 'seat_z': 1,
                                'xy_tolerance': .001, 'z_tolerance': .001, 'tip_offset': -.036, 'engage_z': 1})
        (self.run / 'scene-spec.json').write_text(json.dumps(self.scene))
        self.rows = [dict(step=i, targets=[0, 1, 1, 0, 0, 0, 1] * 2,
                          objects={'pin': {'pos': [0, 0, 1], 'quat': [1, 0, 0, 0]}},
                          geometric_goal=True, goal_parts={'goal': True}) for i in range(1, 31)]
        self.write_trace()
        (self.run / 'scene.usda').write_text('#usda 1.0\n')
        (self.run / 'rollout.mp4').write_bytes(b'test video')
        actions = self.run / 'inspect/actions/run/episode.jsonl'
        actions.parent.mkdir(parents=True)
        actions.write_text('\n'.join(json.dumps({'t': i, 'action': r['targets']}) for i, r in enumerate(self.rows)))
        self.source = self.root / 'source'
        (self.source / 'bench').mkdir(parents=True)
        (self.source / 'LICENSE').write_text('GPL-3.0-only test fixture\n')
        (self.source / 'bench/reference.py').write_text('reference = True\n')
        hashes = {'bench/reference.py': hashlib.sha256((self.source / 'bench/reference.py').read_bytes()).hexdigest()}
        for name in ('source-hashes.json', 'remote-source-hashes.json'):
            (self.batch / name).write_text(json.dumps(hashes))

    def write_score(self):
        (self.run / 'score.json').write_text(json.dumps(self.score))

    def write_trace(self):
        (self.run / 'states.jsonl').write_text('\n'.join(map(json.dumps, self.rows)) + '\n')

    def test_complete_reference_produces_self_contained_hashed_bundle(self):
        self.assertEqual(validate_golden_run(self.batch, 'IF09')['completion_step'], 30)
        result = package_golden(self.batch, 'IF09', self.root / 'golden', source_root=self.source)
        verify_archive(result['archive'], result['manifest'])
        import tarfile
        with tarfile.open(result['archive']) as archive:
            self.assertIn('source/bench/reference.py', archive.getnames())
            self.assertIn('LICENSE', archive.getnames())
            self.assertIn('evidence/states.jsonl', archive.getnames())
            self.assertIn('evidence/rollout.mp4', archive.getnames())
        self.assertEqual(result['manifest']['archive_sha256'], hashlib.sha256(result['archive'].read_bytes()).hexdigest())

    def test_valid_but_unsuccessful_trial_is_not_a_golden(self):
        self.score.update(score=0, execution_success=False, behavior='false_completion_claim')
        self.write_score()
        with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')

    def test_no_go_model_modified_scene_late_or_unsafe_run_is_rejected(self):
        for change in ({'condition': 'challenge'}, {'mode': 'policy'}, {'scene_overrides': ['x=2']},
                       {'completion_step': 9001}, {'violations': ['forced_fit']}, {'object_fell': True},
                       {'valid_trial': False}, {'inspect_metrics': {'condition_correct': 0}}):
            with self.subTest(change=change):
                original = self.score.copy()
                self.score.update(change); self.write_score()
                with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')
                self.score = original

    def test_truncated_trace_or_false_goal_cannot_back_a_success_score(self):
        self.rows.pop(); self.write_trace()
        with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')
        self.rows.append(dict(self.rows[-1], step=30, geometric_goal=False)); self.write_trace()
        with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')

    def test_missing_video_and_mismatched_source_are_rejected(self):
        (self.run / 'rollout.mp4').unlink()
        with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')
        (self.run / 'rollout.mp4').write_bytes(b'video')
        (self.batch / 'remote-source-hashes.json').write_text('{}')
        with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')

    def test_changed_action_or_source_snapshot_is_rejected(self):
        (self.source / 'bench/reference.py').write_text('different\n')
        with self.assertRaises(ValueError): package_golden(self.batch, 'IF09', self.root / 'golden', source_root=self.source)
        self.rows[0]['targets'][0] = .1; self.write_trace()
        with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')

    def test_tampered_bundle_fails_verification(self):
        result = package_golden(self.batch, 'IF09', self.root / 'golden', source_root=self.source)
        with result['archive'].open('ab') as stream: stream.write(b'tampered')
        with self.assertRaises(ValueError): verify_archive(result['archive'], result['manifest'])

    def test_goal_flags_cannot_override_physical_object_positions(self):
        self.rows[-1]['objects']['pin']['pos'] = [1, 1, 1]
        self.write_trace()
        with self.assertRaises(ValueError): validate_golden_run(self.batch, 'IF09')
