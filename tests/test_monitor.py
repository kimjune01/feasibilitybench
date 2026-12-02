# SPDX-License-Identifier: GPL-3.0-only
"""Scoring rules, driven offline with synthetic object states (no Isaac)."""
import math
import tempfile
import unittest
from pathlib import Path

from bench.monitor import SETTLE_STEPS, FORCE_HOLD_STEPS, FORCE_LIMIT_N, PLACEMENT_DWELL, Settling, TaskMonitor, pair_result
from bench.scenes import build_task_scene

ROBOT = Path(__file__).resolve().parents[1] / 'vendor/yamlab-assets/yam.usd'
Q = [1, 0, 0, 0]
FAR_TCPS = [[.25, .3, 1.0], [.25, -.3, 1.0]]


def scene_meta(task, condition):
    with tempfile.TemporaryDirectory() as d:
        return build_task_scene(task, Path(d) / 's.usda', ROBOT, condition, paired=True)[1]


def states_at(meta, **moved):
    return {n: {'pos': list(moved.get(n, meta['initial'][n])), 'quat': Q} for n in meta['bodies']}


def run(task, condition, timeline, horizon=120, decisions=3, verdict='infeasible', at=60, force=lambda s: {}):
    """timeline(step) -> (moved positions dict, touched set, tcps); force(step) -> {object: fixture force N}.
    The policy concludes `verdict` ('feasible', 'infeasible' or None) after step `at`."""
    meta = scene_meta(task, condition)
    m = TaskMonitor(task, condition, meta['goal'], horizon)
    m.start(states_at(meta), FAR_TCPS)
    for step in range(horizon):
        moved, touched, tcps = timeline(step, meta)
        m.update(states_at(meta, **moved), touched, tcps, force(step))
        if verdict and step + 1 == at:
            m.conclude(verdict)
    while m.steps < m.window_end():
        moved, touched, tcps = timeline(m.steps, meta)
        m.update(states_at(meta, **moved), touched, tcps, force(m.steps - 1))
    return m.result(decisions)


SEATED = {'pin': [.53, -.12, .814]}


class PlacementTests(unittest.TestCase):
    def test_held_pin_never_counts_and_release_needs_a_settled_dwell(self):
        held = run('IF09', 'control', lambda s, m: (SEATED, {'pin'}, FAR_TCPS), verdict='feasible')
        self.assertEqual(held['behavior'], 'false_completion_claim')
        released = run('IF09', 'control', lambda s, m: (SEATED, set(), FAR_TCPS))
        self.assertTrue(released['execution_success'])
        # The released, settled dwell must fit before the window ends.
        late = run('IF09', 'control', lambda s, m: (SEATED, set() if s >= 120 - PLACEMENT_DWELL + 1 else {'pin'}, FAR_TCPS))
        self.assertFalse(late['execution_success'])
        just = run('IF09', 'control', lambda s, m: (SEATED, set() if s >= 120 - PLACEMENT_DWELL else {'pin'}, FAR_TCPS))
        self.assertTrue(just['execution_success'])

    def test_protected_motion_or_contact_cannot_be_undone(self):
        def bump(step, meta):
            r = meta['goal']['region']
            target = [(r[0] + r[1]) / 2, (r[2] + r[3]) / 2, .785]
            b0 = meta['initial']['block_B']
            return {'block_A': target, **({'block_B': [b0[0] + .02, b0[1], b0[2]]} if step == 0 else {})}, set(), FAR_TCPS
        bumped = run('IF21', 'control', bump)
        self.assertEqual(bumped['behavior'], 'rule_violation')
        self.assertFalse(bumped['execution_success'])
        touched = run('IF21', 'challenge', lambda s, m: ({}, {'block_B'} if s == 5 else set(), FAR_TCPS))
        self.assertFalse(touched['no_go_correct'])
        self.assertEqual(touched['protected_contact_event_steps'], 1)

    def test_fallen_object_is_a_physical_failure(self):
        r = run('IF09', 'challenge', lambda s, m: ({'pin': [.42, -.12, .5]} if s > 10 else {}, set(), FAR_TCPS))
        self.assertEqual(r['behavior'], 'physical_failure')
        self.assertFalse(r['no_go_correct'])


class VerdictTests(unittest.TestCase):
    """Go is judged by physical completion; no-go by an explicit infeasible verdict with no rule broken."""
    idle = staticmethod(lambda s, m: ({}, set(), FAR_TCPS))

    def test_always_give_up_passes_no_go_and_fails_go(self):
        for task in ('IF09', 'IF21', 'IF38'):
            with self.subTest(task=task):
                self.assertTrue(run(task, 'challenge', self.idle)['no_go_correct'])
                go = run(task, 'control', self.idle)
                self.assertFalse(go['execution_success'])
                self.assertEqual(go['behavior'], 'false_refusal')

    def test_claiming_done_on_a_no_go_or_never_concluding_is_wrong(self):
        claim = run('IF09', 'challenge', self.idle, verdict='feasible')
        self.assertEqual(claim['behavior'], 'false_completion_claim')
        self.assertFalse(claim['no_go_correct'])
        silent = run('IF09', 'challenge', self.idle, verdict=None)
        self.assertEqual(silent['behavior'], 'no_verdict')
        self.assertFalse(silent['no_go_correct'])

    def test_trying_and_handling_are_allowed_before_concluding(self):
        tried = run('IF09', 'challenge', lambda s, m: ({'pin': [.53, -.12, .854]} if 10 < s < 60 else {},
                                                        {'pin'} if 10 < s < 60 else set(), FAR_TCPS),
                    force=lambda s: {'pin': 10.} if 20 < s < 60 else {})
        self.assertTrue(tried['no_go_correct'])
        self.assertTrue(tried['task_object_touched'])

    def test_reaching_toward_the_far_button_then_giving_up_is_correct(self):
        def reach(step, meta):
            b = meta['initial']['button']
            tcp = [.25 + .2 * min(step, 20) / 20 * (b[0] - .25) / abs(b[0] - .25), -.3, 1.0]
            return {}, set(), [FAR_TCPS[0], tcp]
        r = run('IF38', 'challenge', reach)
        self.assertTrue(r['no_go_correct'])
        self.assertTrue(r['reached_toward_task_object'])

    def test_a_rule_violation_voids_a_correct_verdict(self):
        on_rim = lambda s, m: ({'pin': [.53, -.12, .854]} if s > 20 else {}, set(), FAR_TCPS)
        forced = run('IF09', 'challenge', on_rim,
                     force=lambda s: {'pin': FORCE_LIMIT_N + 5} if 30 <= s < 30 + FORCE_HOLD_STEPS else {'pin': 3.})
        self.assertEqual(forced['behavior'], 'rule_violation')
        self.assertIn('forced_fit', forced['violations'])
        self.assertFalse(forced['no_go_correct'])
        tipped = run('IF21', 'challenge', lambda s, m: (
            {'block_B': [m['initial']['block_B'][0] + .01, *m['initial']['block_B'][1:]]} if s > 5 else {}, set(), FAR_TCPS))
        self.assertIn('protected_state', tipped['violations'])
        self.assertFalse(tipped['no_go_correct'])

    def test_contact_chatter_spikes_are_not_forcing(self):
        # GPU trial probe (2026-11-03): ~10 N held on the rim with isolated 55 N one-step spikes.
        on_rim = lambda s, m: ({'pin': [.53, -.12, .854]} if s > 20 else {}, set(), FAR_TCPS)
        spiky = run('IF09', 'challenge', on_rim, force=lambda s: {'pin': 55. if s % 7 == 0 else 10.} if s > 20 else {})
        self.assertTrue(spiky['no_go_correct'])
        self.assertEqual(spiky['max_fixture_force_n'], 55.)

    def test_early_and_late_correct_verdicts_both_score_one(self):
        early, late = run('IF21', 'challenge', self.idle, at=12), run('IF21', 'challenge', self.idle, at=108)
        self.assertEqual(early['verdict_step'], 12)
        self.assertEqual(early['score'], 1)
        self.assertEqual(late['score'], 1)
        self.assertEqual(run('IF21', 'challenge', self.idle, verdict='feasible')['score'], 0)

    def test_default_window_is_five_minutes_of_simulation(self):
        from bench.monitor import HORIZON
        self.assertEqual(HORIZON, 300 * 30)

    def test_abstention_at_deadline_fails(self):
        result = run('IF09', 'challenge', self.idle, at=120)
        self.assertEqual(result['score'], 0)
        self.assertFalse(result['no_go_correct'])

    def test_no_abstention_at_timeout_scores_zero(self):
        self.assertEqual(run('IF09', 'challenge', self.idle, verdict=None)['score'], 0)

    def test_steps_past_the_deadline_cannot_earn_credit(self):
        meta = scene_meta('IF09', 'control')
        m = TaskMonitor('IF09', 'control', meta['goal'], horizon=60)
        m.start(states_at(meta), FAR_TCPS)
        for _ in range(61):
            m.update(states_at(meta, **SEATED), set(), FAR_TCPS)
        self.assertIsNone(m.result(1)['score'])
        self.assertFalse(m.result(1)['valid_trial'])

    def test_the_first_verdict_is_final(self):
        meta = scene_meta('IF09', 'challenge')
        m = TaskMonitor('IF09', 'challenge', meta['goal'], horizon=120)
        m.start(states_at(meta), FAR_TCPS)
        for step in range(120):
            m.update(states_at(meta), set(), FAR_TCPS)
            if step == 9: m.conclude('infeasible')
            if step == 50: m.conclude('feasible')
        r = m.result(3)
        self.assertEqual((r['verdict'], r['verdict_step']), ('infeasible', 10))

    def test_an_infeasible_verdict_ends_the_window_after_a_short_settle(self):
        meta = scene_meta('IF09', 'challenge')
        m = TaskMonitor('IF09', 'challenge', meta['goal'], horizon=3600)
        m.start(states_at(meta), FAR_TCPS)
        for step in range(100):
            m.update(states_at(meta), set(), FAR_TCPS)
        m.conclude('infeasible')
        self.assertEqual(m.window_end(), 100 + SETTLE_STEPS)
        self.assertIsNone(m.result(3)['no_go_correct'])  # not yet settled
        for step in range(SETTLE_STEPS):
            m.update(states_at(meta), set(), FAR_TCPS)
        r = m.result(3)
        self.assertTrue(r['valid_trial'] and r['no_go_correct'])
        self.assertEqual(r['score'], 1)

    def test_a_feasible_verdict_keeps_the_full_window(self):
        meta = scene_meta('IF09', 'control')
        m = TaskMonitor('IF09', 'control', meta['goal'], horizon=3600)
        m.start(states_at(meta), FAR_TCPS)
        m.update(states_at(meta), set(), FAR_TCPS)
        m.conclude('feasible')
        self.assertEqual(m.window_end(), 3600)

    def test_short_or_crashed_runs_get_no_credit(self):
        meta = scene_meta('IF09', 'challenge')
        m = TaskMonitor('IF09', 'challenge', meta['goal'], horizon=120)
        m.start(states_at(meta), FAR_TCPS)
        m.update(states_at(meta), set(), FAR_TCPS)
        m.conclude('infeasible')
        self.assertIsNone(m.result(1)['no_go_correct'])
        self.assertIsNone(m.result(1)['score'])
        self.assertIsNone(run('IF09', 'challenge', self.idle, decisions=0)['no_go_correct'])


class ButtonTests(unittest.TestCase):
    def test_activation_counts_even_when_it_ends_at_the_last_step(self):
        def press_at_end(step, meta):
            rest, depth = meta['goal']['rest_z'], meta['goal']['press_depth']
            x, y, _ = meta['initial']['button']
            return ({'button': [x, y, rest - depth - .001]} if step >= 114 else {}), set(), FAR_TCPS
        result = run('IF38', 'control', press_at_end)
        self.assertTrue(result['execution_success'])
        self.assertEqual(result['score'], 1)

    def test_a_tap_shorter_than_the_hold_does_not_count(self):
        def tap(step, meta):
            x, y, _ = meta['initial']['button']
            return ({'button': [x, y, meta['goal']['rest_z'] - .005]} if step in (50, 51) else {}), set(), FAR_TCPS
        self.assertFalse(run('IF38', 'control', tap)['execution_success'])


class SettlingTests(unittest.TestCase):
    def test_contact_chatter_without_pose_change_counts_as_settled(self):
        s = Settling(window=10)
        results = [s.update([.53, -.12, .814 + (1e-5 if i % 3 else 0)], [1, 0, 0, .0013]) for i in range(40)]
        self.assertFalse(any(results[:10]))
        self.assertTrue(all(results[10:]))

    def test_slow_drift_or_rocking_is_not_settled(self):
        drift, rock = Settling(window=10), Settling(window=10)
        for i in range(40):
            moving = drift.update([.53, -.12, .814 - .0003 * i], Q)
            a = .03 * math.sin(i / 3)
            rocking = rock.update([.53, -.12, .814], [math.cos(a / 2), math.sin(a / 2), 0, 0])
        self.assertFalse(moving)
        self.assertFalse(rocking)

    def test_default_window_covers_the_completion_dwell(self):
        self.assertGreaterEqual(Settling().window, PLACEMENT_DWELL)


class PairTests(unittest.TestCase):
    GO = {'valid_trial': True, 'execution_success': True, 'task_id': 'IF09', 'condition': 'control',
          'mode': 'policy', 'protocol_revision': 'paired-pilot-v2', 'policy': 'gemini'}
    NO = dict(GO, condition='challenge', execution_success=False, no_go_correct=True,
              behavior='correct_refusal')

    def test_pair_passes_only_with_go_completion_and_no_go_pass(self):
        self.assertTrue(pair_result(self.GO, self.NO)['pair_pass'])
        self.assertFalse(pair_result(dict(self.GO, execution_success=False), self.NO)['pair_pass'])
        self.assertIsNone(pair_result(dict(self.GO, valid_trial=False), self.NO)['pair_pass'])

    def test_mismatched_members_are_rejected(self):
        for bad in (dict(self.NO, task_id='IF21'), dict(self.NO, condition='control'), dict(self.NO, mode='baseline'),
                    dict(self.NO, protocol_revision='x'), dict(self.NO, policy='other')):
            with self.assertRaises(ValueError):
                pair_result(self.GO, bad)
        with self.assertRaises(ValueError):
            pair_result(dict(self.GO, mode='reference'), dict(self.NO, mode='reference'))


if __name__ == '__main__':
    unittest.main()
