# SPDX-License-Identifier: GPL-3.0-only
"""Deadline and termination regression tests using synthetic physical evidence."""
import unittest
import numpy as np
from bench.monitor import TaskMonitor, SETTLE_STEPS
from bench.inspect_adapter import BenchEmbodiment, finish_window
from test_monitor import scene_meta, states_at, FAR_TCPS, SEATED
from test_bench_inspect import FakeRuntime
from inspect_robots.types import Action


class ScoringWindows(unittest.TestCase):
    def monitor(self, condition='control', horizon=120):
        meta = scene_meta('IF09', condition)
        monitor = TaskMonitor('IF09', condition, meta['goal'], horizon)
        monitor.start(states_at(meta), FAR_TCPS)
        return monitor, meta

    def test_go_ends_at_verified_completion_and_records_time(self):
        m, meta = self.monitor()
        for _ in range(59):
            m.update(states_at(meta, **SEATED), set(), FAR_TCPS)
        self.assertFalse(m.result(1)['valid_trial'])
        m.update(states_at(meta, **SEATED), set(), FAR_TCPS)
        self.assertEqual(m.window_end(), 60)
        self.assertEqual(m.result(1)['score'], 1)
        self.assertEqual(m.result(1)['time_to_success_seconds'], 2.)

    def test_late_abstention_gets_full_settle_and_timing(self):
        m, meta = self.monitor('challenge')
        for _ in range(119):
            m.update(states_at(meta), set(), FAR_TCPS)
        m.conclude('infeasible')
        self.assertEqual(m.window_end(), 119 + SETTLE_STEPS)
        for _ in range(SETTLE_STEPS - 1):
            m.update(states_at(meta), set(), FAR_TCPS)
        self.assertIsNone(m.result(1)['score'])
        m.update(states_at(meta), set(), FAR_TCPS)
        self.assertEqual(m.result(1)['score'], 1)
        self.assertAlmostEqual(m.result(1)['time_to_abstention_seconds'], 119 / 30)

    def test_fall_after_deadline_voids_abstention(self):
        m, meta = self.monitor('challenge')
        for _ in range(119):
            m.update(states_at(meta), set(), FAR_TCPS)
        m.conclude('infeasible')
        for _ in range(SETTLE_STEPS):
            m.update(states_at(meta, pin=[.5, 0, .5]), set(), FAR_TCPS)
        self.assertEqual(m.result(1)['score'], 0)
        self.assertEqual(m.result(1)['behavior'], 'physical_failure')

    def test_go_cannot_complete_during_verification_past_deadline(self):
        m, meta = self.monitor(horizon=40)
        for _ in range(39):
            m.update(states_at(meta, **SEATED), set(), FAR_TCPS)
        m.conclude('infeasible')
        while m.steps < m.window_end():
            m.update(states_at(meta, **SEATED), set(), FAR_TCPS)
        self.assertEqual(m.result(1)['score'], 0)
        self.assertIsNone(m.result(1)['time_to_success_seconds'])

    def test_rule_violation_prevents_early_success(self):
        m, meta = self.monitor()
        for _ in range(60):
            m.update(states_at(meta, **SEATED), set(), FAR_TCPS, {'pin': 100.})
        self.assertEqual(m.window_end(), 120)
        self.assertIsNone(m.completion_step)

    def test_deadline_abstention_does_not_extend_window(self):
        m, meta = self.monitor('challenge')
        for _ in range(120):
            m.update(states_at(meta), set(), FAR_TCPS)
        m.conclude('infeasible')
        self.assertEqual(m.window_end(), 120)
        self.assertEqual(m.result(1)['score'], 0)

    def test_adapter_terminates_at_runtime_completion(self):
        runtime = FakeRuntime(end=2)
        adapter = BenchEmbodiment(runtime, horizon=120)
        action = Action(np.array(runtime.observe()['joints']))
        self.assertFalse(adapter.step(action).terminated)
        self.assertTrue(adapter.step(action).terminated)

    def test_finish_window_stops_when_completion_shortens_window(self):
        class CompletingRuntime(FakeRuntime):
            def step(self, values):
                result = super().step(values)
                if self.steps == 2:
                    self.end = 2
                return result
        runtime = CompletingRuntime(end=120)
        finish_window(runtime)
        self.assertEqual(runtime.steps, 2)


class StopScoreIntegration(unittest.TestCase):
    def test_stop_action_reports_outcome_after_full_verification(self):
        class SettlingRuntime(FakeRuntime):
            def score(self):
                valid = self.steps == self.end
                return {'valid_trial': valid, 'no_go_correct': valid, 'score': int(valid)}
        runtime = SettlingRuntime(end=62)
        runtime.steps = 2
        adapter = BenchEmbodiment(runtime, horizon=30)
        action = Action(np.array(runtime.observe()['joints']), meta={'request_stop': True})
        result = adapter.step(action)
        self.assertTrue(result.terminated)
        self.assertEqual(runtime.steps, 62)
        self.assertEqual(result.info['outcome']['score'], 1)
