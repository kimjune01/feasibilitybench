# SPDX-License-Identifier: GPL-3.0-only
import unittest
from bench.protocol import resolve_control


class ControlDefaultsTest(unittest.TestCase):
    def test_model_defaults_to_cartesian(self):
        self.assertEqual(resolve_control(None, model=True), 'cartesian')

    def test_scripted_runs_keep_joint_control(self):
        self.assertEqual(resolve_control(None, model=False), 'joint')

    def test_explicit_model_override_is_preserved(self):
        self.assertEqual(resolve_control('joint', model=True), 'joint')
        self.assertEqual(resolve_control('cartesian', model=True), 'cartesian')

    def test_scripted_cartesian_is_rejected_before_launch(self):
        with self.assertRaises(ValueError):resolve_control('cartesian', model=False)

    def test_unknown_control_is_rejected(self):
        with self.assertRaises(ValueError):resolve_control('typo', model=True)
