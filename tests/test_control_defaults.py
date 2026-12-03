# SPDX-License-Identifier: GPL-3.0-only
"""The runner exposes one model interface, with no legacy control switch."""
import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class ControlInterfaceTest(unittest.TestCase):
    def test_removed_control_switch_is_rejected_before_startup(self):
        root = Path(__file__).resolve().parents[1]
        fake_app = ModuleType('isaaclab.app')
        fake_app.AppLauncher = SimpleNamespace(add_app_launcher_args=lambda parser: None)
        for script in ('run_bench_trial.py', 'run_bench_sweep.py'):
            for control in ('joint', 'cartesian'):
                with self.subTest(script=script, control=control), tempfile.TemporaryDirectory() as temp:
                    args = (['--task', 'IF09', '--robot-usd', 'unused.usd'] if 'trial' in script
                            else ['--tasks', 'IF09', '--host', 'unused'])
                    stderr = io.StringIO()
                    with patch.object(sys, 'argv', [script, *args, '--output', temp,
                                                   '--agent-model', 'test-model', '--control', control]), \
                         patch.dict(sys.modules, {'isaaclab': ModuleType('isaaclab'), 'isaaclab.app': fake_app}), \
                         patch('bench.protocol.prepare_output', side_effect=AssertionError('startup reached')) as prepare, contextlib.redirect_stderr(stderr):
                        with self.assertRaises(SystemExit) as exc:
                            runpy.run_path(str(root / 'scripts' / script), run_name='__main__')
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn('unrecognized arguments: --control', stderr.getvalue())
                    prepare.assert_not_called()
