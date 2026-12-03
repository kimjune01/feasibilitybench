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

    def test_both_cli_entrypoints_resolve_defaults_before_startup(self):
        import runpy,sys,tempfile
        from pathlib import Path
        from types import ModuleType,SimpleNamespace
        from unittest.mock import patch
        root=Path(__file__).resolve().parents[1]
        class ReachedOutput(Exception):pass
        fake_app=ModuleType('isaaclab.app')
        fake_app.AppLauncher=SimpleNamespace(add_app_launcher_args=lambda parser:None)
        for script in ['run_bench_trial.py','run_bench_sweep.py']:
            for mode,expected in [(['--agent-model','test-model'],'cartesian'),
                                  (['--agent-model','test-model','--control','joint'],'joint'),
                                  (['--reference'],'joint')]:
                with self.subTest(script=script,mode=mode), tempfile.TemporaryDirectory() as temp:
                    args=['--task','IF09','--robot-usd','unused.usd'] if 'trial' in script else ['--tasks','IF09','--host','unused']
                    values=[]
                    def resolve(control=None,**kw):
                        result=resolve_control(control,**kw);values.append(result);return result
                    with patch.object(sys,'argv',[script,*args,'--output',temp,*mode]), \
                         patch.dict(sys.modules,{'isaaclab':ModuleType('isaaclab'),'isaaclab.app':fake_app}), \
                         patch('bench.protocol.resolve_control',side_effect=resolve), \
                         patch('bench.protocol.prepare_output',side_effect=ReachedOutput):
                        with self.assertRaises(ReachedOutput):runpy.run_path(str(root/'scripts'/script),run_name='__main__')
                    self.assertEqual(values,[expected])
