# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the real sweep CLI with fake transports, without GPU spending."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class SweepParallelTest(unittest.TestCase):
    def test_ten_paired_trials_collect_separate_evidence_across_hosts(self):
        self.check_sweep(['--reference'], 'joint')

    def test_model_sweep_uses_cartesian_without_a_control_switch(self):
        self.check_sweep(['--agent-model', 'test-model'], 'cartesian')

    def check_sweep(self, mode, control):
        launches = []
        files=list((ROOT/'bench').glob('*.py'))+[ROOT/'screw_scene.py',ROOT/'scripts/run_bench_trial.py']
        listing='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(ROOT)) for p in files)
        def ssh(cmd, **kwargs):
            if 'nohup env' in cmd[-1]: launches.append(cmd[-1])
            text=listing if 'sha256sum' in cmd[-1] else '42'
            return subprocess.CompletedProcess(cmd,0,text,'')
        def collect(source, destination, **kwargs):
            dest=Path(destination)
            if source.endswith('/'):
                index=int(source.rstrip('/').rsplit('/',1)[1])
                (dest/'score.json').write_text(json.dumps({
                    'valid_trial':True,'score':index%2,'behavior':'test',
                    'mode':'policy' if control=='cartesian' else 'reference',
                    'policy':'agent:test-model' if control=='cartesian' else 'reference',
                    'protocol_revision':'v7','control_interface':control,'observation_revision':'v1',
                    'harness':'test','horizon_steps':9000,'scene_overrides':[],
                    'agent_effort':'high','agent_max_calls':40,
                    'execution_success':False,'no_go_correct':bool(index%2),
                    'violations':[],'task_object_touched':False,
                }))
            else: dest.write_text('test runtime log')
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'batch'
            argv=['run_bench_sweep.py','--tasks','IF09,IF21,IF38,IF40,IF41',
                  '--condition','both',*mode,'--jobs','10','--output',str(out)]
            for host in ['a','b','c','d','e']: argv+=['--host',host]
            with patch.object(sys,'argv',argv), patch('bench.relay.run_ssh',side_effect=ssh), \
                 patch('bench.relay.process_alive',return_value=False), \
                 patch('bench.relay.collect_evidence',side_effect=collect):
                runpy.run_path(str(ROOT/'scripts/run_bench_sweep.py'),run_name='__main__')
            scores=json.loads((out/'summary.json').read_text())
            self.assertEqual(len(scores),10)
            self.assertEqual(len({(s['task_id'],s['condition']) for s in scores}),10)
            self.assertEqual(len(list(out.glob('tasks/*/*/score.json'))),10)
            self.assertEqual(set(json.loads((out/'remote-source-hashes.json').read_text())),set('abcde'))
            self.assertTrue(all(s['host'] in 'abcde' for s in scores))
            batch=json.loads((out/'batch.json').read_text())
            self.assertEqual(batch['control_interface'],control)
            self.assertEqual(len(launches),10)
            self.assertTrue(all('--control' not in cmd for cmd in launches))
            self.assertTrue(all(mode[0] in cmd for cmd in launches))
            if control=='cartesian':
                diagnostics=json.loads((out/'diagnostics.json').read_text())
                self.assertEqual(diagnostics['go_success']['rate'],0)
                self.assertEqual(diagnostics['no_go_success']['rate'],1)
                self.assertEqual(diagnostics['paired_success']['denominator'],5)
                self.assertIsNone(diagnostics['no_go_success_given_go_success']['rate'])
                self.assertEqual(diagnostics['missing_comparison_metadata'],[])
            else:
                self.assertFalse((out/'diagnostics.json').exists())
