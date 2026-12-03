# SPDX-License-Identifier: GPL-3.0-only
"""Retired experiments cannot be selected as benchmark tasks."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bench.catalog import get_task
from bench.monitor import CANDIDATE_IDS, PILOT_IDS

ROOT = Path(__file__).resolve().parents[1]


class TaskRosterTests(unittest.TestCase):
    def test_retired_disc_is_not_selectable(self):
        with self.assertRaises(StopIteration):
            get_task('IF42')
        self.assertNotIn('IF42', PILOT_IDS + CANDIDATE_IDS)

    def test_all_twenty_active_pairs_have_retained_go_manifests(self):
        active = set(PILOT_IDS + CANDIDATE_IDS)
        self.assertEqual(len(active), 20)
        self.assertEqual(active, {p.stem for p in (ROOT / 'goldens').glob('IF*.json')})

    def test_sweep_rejects_retired_task_before_connecting_to_a_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run([
                sys.executable, str(ROOT / 'scripts/run_bench_sweep.py'),
                '--host', 'unused.invalid', '--tasks', 'IF42', '--reference',
                '--output', str(Path(tmp) / 'run'),
            ], capture_output=True, text=True, timeout=10)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('Unknown or repeated tasks', run.stderr)
