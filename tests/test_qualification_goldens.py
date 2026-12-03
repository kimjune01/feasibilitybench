# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts import qualify


class QualificationGoldenTests(unittest.TestCase):
    def test_zero_exit_without_successful_golden_fails_qualification(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(qualify, 'ROOT', Path(temp)), \
             patch.object(qualify.sys, 'argv', ['qualify.py', 'IF09', '--skip-sync']), \
             patch.object(qualify, 'runs', return_value=[('reference', ['--reference', '--condition', 'control'])]), \
             patch.object(qualify.subprocess, 'run', return_value=SimpleNamespace(stdout='revision', returncode=0)), \
             patch.object(qualify, 'package_golden', create=True, side_effect=ValueError('Reference did not complete')) as golden:
            with self.assertRaises(SystemExit): qualify.main()
            golden.assert_called_once()

    def test_dry_run_never_packages_or_starts_a_simulator(self):
        with patch.object(qualify.sys, 'argv', ['qualify.py', 'IF09', '--dry-run']), \
             patch.object(qualify.subprocess, 'run', return_value=SimpleNamespace(stdout='revision', returncode=0)) as run, \
             patch.object(qualify, 'package_golden', create=True) as golden:
            qualify.main()
            self.assertEqual(run.call_count, 1)  # git revision only
            golden.assert_not_called()
