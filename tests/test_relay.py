# SPDX-License-Identifier: GPL-3.0-only
import subprocess
import unittest

from bench.relay import SSH_FAILURE, process_alive, run_ssh


def fake(codes):
    calls = []
    def runner(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, codes[len(calls) - 1], '', '')
    return runner, calls


class RelayTest(unittest.TestCase):
    def test_retries_transport_failures_only(self):
        runner, calls = fake([SSH_FAILURE, SSH_FAILURE, 0])
        self.assertEqual(run_ssh(['ssh', 'h', 'true'], runner=runner, delay=0).returncode, 0)
        self.assertEqual(len(calls), 3)
        runner, calls = fake([1])
        self.assertEqual(run_ssh(['ssh', 'h', 'false'], runner=runner, delay=0).returncode, 1)
        self.assertEqual(len(calls), 1)

    def test_persistent_transport_failure_raises(self):
        runner, _ = fake([SSH_FAILURE] * 5)
        with self.assertRaises(ConnectionError):
            run_ssh(['ssh', 'h', 'true'], runner=runner, attempts=5, delay=0)

    def test_liveness_distinguishes_dead_process_from_ssh_reset(self):
        runner, _ = fake([SSH_FAILURE, 0])
        self.assertTrue(process_alive(['ssh', 'h'], 42, runner=runner, delay=0))
        runner, _ = fake([1])
        self.assertFalse(process_alive(['ssh', 'h'], 42, runner=runner, delay=0))


class EvidenceTransferTest(unittest.TestCase):
    def test_resumes_after_timeout_and_rsync_transport_failure(self):
        from bench.relay import collect_evidence
        calls = []
        def runner(cmd, **kw):
            calls.append((cmd, kw))
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(cmd, kw['timeout'])
            return subprocess.CompletedProcess(cmd, 12 if len(calls) == 2 else 0, '', '')
        collect_evidence('host:/results/', '/local/', runner=runner, delay=0, timeout=600)
        self.assertEqual(len(calls), 3)
        for cmd, kw in calls:
            self.assertIn('--partial', cmd)
            self.assertEqual(kw['timeout'], 600)
            self.assertEqual(cmd[-2:], ['host:/results/', '/local/'])

    def test_does_not_retry_permission_or_file_errors(self):
        from bench.relay import collect_evidence
        runner, calls = fake([23])
        with self.assertRaises(subprocess.CalledProcessError):
            collect_evidence('host:/results/', '/local/', runner=runner, delay=0)
        self.assertEqual(len(calls), 1)

    def test_exhausted_timeouts_remain_errors(self):
        from bench.relay import collect_evidence
        def runner(cmd, **kw):
            raise subprocess.TimeoutExpired(cmd, kw['timeout'])
        with self.assertRaises(subprocess.TimeoutExpired):
            collect_evidence('host:/results/', '/local/', runner=runner, attempts=2, delay=0)


if __name__ == '__main__':
    unittest.main()
