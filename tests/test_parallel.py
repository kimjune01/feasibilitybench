# SPDX-License-Identifier: GPL-3.0-only
import threading
import unittest
from bench.parallel import parallel_results


class ParallelTest(unittest.TestCase):
    def test_bounded_concurrency_returns_every_result(self):
        lock = threading.Lock()
        barrier = threading.Barrier(2)
        active = peak = 0
        def run(i):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            barrier.wait(timeout=2)
            with lock: active -= 1
            return i * 2
        self.assertEqual(sorted(parallel_results(run, range(4), jobs=2)), [0, 2, 4, 6])
        self.assertEqual(peak, 2)

    def test_failure_stops_new_jobs_and_waits_for_active_work(self):
        started = []
        def run(i):
            started.append(i)
            raise ValueError('trial failed')
        with self.assertRaisesRegex(ValueError, 'trial failed'):
            list(parallel_results(run, range(10), jobs=1))
        self.assertEqual(started, [0])

    def test_invalid_worker_count(self):
        with self.assertRaises(ValueError):
            list(parallel_results(lambda x:x, [], jobs=0))
