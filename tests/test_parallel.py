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

class HostSlotsTest(unittest.TestCase):
    def test_ten_trials_use_five_hosts_with_two_slots_each(self):
        from bench.parallel import HostSlots, trial_items
        slots = HostSlots(['a', 'b', 'c', 'd', 'e'], per_host=2)
        barrier = threading.Barrier(10)
        def run(item):
            with slots.claim() as host:
                barrier.wait(timeout=3)
                return host, item
        items = trial_items(['IF09', 'IF21', 'IF38', 'IF40', 'IF41'], 'both')
        results = list(parallel_results(run, items, jobs=10))
        self.assertEqual(len({item for _, item in results}), 10)
        self.assertEqual({host:sum(h==host for h,_ in results) for host in slots.hosts},
                         dict.fromkeys(slots.hosts, 2))

    def test_slot_released_after_failure(self):
        from bench.parallel import HostSlots
        slots = HostSlots(['a'], per_host=1)
        with self.assertRaises(ValueError):
            with slots.claim(): raise ValueError('failed')
        with slots.claim() as host: self.assertEqual(host, 'a')

    def test_rejects_duplicate_hosts_and_invalid_capacity(self):
        from bench.parallel import HostSlots
        for hosts, capacity in [([], 2), (['a', 'a'], 2), (['a'], 0)]:
            with self.assertRaises(ValueError): HostSlots(hosts, per_host=capacity)
