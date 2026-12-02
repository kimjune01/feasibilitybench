# SPDX-License-Identifier: GPL-3.0-only
"""Bounded trial scheduling; finish active work before propagating an error."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from queue import Queue


def parallel_results(run, items, *, jobs=1):
    if jobs < 1:
        raise ValueError('jobs must be positive')
    source = iter(items)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = set()
        def submit():
            try:
                item = next(source)
            except StopIteration:
                return
            pending.add(pool.submit(run, item))
        for _ in range(jobs):
            submit()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            # Resolve the whole completed group before admitting more work.
            results = [future.result() for future in done]
            for result in results:
                yield result
            for _ in done:
                submit()


class HostSlots:
    """Lease host capacity across trial execution and evidence collection."""
    def __init__(self, hosts, *, per_host=2):
        self.hosts = tuple(hosts)
        if not self.hosts or len(set(self.hosts)) != len(self.hosts) or per_host < 1:
            raise ValueError('Unique hosts and positive per-host capacity are required')
        self.capacity = len(self.hosts) * per_host
        self._available = Queue()
        for _ in range(per_host):
            for host in self.hosts:
                self._available.put(host)

    @contextmanager
    def claim(self):
        host = self._available.get()
        try:
            yield host
        finally:
            self._available.put(host)


def trial_items(tasks, condition):
    conditions = ('control', 'challenge') if condition == 'both' else (condition,)
    return [(task, c) for task in tasks for c in conditions]
