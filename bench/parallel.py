# SPDX-License-Identifier: GPL-3.0-only
"""Bounded trial scheduling; finish active work before propagating an error."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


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
