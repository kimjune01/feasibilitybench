# SPDX-License-Identifier: GPL-3.0-only
"""Bounded, lossless background video encoding; no simulator APIs in the worker."""
from queue import Full, Queue
from threading import Thread

_STOP = object()


class AsyncVideoWriter:
    """Single-producer writer. Backpressure bounds memory without dropping frames."""
    def __init__(self, factory, capacity=8):
        if capacity < 1:
            raise ValueError('Video queue capacity must be positive')
        self._queue = Queue(maxsize=capacity)
        self._error = None
        self._closed = False
        self._worker = Thread(target=self._run, args=(factory,), name='bench-video', daemon=True)
        self._worker.start()

    def _run(self, factory):
        writer = None
        try:
            writer = factory()
            while True:
                frame = self._queue.get()
                if frame is _STOP:
                    break
                writer.append_data(frame)
        except BaseException as exc:
            self._error = exc
        finally:
            if writer is not None:
                try:
                    writer.close()
                except BaseException as exc:
                    if self._error is None:
                        self._error = exc

    def _check(self):
        if self._error is not None:
            raise RuntimeError('Video encoding failed') from self._error

    def _put(self, item):
        while True:
            self._check()
            try:
                self._queue.put(item, timeout=.05)
                return
            except Full:
                continue

    def append_data(self, frame):
        if self._closed:
            raise RuntimeError('Video writer is closed')
        self._put(frame.copy())

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._put(_STOP)
            finally:
                self._worker.join()
        self._check()
