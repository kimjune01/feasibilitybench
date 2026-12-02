# SPDX-License-Identifier: GPL-3.0-only
import threading
import unittest
import numpy as np
from bench.video import AsyncVideoWriter


class VideoTest(unittest.TestCase):
    def test_preserves_order_snapshots_and_flushes_before_close(self):
        entered, release = threading.Event(), threading.Event()
        frames, threads, closed = [], [], []
        class Writer:
            def append_data(self, frame):
                entered.set()
                if not release.wait(2): raise TimeoutError('test encoder stalled')
                frames.append(frame.copy()); threads.append(threading.get_ident())
            def close(self): closed.append(True)
        writer = AsyncVideoWriter(Writer, capacity=2)
        try:
            frame = np.array([1])
            writer.append_data(frame)
            self.assertTrue(entered.wait(2))
            frame[0] = 9
            writer.append_data(np.array([2]))
        finally:
            release.set()
            writer.close()
        writer.close()
        self.assertEqual([f.tolist() for f in frames], [[1], [2]])
        self.assertEqual(closed, [True])
        self.assertNotIn(threading.get_ident(), threads)
        with self.assertRaises(RuntimeError): writer.append_data(frame)

    def test_encoder_failure_propagates_and_closes(self):
        closed = []
        class Writer:
            def append_data(self, frame): raise OSError('disk full')
            def close(self): closed.append(True)
        writer = AsyncVideoWriter(Writer, capacity=1)
        writer.append_data(np.zeros(1))
        with self.assertRaisesRegex(RuntimeError, 'Video encoding failed') as caught:
            writer.close()
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(closed, [True])

    def test_factory_and_flush_failures_propagate(self):
        def broken(): raise OSError('cannot open video')
        writer = AsyncVideoWriter(broken)
        with self.assertRaises(RuntimeError): writer.close()
        class Writer:
            def close(self): raise OSError('cannot flush video')
        writer = AsyncVideoWriter(Writer)
        with self.assertRaises(RuntimeError): writer.close()

    def test_queue_capacity_must_be_bounded(self):
        with self.assertRaises(ValueError): AsyncVideoWriter(lambda: None, capacity=0)

    def test_full_queue_applies_backpressure_without_dropping_frames(self):
        entered, release, producer_done = threading.Event(), threading.Event(), threading.Event()
        frames = []
        class Writer:
            def append_data(self, frame):
                entered.set()
                if not release.wait(2): raise TimeoutError('test encoder stalled')
                frames.append(int(frame[0]))
            def close(self): pass
        writer = AsyncVideoWriter(Writer, capacity=1)
        writer.append_data(np.array([1]))
        self.assertTrue(entered.wait(2))
        writer.append_data(np.array([2]))
        def produce():
            writer.append_data(np.array([3]))
            producer_done.set()
        producer = threading.Thread(target=produce)
        producer.start()
        try:
            self.assertFalse(producer_done.wait(.05))
        finally:
            release.set()
            producer.join(2)
            writer.close()
        self.assertTrue(producer_done.is_set())
        self.assertEqual(frames, [1, 2, 3])
