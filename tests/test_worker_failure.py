import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from neva_voice.lifecycle import DaemonLifecycle
from neva_voice.protocol import DaemonState, ErrorCode, ProtocolError
from neva_voice.task_queue import TaskQueue
from neva_voice.worker import InferenceWorker


class WorkerFailureTests(unittest.TestCase):
    def setUp(self):
        self.queue = TaskQueue()
        self.lifecycle = DaemonLifecycle(self.queue)
        self.output = Path("mock.wav")

    def submit(self, text):
        return self.lifecycle.submit(text, self.output, None)

    def start_worker(self, engine):
        worker = InferenceWorker(
            lambda: engine, self.queue, on_failure=self.lifecycle.fail_worker
        )
        worker.start()
        self.addCleanup(worker.stop)
        self.lifecycle.finish_initialization(worker.startup_error)
        return worker

    def test_recoverable_task_failure_keeps_worker_ready(self):
        engine = Mock()
        engine.generate.side_effect = [RuntimeError("Recoverable"), self.output]
        worker = self.start_worker(engine)
        with self.assertLogs("neva_voice.worker", level="ERROR"):
            failed = self.submit("bad")
            completed = self.submit("good")
            self.assertEqual(self.queue.wait(failed["id"], 2)["error"], "Recoverable")
            self.assertEqual(self.queue.wait(completed["id"], 2)["status"], "completed")

        self.assertTrue(worker.is_alive)
        self.assertEqual(self.lifecycle.state, DaemonState.READY)
        self.assertFalse(self.queue.stats()["closed"])

    def test_fatal_worker_exit_aborts_all_tasks(self):
        entered, release = Event(), Event()
        engine = Mock()

        def generate(**kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test gate timed out")
            raise SystemExit("Injected fatal exit")

        engine.generate.side_effect = generate
        worker = self.start_worker(engine)
        self.addCleanup(release.set)
        running = self.submit("fatal")
        self.assertTrue(entered.wait(2))
        pending = self.submit("pending")

        with (
            self.assertLogs("neva_voice.worker", level="ERROR"),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            futures = [
                pool.submit(self.queue.wait, task["id"], 5)
                for task in (running, pending)
            ]
            release.set()
            for future in futures:
                self.assertEqual(future.result(timeout=2)["status"], "failed")
            worker.stop()

        self.assertFalse(worker.is_alive)
        self.assertEqual(self.lifecycle.state, DaemonState.FAILED)
        self.assertIn("SystemExit", self.lifecycle.snapshot()["failure_reason"])
        self.assertEqual(self.queue.stats()["failed"], 2)
        self.assertEqual(self.queue.stats()["pending"], 0)
        self.assertEqual(self.queue.stats()["running"], 0)
        self.assertEqual(engine.generate.call_count, 1)
        with self.assertRaises(ProtocolError) as error:
            self.submit("late")
        self.assertEqual(error.exception.code, ErrorCode.SERVICE_NOT_READY)

    def test_unexpected_queue_exception_is_fatal(self):
        engine = Mock()
        worker = self.start_worker(engine)
        # An exception after generation is a worker-loop failure, not a task failure.
        with (
            patch.object(self.queue, "complete", side_effect=RuntimeError("queue fault")),
            self.assertLogs("neva_voice.worker", level="ERROR"),
        ):
            task = self.submit("hello")
            result = self.queue.wait(task["id"], 2)
            worker.stop()

        self.assertEqual(result["status"], "failed")
        self.assertEqual(self.lifecycle.state, DaemonState.FAILED)

    def test_failure_during_stop_preserves_stopping_and_aborts(self):
        self.lifecycle.finish_initialization(None)
        running = self.submit("running")
        self.queue.take()
        pending = self.submit("pending")
        self.lifecycle.stop()
        self.lifecycle.fail_worker("Worker exited during drain")

        self.assertEqual(self.lifecycle.state, DaemonState.STOPPING)
        self.assertEqual(self.queue.wait(running["id"], 1)["status"], "failed")
        self.assertEqual(self.queue.wait(pending["id"], 1)["status"], "failed")
        self.assertIsNone(self.queue.take())

    def test_control_loop_fallback_detects_worker_loss(self):
        self.lifecycle.finish_initialization(None)
        task = self.submit("pending")
        self.lifecycle.worker_exited()

        self.assertEqual(self.lifecycle.state, DaemonState.FAILED)
        self.assertEqual(self.queue.wait(task["id"], 1)["status"], "failed")
        before = self.queue.stats()
        self.lifecycle.worker_exited()
        self.assertEqual(self.queue.stats(), before)

    def test_control_loop_fallback_during_stop(self):
        self.lifecycle.finish_initialization(None)
        task = self.submit("pending")
        self.lifecycle.stop()
        self.lifecycle.worker_exited()

        self.assertEqual(self.lifecycle.state, DaemonState.STOPPING)
        self.assertEqual(self.queue.wait(task["id"], 1)["status"], "failed")

    def test_normal_worker_exit_during_stop_is_not_failure(self):
        worker = self.start_worker(Mock())
        self.lifecycle.stop()
        worker.stop()
        self.lifecycle.worker_exited()

        self.assertEqual(self.lifecycle.state, DaemonState.STOPPING)
        self.assertIsNone(self.lifecycle.snapshot()["failure_reason"])

    def test_worker_without_callback_still_aborts_queue(self):
        engine = Mock()
        engine.generate.side_effect = SystemExit()
        worker = InferenceWorker(lambda: engine, self.queue)
        worker.start()
        self.addCleanup(worker.stop)
        with self.assertLogs("neva_voice.worker", level="ERROR"):
            task = self.queue.submit("fatal", self.output)
            self.assertEqual(self.queue.wait(task["id"], 2)["status"], "failed")
            worker.stop()

        self.assertTrue(self.queue.stats()["closed"])


if __name__ == "__main__":
    unittest.main()
