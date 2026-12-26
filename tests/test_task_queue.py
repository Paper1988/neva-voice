import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

from neva_voice.task_queue import TaskQueue


class TaskQueueTests(unittest.TestCase):
    def submit(self, queue: TaskQueue) -> dict:
        return queue.submit(
            text="おはよう。",
            output=Path("/tmp/neva-test.wav"),
        )

    def finish(self, queue: TaskQueue) -> dict:
        task = queue.take()
        self.assertIsNotNone(task)

        queue.complete(task["id"])

        return task

    def assert_consistent(self, queue: TaskQueue) -> None:
        stats = queue.stats()

        self.assertEqual(
            stats["total"],
            stats["pending"]
            + stats["running"]
            + stats["completed"]
            + stats["failed"]
            + stats["cancelled"],
        )

        self.assertEqual(
            stats["retained"],
            stats["pending"] + stats["running"] + stats["history"],
        )

    def test_pending_capacity(self) -> None:
        queue = TaskQueue(max_pending=2)

        self.submit(queue)
        self.submit(queue)

        with self.assertRaisesRegex(
            RuntimeError,
            "Task queue is full",
        ):
            self.submit(queue)

        self.assertEqual(queue.stats()["pending"], 2)

        self.finish(queue)
        self.submit(queue)

        self.assertEqual(queue.stats()["pending"], 2)
        self.assert_consistent(queue)

    def test_history_capacity(self) -> None:
        queue = TaskQueue(max_history=3)

        tasks = []

        for _ in range(5):
            task = self.submit(queue)
            self.finish(queue)
            tasks.append(task)

        stats = queue.stats()

        self.assertEqual(stats["total"], 5)
        self.assertEqual(stats["completed"], 5)
        self.assertEqual(stats["history"], 3)
        self.assertEqual(stats["retained"], 3)

        for task in tasks[:2]:
            with self.assertRaises(KeyError):
                queue.get(task["id"])

        for task in tasks[2:]:
            self.assertEqual(
                queue.get(task["id"])["status"],
                "completed",
            )

        self.assert_consistent(queue)

    def test_history_expiration(self) -> None:
        queue = TaskQueue(history_ttl=10)

        with patch(
            "neva_voice.task_queue.monotonic",
            return_value=100.0,
        ):
            task = self.submit(queue)
            self.finish(queue)

        with patch(
            "neva_voice.task_queue.monotonic",
            return_value=109.0,
        ):
            self.assertEqual(queue.stats()["history"], 1)

        with patch(
            "neva_voice.task_queue.monotonic",
            return_value=110.0,
        ):
            stats = queue.stats()

            self.assertEqual(stats["history"], 0)
            self.assertEqual(stats["retained"], 0)
            self.assertEqual(stats["completed"], 1)

            with self.assertRaises(KeyError):
                queue.get(task["id"])

            self.assert_consistent(queue)

    def test_active_tasks_never_expire(self) -> None:
        queue = TaskQueue(
            max_history=1,
            history_ttl=10,
        )

        with patch(
            "neva_voice.task_queue.monotonic",
            return_value=100.0,
        ):
            running = self.submit(queue)
            queue.take()

            pending = self.submit(queue)

            cancelled = self.submit(queue)
            queue.cancel(cancelled["id"])

        with patch(
            "neva_voice.task_queue.monotonic",
            return_value=1000.0,
        ):
            stats = queue.stats()

            self.assertEqual(stats["history"], 0)
            self.assertEqual(stats["retained"], 2)

            self.assertEqual(
                queue.get(running["id"])["status"],
                "running",
            )

            self.assertEqual(
                queue.get(pending["id"])["status"],
                "pending",
            )

            self.assert_consistent(queue)

    def test_terminal_counters(self) -> None:
        queue = TaskQueue(max_history=1)

        self.submit(queue)
        self.finish(queue)

        failed = self.submit(queue)
        queue.take()
        queue.fail(failed["id"], "Test failure")

        cancelled = self.submit(queue)
        queue.cancel(cancelled["id"])

        stats = queue.stats()

        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["completed"], 1)
        self.assertEqual(stats["failed"], 1)
        self.assertEqual(stats["cancelled"], 1)
        self.assertEqual(stats["retained"], 1)

        self.assert_consistent(queue)

    def test_close_drains_pending_tasks(self) -> None:
        queue = TaskQueue()

        self.submit(queue)
        self.submit(queue)

        queue.close()

        with self.assertRaisesRegex(
            RuntimeError,
            "Task queue is closed",
        ):
            self.submit(queue)

        self.finish(queue)
        self.finish(queue)

        self.assertIsNone(queue.take())
        self.assertEqual(queue.stats()["completed"], 2)

        self.assert_consistent(queue)

    def test_concurrent_submission_capacity(self) -> None:
        capacity = 8
        clients = 32

        queue = TaskQueue(max_pending=capacity)
        barrier = Barrier(clients)

        def submit(index: int) -> dict | None:
            barrier.wait(timeout=5)

            try:
                return queue.submit(
                    text=f"Task {index}",
                    output=Path(f"/tmp/neva-{index}.wav"),
                )
            except RuntimeError as exc:
                if str(exc) != "Task queue is full.":
                    raise

                return None

        with ThreadPoolExecutor(max_workers=clients) as pool:
            results = list(pool.map(submit, range(clients)))

        accepted = [result for result in results if result is not None]

        self.assertEqual(len(accepted), capacity)
        self.assertEqual(queue.stats()["pending"], capacity)
        self.assertEqual(queue.stats()["total"], capacity)

        ids = {task["id"] for task in accepted}

        self.assertEqual(len(ids), capacity)
        self.assert_consistent(queue)

    def test_waiter_survives_history_eviction(self) -> None:
        queue = TaskQueue(max_history=1)

        first = self.submit(queue)
        queue.take()

        second = self.submit(queue)

        waiting = Event()

        original_wait_for = queue._condition.wait_for

        def tracked_wait_for(predicate, timeout=None):
            waiting.set()
            return original_wait_for(
                predicate,
                timeout=timeout,
            )

        with (
            patch.object(
                queue._condition,
                "wait_for",
                side_effect=tracked_wait_for,
            ),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            future = pool.submit(
                queue.wait,
                first["id"],
                5,
            )

            self.assertTrue(waiting.wait(timeout=5))

            with queue._condition:
                queue.complete(first["id"])

                queue.take()
                queue.complete(second["id"])

                with self.assertRaises(KeyError):
                    queue.get(first["id"])

            result = future.result(timeout=5)

        self.assertEqual(result["id"], first["id"])
        self.assertEqual(result["status"], "completed")

        self.assertEqual(queue.stats()["completed"], 2)
        self.assertEqual(queue.stats()["history"], 1)

        self.assert_consistent(queue)


if __name__ == "__main__":
    unittest.main()
