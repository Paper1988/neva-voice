import unittest
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from neva_voice.client import VoiceClient


class ConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = VoiceClient()
        self.assertTrue(self.client.ping())

        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_concurrent_submission(self) -> None:
        def submit(i: int) -> dict:
            return VoiceClient().submit(
                "おはよう。",
                self.root / f"concurrent_{i}.wav",
            )

        with ThreadPoolExecutor(max_workers=5) as pool:
            tasks = list(pool.map(submit, range(5)))

        self.assertEqual(
            len({task["id"] for task in tasks}),
            5,
        )

        results = [self.client.wait(task["id"]) for task in tasks]

        for result in results:
            self.assertEqual(result["status"], "completed")
            self.assertTrue(Path(result["output"]).is_file())

        ordered = sorted(
            results,
            key=lambda task: task["created_at"],
        )

        for previous, current in pairwise(ordered):
            self.assertLessEqual(
                previous["finished_at"],
                current["started_at"],
            )

    def test_cancellation(self) -> None:
        running = self.client.submit(
            "今日はいい天気ですね。" * 5,
            self.root / "running.wav",
        )

        try:
            deadline = perf_counter() + 10

            while True:
                state = self.client.get(running["id"])

                if state["status"] == "running":
                    break

                if state["status"] != "pending":
                    self.fail("Task finished before cancellation test.")

                if perf_counter() >= deadline:
                    self.fail("Task did not start.")

                sleep(0.01)

            pending = self.client.submit(
                "おやすみ。",
                self.root / "cancelled.wav",
            )

            self.assertTrue(self.client.cancel(pending["id"]))

            result = self.client.wait(pending["id"])

            self.assertEqual(result["status"], "cancelled")
            self.assertIsNone(result["started_at"])
            self.assertIsNotNone(result["finished_at"])
            self.assertFalse(Path(result["output"]).exists())

            self.assertFalse(self.client.cancel(running["id"]))
        finally:
            self.client.wait(running["id"])

    def test_responsiveness(self) -> None:
        task = self.client.submit(
            "今日は何をしようかな。" * 5,
            self.root / "responsiveness.wav",
        )

        latencies = []

        try:
            while True:
                state = self.client.get(task["id"])

                if state["status"] not in ("pending", "running"):
                    break

                if state["status"] == "running":
                    start = perf_counter()
                    self.assertTrue(self.client.ping())
                    latencies.append(perf_counter() - start)

                sleep(0.05)

            self.assertEqual(state["status"], "completed")
            self.assertTrue(latencies)

            print(
                f"\nPing samples: {len(latencies)}"
                f"\nMean latency: "
                f"{sum(latencies) / len(latencies) * 1000:.3f} ms"
                f"\nMax latency: "
                f"{max(latencies) * 1000:.3f} ms"
            )
        finally:
            self.client.wait(task["id"])


if __name__ == "__main__":
    unittest.main()
