from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

from neva_voice.client import VoiceClient

RUNS = 20
TEXT = "おはよう。"


def main() -> None:
    client = VoiceClient()

    if not client.ping():
        raise RuntimeError("Neva is offline.")

    submission_times = []
    queue_times = []
    inference_times = []
    total_times = []

    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        print("Warming up...")

        warmup = client.submit(TEXT, root / "warmup.wav")
        result = client.wait(warmup["id"])
        assert result["status"] == "completed"

        for i in range(RUNS):
            output = root / f"benchmark_{i}.wav"

            start = perf_counter()

            task = client.submit(TEXT, output)
            submitted = perf_counter()

            result = client.wait(task["id"])
            finished = perf_counter()

            assert result["status"] == "completed"
            assert output.is_file()
            assert output.stat().st_size > 44

            submission = submitted - start
            queue = result["started_at"] - result["created_at"]
            inference = result["finished_at"] - result["started_at"]
            total = finished - start

            submission_times.append(submission)
            queue_times.append(queue)
            inference_times.append(inference)
            total_times.append(total)

            print(
                f"[{i + 1:02d}/{RUNS}] "
                f"Submit: {submission * 1000:.3f} ms | "
                f"Queue: {queue * 1000:.3f} ms | "
                f"Inference: {inference:.3f} s | "
                f"Total: {total:.3f} s"
            )

    print("\n--- Benchmark Results ---")

    print(f"Runs:               {RUNS}")
    print(f"Mean submission:    {mean(submission_times) * 1000:.3f} ms")
    print(f"Mean queue:         {mean(queue_times) * 1000:.3f} ms")
    print(f"Mean inference:     {mean(inference_times):.3f} s")
    print(f"Mean total:         {mean(total_times):.3f} s")
    print(f"Median total:       {median(total_times):.3f} s")
    print(f"Min total:          {min(total_times):.3f} s")
    print(f"Max total:          {max(total_times):.3f} s")


if __name__ == "__main__":
    main()
