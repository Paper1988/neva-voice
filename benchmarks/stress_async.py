from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil

from neva_voice.client import VoiceClient

RUNS = 100

TEXTS = [
    "おはよう。",
    "今日は何をしようかな。",
    "ちょっと疲れちゃった。少し休もうかな。",
    "ふふっ、そうなんだ。面白いね。",
]


def find_daemon() -> psutil.Process:
    for process in psutil.process_iter(["cmdline"]):
        try:
            args = process.info["cmdline"] or []

            if "-m" in args and "neva_voice.daemon" in args:
                return process

        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    raise RuntimeError("Neva daemon not found.")


def rss_mb(process: psutil.Process) -> float:
    return process.memory_info().rss / 1024**2


def main() -> None:
    client = VoiceClient()

    if not client.ping():
        raise RuntimeError("Neva is offline.")

    process = find_daemon()

    print(f"Daemon PID: {process.pid}")

    latencies = []
    memory_samples = []

    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        print("Warming up...")

        for i, text in enumerate(TEXTS):
            task = client.submit(
                text,
                root / f"warmup_{i}.wav",
            )
            result = client.wait(task["id"])
            assert result["status"] == "completed"

        initial_memory = rss_mb(process)
        memory_samples.append(initial_memory)

        print(f"Initial RSS: {initial_memory:.2f} MiB")

        for i in range(RUNS):
            text = TEXTS[i % len(TEXTS)]
            output = root / f"stress_{i}.wav"

            start = perf_counter()

            task = client.submit(text, output)
            result = client.wait(task["id"])

            elapsed = perf_counter() - start

            assert result["status"] == "completed"
            assert output.is_file()
            assert output.stat().st_size > 44

            memory = rss_mb(process)

            latencies.append(elapsed)
            memory_samples.append(memory)

            output.unlink()

            print(f"[{i + 1:03d}/{RUNS}] Time: {elapsed:.3f} s | RSS: {memory:.2f} MiB")

        final_memory = rss_mb(process)

    print("\n--- Stress Test Results ---")
    print(f"Completed:     {RUNS}/{RUNS}")
    print(f"Mean latency:  {mean(latencies):.3f} s")
    print(f"Max latency:   {max(latencies):.3f} s")
    print(f"Initial RSS:   {initial_memory:.2f} MiB")
    print(f"Final RSS:     {final_memory:.2f} MiB")
    print(f"Max RSS:       {max(memory_samples):.2f} MiB")
    print(f"RSS change:    {final_memory - initial_memory:+.2f} MiB")

    print("\nQueue statistics:")
    print(client.status()["stats"])


if __name__ == "__main__":
    main()
