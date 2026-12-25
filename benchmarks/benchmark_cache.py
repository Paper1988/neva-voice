from pathlib import Path
from statistics import mean, median
from time import perf_counter
from tempfile import TemporaryDirectory

from neva_voice.engine import VoiceEngine

start = perf_counter()
engine = VoiceEngine(compile_velocity=False, cache_limit=None)
print(f"Initialization: {perf_counter() - start:.3f}s")

with TemporaryDirectory() as tmp:
    root = Path(tmp)

    engine.generate("おはよう。", root / "warmup.wav")

    times = []

    for i in range(10):
        start = perf_counter()

        engine.generate(
            "おはよう。",
            root / f"test_{i}.wav",
        )

        elapsed = perf_counter() - start
        times.append(elapsed)

        print(f"Run {i + 1:02d}: {elapsed:.3f}s")

    print()
    print(f"Mean:   {mean(times):.3f}s")
    print(f"Median: {median(times):.3f}s")
    print(f"Min:    {min(times):.3f}s")
    print(f"Max:    {max(times):.3f}s")
