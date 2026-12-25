from statistics import mean, median
from time import perf_counter

import mlx.core as mx
import numpy as np

from neva_voice.engine import VoiceEngine


engine = VoiceEngine(compile_velocity=False, cache_limit=None)
dit = engine.model.model

original_velocity = dit.velocity

compiled_velocity = mx.compile(
    original_velocity,
    inputs=dit.state,
    shapeless=False,
)

TEXT = "おはよう。"
RUNS = 5


def generate() -> tuple[float, np.ndarray]:
    start = perf_counter()

    result = next(
        engine.model.generate(
            text=TEXT,
            ref_latent=engine.ref_latent,
            ref_mask=engine.ref_mask,
            seed=42,
        )
    )

    mx.eval(result.audio)

    elapsed = perf_counter() - start

    return elapsed, np.asarray(result.audio).copy()


def benchmark(label, velocity):
    dit.velocity = velocity

    print(f"\n=== {label} ===")

    elapsed, _ = generate()
    print(f"First run: {elapsed:.3f}s")

    times = []
    audio = None

    for i in range(RUNS):
        elapsed, audio = generate()
        times.append(elapsed)
        print(f"Run {i + 1}: {elapsed:.3f}s")

    print(f"Mean:   {mean(times):.3f}s")
    print(f"Median: {median(times):.3f}s")

    return times, audio


try:
    baseline, original_audio = benchmark(
        "Baseline",
        original_velocity,
    )

    compiled, compiled_audio = benchmark(
        "Compiled",
        compiled_velocity,
    )

    print("\n=== Performance ===")

    improvement = (
        1 - mean(compiled) / mean(baseline)
    ) * 100

    print(f"Baseline: {mean(baseline):.3f}s")
    print(f"Compiled: {mean(compiled):.3f}s")
    print(f"Reduction: {improvement:.2f}%")

    print("\n=== Audio Consistency ===")

    print(f"Original shape: {original_audio.shape}")
    print(f"Compiled shape: {compiled_audio.shape}")

    if original_audio.shape == compiled_audio.shape:
        diff = np.abs(original_audio - compiled_audio)

        print(
            f"Exact match: "
            f"{np.array_equal(original_audio, compiled_audio)}"
        )
        print(f"Max error:  {diff.max():.10f}")
        print(f"Mean error: {diff.mean():.10f}")
    else:
        print("FAIL: Shape mismatch")

finally:
    dit.velocity = original_velocity
