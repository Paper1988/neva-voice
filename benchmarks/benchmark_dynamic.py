from pathlib import Path
from statistics import mean
from time import perf_counter

import mlx.core as mx
import numpy as np

from mlx_audio.audio_io import write
from neva_voice.engine import VoiceEngine


engine = VoiceEngine(compile_velocity=False, cache_limit=None)
dit = engine.model.model

original_velocity = dit.velocity

compiled_velocity = mx.compile(
    original_velocity,
    inputs=dit.state,
    shapeless=False,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/benchmark_dynamic"
OUTPUT.mkdir(parents=True, exist_ok=True)

CASES = [
    (
        "short",
        "おはよう。",
        None,
    ),
    (
        "short_alt",
        "おかえり。",
        None,
    ),
    (
        "happy",
        "ふふっ、かわいいね。",
        "嬉しそうに、優しく話す。",
    ),
    (
        "tired",
        "今日はちょっと疲れちゃった。",
        "疲れた様子で、ゆっくり話す。",
    ),
    (
        "long",
        "今日は雨が降ってるから、"
        "家でゆっくり音楽でも聴こうかな。",
        None,
    ),
    (
        "short_repeat",
        "おはよう。",
        None,
    ),
]


def generate(velocity, text, instruct):
    dit.velocity = velocity
    mx.reset_peak_memory()

    start = perf_counter()

    result = next(
        engine.model.generate(
            text=text,
            instruct=instruct,
            ref_latent=engine.ref_latent,
            ref_mask=engine.ref_mask,
            seed=42,
        )
    )

    mx.eval(result.audio)

    elapsed = perf_counter() - start
    peak = mx.get_peak_memory() / 1e9

    return (
        elapsed,
        np.asarray(result.audio).copy(),
        result.sample_rate,
        peak,
    )


baseline_times = []
compiled_times = []

try:
    # Warm up the baseline model.
    generate(original_velocity, "おはよう。", None)

    for i, (name, text, instruct) in enumerate(CASES):
        print(f"\n=== {name}: {text} ===")

        results = {}

        modes = [
            ("baseline", original_velocity),
            ("compiled", compiled_velocity),
        ]

        # Alternate execution order.
        if i % 2:
            modes.reverse()

        for mode, velocity in modes:
            elapsed, audio, sr, peak = generate(
                velocity, text, instruct
            )

            results[mode] = (elapsed, audio)

            write(
                str(OUTPUT / f"{name}_{mode}.wav"),
                audio,
                sr,
            )

            print(
                f"{mode:>8}: {elapsed:.3f}s"
                f" | Peak: {peak:.3f} GB"
                f" | Samples: {len(audio)}"
            )

        bt, a = results["baseline"]
        ct, b = results["compiled"]

        baseline_times.append(bt)
        compiled_times.append(ct)

        print(f"Reduction: {(1 - ct / bt) * 100:.2f}%")

        if a.shape == b.shape:
            diff = np.abs(a - b)

            print(f"Exact match: {np.array_equal(a, b)}")
            print(f"Max error:   {diff.max():.10f}")
            print(f"Mean error:  {diff.mean():.10f}")
        else:
            print("Shape mismatch")

    print("\n=== Overall ===")
    print(f"Baseline: {mean(baseline_times):.3f}s")
    print(f"Compiled: {mean(compiled_times):.3f}s")
    print(
        f"Reduction: "
        f"{(1 - mean(compiled_times) / mean(baseline_times)) * 100:.2f}%"
    )

finally:
    dit.velocity = original_velocity
