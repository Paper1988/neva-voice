import random
import os
from statistics import mean, median
from time import perf_counter

import mlx.core as mx
import psutil

from neva_voice.engine import VoiceEngine


engine = VoiceEngine(compile_velocity=False, cache_limit=None)
dit = engine.model.model
process = psutil.Process(os.getpid())

original_velocity = dit.velocity

compiled_velocity = mx.compile(
    original_velocity,
    inputs=dit.state,
    shapeless=False,
)

CASES = [
    ("おはよう。", None),
    ("おかえり。", None),
    ("もう寝るの？", None),
    ("今日は何してたの？", None),
    ("ふふっ、かわいいね。", "優しく話す。"),
    ("もう、しょうがないなぁ。", "少し呆れた様子で話す。"),
    ("今日はちょっと疲れちゃった。", "疲れた声で話す。"),
    ("ねえ、ちょっとこっちに来て。", "柔らかい声で話す。"),
    ("今日は雨が降ってるから、家でゆっくり音楽でも聴こうかな。", None),
    ("明日は何しようかな。久しぶりに散歩でも行こうかな。", None),
]

RUNS = 100

rng = random.Random(42)
times = []
rss_history = []
active_history = []


def gb(value):
    return value / 1e9


def generate(text, instruct, seed):
    mx.reset_peak_memory()

    start = perf_counter()

    result = next(
        engine.model.generate(
            text=text,
            instruct=instruct,
            ref_latent=engine.ref_latent,
            ref_mask=engine.ref_mask,
            seed=seed,
        )
    )

    mx.eval(result.audio)

    elapsed = perf_counter() - start
    samples = result.audio.size

    del result

    return elapsed, samples


try:
    dit.velocity = compiled_velocity

    print("=== Warmup ===")

    for text, instruct in CASES:
        elapsed, _ = generate(text, instruct, 42)
        print(f"{elapsed:.3f}s | {text}")

    initial_rss = gb(process.memory_info().rss)

    print("\n=== Stress Test ===")
    print(f"Initial RSS: {initial_rss:.3f} GB\n")

    for i in range(RUNS):
        text, instruct = rng.choice(CASES)

        elapsed, samples = generate(
            text,
            instruct,
            seed=42,
        )

        active = gb(mx.get_active_memory())
        cache = gb(mx.get_cache_memory())
        peak = gb(mx.get_peak_memory())
        rss = gb(process.memory_info().rss)

        times.append(elapsed)
        rss_history.append(rss)
        active_history.append(active)

        print(
            f"[{i + 1:03}/{RUNS}] "
            f"{elapsed:.3f}s | "
            f"Active: {active:.3f} GB | "
            f"Cache: {cache:.3f} GB | "
            f"Peak: {peak:.3f} GB | "
            f"RSS: {rss:.3f} GB | "
            f"Samples: {samples}"
        )

    print("\n=== Performance ===")
    print(f"Mean:   {mean(times):.3f}s")
    print(f"Median: {median(times):.3f}s")
    print(f"Min:    {min(times):.3f}s")
    print(f"Max:    {max(times):.3f}s")

    print("\n=== Memory ===")
    print(f"Initial RSS: {initial_rss:.3f} GB")
    print(f"Final RSS:   {rss_history[-1]:.3f} GB")
    print(f"Maximum RSS: {max(rss_history):.3f} GB")
    print(f"RSS Growth:  {rss_history[-1] - initial_rss:+.3f} GB")
    print(f"Max Active:  {max(active_history):.3f} GB")

    print("\n=== Memory Trend ===")

    for i in range(0, RUNS, 10):
        batch = rss_history[i:i + 10]

        print(
            f"Runs {i + 1:03}-{i + len(batch):03}: "
            f"{mean(batch):.3f} GB"
        )

finally:
    dit.velocity = original_velocity
