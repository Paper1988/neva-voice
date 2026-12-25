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

rng = random.Random(42)

PHRASES = [
    "今日はいい天気だね。",
    "ちょっと散歩に行こうかな。",
    "新しい曲を見つけたんだ。",
    "なんだか眠くなってきた。",
    "温かい紅茶が飲みたいな。",
    "もう少しだけ待っててね。",
    "明日は何をしようかな。",
    "窓を開けたら風が気持ちよかった。",
    "この曲、結構好きかも。",
    "ふふっ、なんでもないよ。",
]

INSTRUCTIONS = [
    None,
    "優しく話す。",
    "少し眠そうに話す。",
    "嬉しそうに、自然な声で話す。",
    "落ち着いた声で、ゆっくり話す。",
]

RUNS = 50

CASES = [
    (
        "".join(rng.choices(PHRASES, k=i % 5 + 1)),
        rng.choice(INSTRUCTIONS),
    )
    for i in range(RUNS)
]
rss_history = []
active_history = []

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

    for _ in range(3):
        elapsed, _ = generate("おはよう。", None, 42)
        print(f"{elapsed:.3f}s")

    initial_rss = gb(process.memory_info().rss)

    print("\n=== Stress Test ===")
    print(f"Initial RSS: {initial_rss:.3f} GB\n")

    for i in range(RUNS):
        text, instruct = CASES[i]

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
            f"[{i+1:03}/{RUNS}] {elapsed:.3f}s | "
            f"Active: {active:.3f} GB | "
            f"Cache: {cache:.3f} GB | "
            f"Peak: {peak:.3f} GB | "
            f"RSS: {rss:.3f} GB | "
            f"Samples: {samples}"
        )

        if active + cache > 16:
            print("Memory safety limit reached.")
            break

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

    for i in range(0, len(rss_history), 10):
        batch = rss_history[i:i + 10]

        print(
            f"Runs {i + 1:03}-{i + len(batch):03}: "
            f"{mean(batch):.3f} GB"
        )

finally:
    dit.velocity = original_velocity
