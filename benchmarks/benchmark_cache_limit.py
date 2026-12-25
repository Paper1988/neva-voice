
import argparse
from statistics import mean, median
from time import perf_counter

import mlx.core as mx

from neva_voice.engine import VoiceEngine


parser = argparse.ArgumentParser()
parser.add_argument(
    "--limit",
    type=int,
    choices=[0, 1, 2, 4],
    default=0,
)
args = parser.parse_args()

if args.limit:
    mx.set_cache_limit(args.limit * 1024**3)

engine = VoiceEngine(compile_velocity=False, cache_limit=None)
dit = engine.model.model

dit.velocity = mx.compile(
    dit.velocity,
    inputs=dit.state,
    shapeless=False,
)

CASES = [
    ("おはよう。", None),
    ("おかえり。", None),
    ("ふふっ、かわいいね。", "優しく話す。"),
    ("今日はちょっと疲れちゃった。", "疲れた声で話す。"),
    ("今日は雨が降ってるから、家でゆっくり音楽でも聴こうかな。", None),
]

REPEATS = 3


def gb(value):
    return value / 1e9


def generate(text, instruct):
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

    del result

    return elapsed


print(f"=== Cache Limit: {args.limit or 'Default'} ===")
print("\n=== Warmup ===")

for text, instruct in CASES:
    elapsed = generate(text, instruct)
    print(f"{elapsed:.3f}s | {text}")

times = []
cache_history = []
peak_history = []

print("\n=== Benchmark ===")

for repeat in range(REPEATS):
    for text, instruct in CASES:
        mx.reset_peak_memory()

        elapsed = generate(text, instruct)
        cache = gb(mx.get_cache_memory())
        peak = gb(mx.get_peak_memory())

        times.append(elapsed)
        cache_history.append(cache)
        peak_history.append(peak)

        print(
            f"{elapsed:.3f}s | "
            f"Cache: {cache:.3f} GB | "
            f"Peak: {peak:.3f} GB"
        )

print("\n=== Summary ===")
print(f"Mean:          {mean(times):.3f}s")
print(f"Median:        {median(times):.3f}s")
print(f"Min:           {min(times):.3f}s")
print(f"Max:           {max(times):.3f}s")
print(f"Mean Cache:    {mean(cache_history):.3f} GB")
print(f"Maximum Cache: {max(cache_history):.3f} GB")
print(f"Maximum Peak:  {max(peak_history):.3f} GB")
