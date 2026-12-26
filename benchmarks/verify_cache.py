from pathlib import Path
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np

from neva_voice.engine import REFERENCE, VoiceEngine

engine = VoiceEngine(compile_velocity=False, cache_limit=None)

cases = [
    ("おはよう。", None),
    ("ふふっ、かわいいね。", "優しく、少し甘い声で話す。"),
    ("今日はちょっと疲れちゃった。", "疲れた様子で、ゆっくり話す。"),
]

with TemporaryDirectory() as tmp:
    root = Path(tmp)

    for i, (text, instruct) in enumerate(cases):
        common = {
            "text": text,
            "instruct": instruct,
            "seed": 42,
        }

        original = next(
            engine.model.generate(
                **common,
                ref_audio=str(REFERENCE),
            )
        )

        cached = next(
            engine.model.generate(
                **common,
                ref_latent=engine.ref_latent,
                ref_mask=engine.ref_mask,
            )
        )

        mx.eval(original.audio, cached.audio)

        a = np.asarray(original.audio)
        b = np.asarray(cached.audio)

        print(f"\nCase {i + 1}: {text}")
        print(f"Original shape: {a.shape}")
        print(f"Cached shape:   {b.shape}")

        if a.shape != b.shape:
            print("FAIL: Shape mismatch")
            continue

        print(f"Exact match: {np.array_equal(a, b)}")
        print(f"Max error:   {np.max(np.abs(a - b)):.8f}")
        print(f"Mean error:  {np.mean(np.abs(a - b)):.8f}")
