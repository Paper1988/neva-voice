from pathlib import Path
from time import perf_counter

import mlx.core as mx
from mlx_audio.tts.generate import generate_audio, load_model

MODEL = "mlx-community/Irodori-TTS-v5-Small-fp16"
ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "voices/references/frost.wav"

start = perf_counter()

model = load_model(model_path=MODEL)
mx.eval(model.parameters())

print(f"Model loaded: {perf_counter() - start:.3f}s")

for i in range(3):
    start = perf_counter()

    success = generate_audio(
        text="おはよう。",
        model=model,
        ref_audio=str(REFERENCE),
        lang_code="ja",
        output_path="/tmp/neva-benchmark",
        file_prefix=f"test_{i}",
        audio_format="wav",
        join_audio=True,
        verbose=True,
    )

    if not success:
        raise RuntimeError("Generation failed")

    print(f"Run {i + 1}: {perf_counter() - start:.3f}s")
