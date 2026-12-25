import cProfile
import pstats
from pathlib import Path

from neva_voice.engine import VoiceEngine

engine = VoiceEngine()

# Warm up
engine.generate("おはよう。", Path("/tmp/warmup.wav"))

# Profile
with cProfile.Profile() as profiler:
    engine.generate(
        "おはよう。",
        Path("/tmp/profile.wav"),
    )

pstats.Stats(profiler).strip_dirs().sort_stats(
    "cumulative"
).print_stats(30)
