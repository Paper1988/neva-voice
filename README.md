# Neva Voice

A persistent, local Japanese voice synthesis service for Shirase Neva, an original character created by Paper.

Built for Apple Silicon using MLX and Irodori-TTS, Neva Voice focuses on expressive speech synthesis, low inference latency, and efficient memory management.

## Features

- Local Japanese speech synthesis
- Natural language delivery and emotion instructions
- Persistent model inference daemon
- Unix domain socket IPC
- Reference latent caching
- MLX graph compilation
- Configurable inference memory cache
- Clipboard input
- WAV audio export
- Native macOS audio playback

## Requirements

- macOS on Apple Silicon
- Python 3.12 or later
- uv
- A compatible voice reference audio file

## Installation

Install project dependencies:

```bash
uv sync
```

Place the voice reference audio at:

```text
voices/references/frost.wav
```

Voice reference assets are private and are not included in the repository.

Model weights are downloaded automatically when required.

## Usage

Start the voice daemon:

```bash
uv run neva-voice start
```

Generate and play speech:

```bash
uv run neva-voice speak "おはよう。"
```

Control speech delivery:

```bash
uv run neva-voice speak "おかえり。" \
    --instruct "優しく、柔らかい声で話す。"
```

Read text from the clipboard:

```bash
uv run neva-voice speak --clipboard
```

Export audio without playback:

```bash
uv run neva-voice speak "おはよう。" \
    --no-play -o greeting.wav
```

Check daemon status:

```bash
uv run neva-voice status
```

Stop the daemon:

```bash
uv run neva-voice stop
```

## Architecture

```text
CLI
 │
 ▼
VoiceClient
 │
 │ Unix Domain Socket
 ▼
VoiceServer
 │
 ▼
VoiceEngine
 ├── Reference Latent Cache
 ├── Compiled Velocity Function
 └── Irodori-TTS v5
          │
          ▼
      WAV Audio
```

The daemon keeps the model and reference latents resident in memory, eliminating repeated model initialization and reference encoding between requests.

## Performance

Development benchmarks were conducted on a MacBook Air M5 with 24 GB of unified memory.

| Metric | Result |
|---|---:|
| Original CLI latency | 5.529 s |
| Optimized warm CLI latency | 1.815 s |
| Fastest observed CLI request | 1.727 s |
| Observed latency reduction | 67.2% |
| Default MLX cache limit | 1 GiB |
| Fixed-input stress test | 100/100 |
| Dynamic-input stress test | 50/50 |

Latency measurements use a short Japanese utterance. Results vary depending on text length, model state, system load, and thermal conditions.

Measurements from different development stages are not strictly controlled comparisons.

## Benchmarks

Performance and stability experiments are maintained in the `benchmarks/` directory.

Run benchmark scripts from the project root:

```bash
uv run python benchmarks/benchmark_cache.py
```

```bash
uv run python benchmarks/benchmark_compile.py
```

```bash
uv run python benchmarks/benchmark_cache_limit.py --limit 1
```

## Current Limitations

- Japanese speech synthesis is the primary supported use case.
- Inference requests are processed sequentially.
- Audio is generated before playback begins.
- The inference engine depends on internal Irodori-TTS APIs.
- Voice reference assets must be configured separately.
- The current service manager is designed for macOS.

## Project Neva

Neva Voice is part of Project Neva, an independent creative and technical exploration centered on the original character Shirase Neva.

The project prioritizes character consistency, natural expression, local inference, and technical learning.
